"""Shared factual calibration, training caches, budgeted fitting and acquisition."""

from copy import deepcopy
from dataclasses import dataclass

import torch
from torch.nn import functional as F

from ..models import CrossChannelMixture, MixtureTransport, VisualJEPAWorldModel
from ..models.denoised import token_changes
from ..registry import CONTROLLER_REGISTRY, SAMPLER_REGISTRY, TRANSPORT_REGISTRY
from .benchmark_data import Pairs


def update(opt, loss):
    opt.zero_grad(set_to_none=True)
    loss.backward()
    opt.step()


@dataclass(frozen=True)
class EncodedFrames:
    latent: torch.Tensor
    spatial: torch.Tensor


@torch.no_grad()
def encode(wm, images):
    if isinstance(images, EncodedFrames):
        return images.latent, images.spatial
    results = [wm.encode_with_spatial(part) for part in images.split(384)]
    return tuple(torch.cat(tensors) for tensors in zip(*results))


def train_world(cfg, env, factual, geometry=False, masked=False):
    """Train visual features without readouts, freeze, then fit a detached probe and dynamics."""
    train = cfg["train"]
    enc = cfg["encoder"]
    reg = cfg["geometry"]["regularizer"] if geometry else cfg["regularizer"]
    device = factual.action.device
    wm = VisualJEPAWorldModel(
        enc["name"],
        enc["kwargs"],
        reg["name"],
        reg["kwargs"],
        env.action_dim,
        env.readout_dim,
        hidden_dim=128,
        residual_readout=True,
        geometry=cfg["geometry"]["name"] if geometry else None,
        mask_fraction=cfg["mask"]["fraction"] if masked else 0.0,
        mask_weight=cfg["mask"]["weight"] if masked else 0.0,
    ).to(device)
    opt = torch.optim.AdamW(wm.parameters(), lr=train["lr"])
    a = factual.action
    # Same minibatch order for the spatial mask ablation despite its extra RNG draws.
    generator = (
        torch.Generator(device=device).manual_seed(cfg["seed"]) if geometry and "seeds" in cfg else None
    )
    for _ in range(train["wm_epochs"]):
        for i in torch.randperm(len(a), device=device, generator=generator).split(train["batch"]):
            loss = wm.compute_factual_loss(factual.parent[i], a[i], factual.observed[i])
            update(opt, loss["total"])

    return wm.eval()


def calibrate_world(cfg, wm, factual, bounded=False):
    train = cfg["train"]
    a = factual.action
    device = a.device
    if bounded:
        # Same trained checkpoint, same calibration minibatches. Skip the inverse
        # after the sigmoid and refit the frozen-feature heads in bounded coordinates.
        wm.geometry = torch.nn.Identity()
    z, spatial = encode(wm, factual.parent)
    following, later = encode(wm, factual.observed)
    changes = token_changes(spatial, later)
    # Scale by typical changes, using no validation or test statistics.
    start, end = (
        torch.as_tensor(x, device=device, dtype=torch.float32) for x in (factual.states, factual.following)
    )
    scale = (end - start).square().mean(0).sqrt().clamp_min(0.002)
    center = start.mean(0)
    x = F.pad(torch.cat((z, following)), (0, 1), value=1.0).double()
    y = (torch.cat((start, end)) - center) / scale
    ridge = torch.eye(x.size(1), device=device, dtype=x.dtype) * 0.1
    coef = torch.linalg.solve(x.T @ x + ridge, x.T @ y.double()).float()
    with torch.no_grad():
        wm.readout_probe.weight.copy_(coef[:-1].T)
        wm.readout_probe.bias.copy_(coef[-1])
        observed = wm.probe_readout(following)
        delta = (end - start) / scale
        predicted_start = wm.probe_readout(z)
    # Only detached readout heads see state supervision. Variances include visual innovations.
    opt = torch.optim.AdamW(
        [
            *wm.predictor_rd.parameters(),
            *wm.var_head_rd.parameters(),
            *wm.predictor_z.parameters(),
            *wm.var_head_z.parameters(),
        ],
        lr=train["lr"],
    )
    for _ in range(train["calibration_steps"]):
        i = torch.randint(len(a), (train["batch"],), device=device)
        mu, sd = wm.predict_readout_from_latent(z[i], a[i])
        mz, sz = wm.predict_latent(z[i], a[i])
        loss = F.mse_loss(mu - predicted_start[i], delta[i]) + F.mse_loss(mz, following[i])
        for residual, std in ((observed[i] - mu, sd), (following[i] - mz, sz)):
            loss = loss + 0.1 * ((residual.detach() / std).square() * 0.5 + std.log()).mean()
        update(opt, loss)
    wm.requires_grad_(False)
    return wm, (z, a, following, changes), scale


@torch.no_grad()
def encode_queries(wm, queries, mode="readout"):
    z, spatial = encode(wm, queries.parent)
    za, spa = encode(wm, queries.observed)
    zb, spb = encode(wm, queries.goal)
    a, b = queries.a, queries.b
    pred = wm.predict_latent if mode == "feat" else wm.predict_readout_from_latent
    ma, sa = pred(z, a)
    mb, sb = pred(z, b)
    if mode == "readout":
        za, zb = wm.probe_readout(za), wm.probe_readout(zb)
    return Pairs(
        z,
        a,
        b,
        za,
        zb,
        ma,
        mb,
        sa,
        sb,
        token_changes(spatial, spa),
        token_changes(spatial, spb),
        z,
        z.new_ones(len(a)),
    )


@torch.no_grad()
def pseudo_pairs(wm, logs, sampler, budget, *, contrastive=False):
    z, sp = encode(wm, logs.parent)
    following, sp1 = encode(wm, logs.observed)
    c = token_changes(sp, sp1)
    options = {"action": logs.action} if contrastive else {}
    i, j, weights = sampler.sample(z, logs.episode, logs.time, budget, **options)
    mu, sigma = wm.predict_readout_from_latent(z, logs.action)
    y = wm.probe_readout(following)
    return Pairs(
        z[i],
        logs.action[i],
        logs.action[j],
        y[i],
        y[j],
        mu[i],
        mu[j],
        sigma[i],
        sigma[j],
        c[i],
        c[j],
        z[j],
        weights,
    )


def build_head(cfg, name, wm, token_count):
    options = cfg["transports"][name].copy()
    if options.pop("spatial", False):
        options["spatial_tokens"] = token_count
    return TRANSPORT_REGISTRY.build(
        name, latent_dim=wm.latent_dim, target_dim=wm.readout_dim, action_dim=wm.action_dim, **options
    ).to(next(wm.parameters()).device)


def calibrate_gate(cfg, wm, factual):
    z, a, following, changes = factual
    gate = build_head(cfg, "hmi_0_denoised", wm, changes.shape[1])
    bank = torch.stack([wm.predict_readout_from_latent(z, a.roll(i, 0))[1] for i in range(16)], 1)
    gate.fit_floor(z, bank)
    if gate.spatial is not None:
        mu, _ = wm.predict_readout_from_latent(z, a)
        gate.spatial.calibrate(changes, wm.probe_readout(following) - mu)
        opt = torch.optim.AdamW(gate.spatial.parameters(), lr=0.005)
        for _ in range(cfg["train"]["calibration_steps"]):
            i = torch.randint(len(a), (cfg["train"]["batch"],), device=a.device)
            update(opt, gate.spatial.factual_loss(z[i], a[i], changes[i]))
    return gate.eval().requires_grad_(False)


def predict(head, pairs):
    if getattr(head, "spatial", None) is not None:
        return head(*pairs.forward_args(), pairs.ca)
    return head(*pairs.forward_args())


def fit_head(head, pairs, train, val=None, val_target=None):
    """Validation is optional. Scaling runs spend exactly P pairs and use fixed steps."""
    opt = torch.optim.AdamW((p for p in head.parameters() if p.requires_grad), lr=train["lr"])
    best, best_loss = None, float("inf")
    extra = {}
    if isinstance(head, (MixtureTransport, CrossChannelMixture)):
        extra = dict(weights=pairs.weights, z_alt=pairs.z_alt, changes_a=pairs.ca, changes_b=pairs.cb)
    for step in range(train["head_steps"]):
        loss = head.compute_symmetric_loss(*pairs.symmetric_args(), **extra)
        update(opt, loss["total"])
        if val is not None and (step % 10 == 0 or step == train["head_steps"] - 1):
            with torch.no_grad():
                score = F.mse_loss(predict(head, val)[0], val_target).item()
            if score < best_loss:
                best, best_loss = deepcopy(head.state_dict()), score
    if best is not None:
        head.load_state_dict(best)
        if isinstance(head, (MixtureTransport, CrossChannelMixture)):
            with torch.no_grad():
                raw, info = predict(head, val)
                head.fit_shrinkage(val.mb + info["anchor"], info.get("branches", raw), val_target)
    return head.eval()


def active_order(cfg, wm, pool, random_order):
    """Charge the shared initial bootstrap labels to every active budget."""
    n = cfg["eval"]["warm_start"]
    if not 0 < n < min(cfg["eval"]["budgets"]):
        raise ValueError("Warm-start labels must fit inside the smallest fork budget")
    seed_indices, candidates = random_order[:n], random_order[n:]
    scorer = SAMPLER_REGISTRY.build(
        "ensemble",
        latent_dim=wm.latent_dim,
        target_dim=wm.readout_dim,
        action_dim=wm.action_dim,
        **cfg["samplers"]["ensemble"],
    ).to(pool.z.device)
    for head in scorer.heads:
        boot = seed_indices[torch.randint(n, (n,), device=seed_indices.device)]
        fit_head(head, pool[boot], cfg["train"])
    score = scorer(pool.z, pool.a, pool.b, pool.ya - pool.ma, pool.sa, pool.sb)
    return torch.cat((seed_indices, candidates[score[candidates].argsort(descending=True)]))


def build_actor(cfg, wm, name, mode):
    opts = {k: v for k, v in cfg["controllers"][name].items() if k != "mode"}
    return CONTROLLER_REGISTRY.build(
        name, target_dim=wm.latent_dim if mode == "feat" else wm.readout_dim, action_dim=wm.action_dim, **opts
    ).to(next(wm.parameters()).device)


def train_actor(cfg, wm, name, mode, factual, pairs):
    controller = build_actor(cfg, wm, name, mode)
    train = cfg["train"]
    z, a, following, _ = factual
    if mode == "readout":
        z, following = wm.probe_readout(z), wm.probe_readout(following)
    actor = controller.factual_actor
    opt = torch.optim.AdamW(actor.parameters(), lr=train["lr"])
    for _ in range(train["actor_steps"]):
        i = torch.randint(len(a), (train["batch"],), device=a.device)
        update(opt, actor.factual_loss(z[i], following[i], a[i]))
    actor.requires_grad_(False)
    opt = torch.optim.AdamW([p for p in controller.parameters() if p.requires_grad], lr=train["lr"])
    start = pairs.z if mode == "feat" else wm.probe_readout(pairs.z)
    for _ in range(train["head_steps"]):
        loss = controller.compute_fork_loss(
            start,
            pairs.a,
            pairs.b,
            pairs.ya,
            pairs.yb,
            pairs.ya - pairs.ma,
            pairs.yb - pairs.mb,
            pairs.sa,
            pairs.sb,
        )
        update(opt, loss["total"])
    return controller.eval()


def sequential_order(cfg, wm, pool, random_order):
    """Offline oracle. Only purchase() indexes the counterfactual outcomes."""
    sampler = SAMPLER_REGISTRY.build("d_optimal_active", **cfg["samplers"]["d_optimal_active"])
    factual = (pool.z, pool.a, pool.b, pool.ya - pool.ma, pool.sa, pool.sb)
    design = sampler.design(*factual)

    def purchase(indices):
        bought = pool[indices]
        scorer = SAMPLER_REGISTRY.build(
            "ensemble",
            latent_dim=wm.latent_dim,
            target_dim=wm.readout_dim,
            action_dim=wm.action_dim,
            **cfg["samplers"]["ensemble"],
        ).to(pool.z.device)
        n = len(indices)
        for head in scorer.heads:
            boot = torch.randint(n, (n,), device=indices.device)
            fit_head(head, bought[boot], cfg["train"])
        return scorer(*factual)

    warm = random_order[: cfg["eval"]["warm_start"]]
    return sampler.acquire(design, warm, cfg["eval"]["budgets"], purchase)


def train_precision(cfg, wm, subspace, pairs, logs=None):
    """Frozen M4 features and actor. No readout heads or physical labels."""
    actor = build_actor(cfg, wm, "subspace_belief_v5", "feat")
    actor.factual_actor = deepcopy(subspace.factual_actor).requires_grad_(False)
    train = cfg["train"]
    opt = torch.optim.AdamW((p for p in actor.parameters() if p.requires_grad), lr=train["lr"])
    if logs is not None:
        z, _ = encode(wm, logs.parent)
        obs, _ = encode(wm, logs.observed)
        with torch.no_grad():
            mu, sigma = wm.predict_latent(z, logs.action)
        episode = torch.as_tensor(logs.episode, device=z.device).unfold(0, 3, 1)
        time = torch.as_tensor(logs.time, device=z.device).unfold(0, 3, 1)
        valid = (episode == episode[:, :1]).all(1) & (time.diff() == 1).all(1)
        idx = torch.arange(len(z), device=z.device).unfold(0, 3, 1)[valid]
        if not len(idx):
            raise ValueError("Belief training requires three consecutive persistent steps")
        histories = tuple(x[idx] for x in (z, logs.action, obs, obs - mu, sigma))
    for _ in range(train["head_steps"]):
        loss = actor.compute_fork_loss(
            pairs.z,
            pairs.a,
            pairs.b,
            pairs.ya,
            pairs.yb,
            pairs.ya - pairs.ma,
            pairs.yb - pairs.mb,
            pairs.sa,
            pairs.sb,
        )
        update(opt, loss["total"] + (0.3 * actor.history_loss(histories) if logs is not None else 0.0))
    return actor.eval()
