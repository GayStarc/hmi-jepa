"""One-pass visual banks and label-free multi-step refinement for V6."""

from dataclasses import replace
import hashlib

import torch
from torch.nn import functional as F

from .benchmark_training import EncodedFrames, build_actor, encode, update


def fingerprint(module):
    digest = hashlib.sha256()
    for name, v in module.state_dict().items():
        digest.update(name.encode())
        digest.update(v.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


@torch.no_grad()
def cache_features(wm, cohorts, batch_size):
    """Cache frozen CLS and dense tokens on device. Fit PCA on parents of split zero only."""
    encoder = wm.encoder
    if encoder.backbone.training or any(p.requires_grad for p in encoder.backbone.parameters()):
        raise ValueError("Expected a frozen eval-mode DINO backbone")
    bank = []
    for index, cohort in enumerate(cohorts):
        encoded = {}
        for field in ("parent", "observed", "goal"):
            if not hasattr(cohort, field):
                continue
            features = [encoder.extract(x) for x in getattr(cohort, field).split(batch_size)]
            cls, patches = (torch.cat(xs) for xs in zip(*features))
            if index == 0 and field == "parent":
                encoder.fit_projection(cls, patches)
            z = torch.cat(
                [encoder.project(c, p) for c, p in zip(cls.split(batch_size), patches.split(batch_size))]
            )
            encoded[field] = EncodedFrames(z, patches)
            del features, cls
        bank.append(replace(cohort, **encoded))
    return bank


@torch.no_grad()
def persistent_windows(wm, logs, length):
    """Keep only contiguous histories from a single episode, with no physical labels."""
    z, _ = encode(wm, logs.parent)
    obs, _ = encode(wm, logs.observed)
    mu, sigma = wm.predict_latent(z, logs.action)
    index = torch.arange(len(z), device=z.device).unfold(0, length, 1)
    episodes = torch.as_tensor(logs.episode, device=z.device)[index]
    times = torch.as_tensor(logs.time, device=z.device)[index]
    valid = (episodes == episodes[:, :1]).all(1) & (times.diff() == 1).all(1)
    index = index[valid]
    if not len(index):
        raise ValueError("No complete persistent histories")
    return tuple(v[index] for v in (z, logs.action, obs, obs - mu, sigma))


def train_unified(cfg, wm, subspace, precision, pairs, logs):
    """Transfer V5's observer and fit gated corrections over real episode prefixes.

    The next action is a target only. For each prefix, regularize with the fixed
    V5 teacher on interpolated visual goals, where an action label is unavailable.
    """
    model = build_actor(cfg, wm, "unified_hmi_v6", "feat").initialize(subspace, precision)
    z, a, obs, r, s = persistent_windows(wm, logs, cfg["data"]["persistence"])
    if z.size(1) < 3:
        raise ValueError("Need two observed transitions and a subsequent action target")
    # The frozen teacher and anchors need no recomputation across optimizer steps.
    examples = []
    previous = None
    with torch.no_grad():
        for t in range(z.size(1) - 1):
            e, p = precision.observe(z[:, t], a[:, t], obs[:, t], r[:, t], s[:, t])
            previous = precision.fuse(e, p, previous)
            if t == 0:
                continue
            start = obs[:, t]
            goal = obs[:, t + 1]
            goals = torch.cat((goal, start + 0.3 * (goal - start), start + 0.7 * (goal - start)))
            args = [v.repeat(3, 1) for v in (start, a[:, t], r[:, t], s[:, t])]
            current, act, delta, sigma = args
            anchor = subspace(current, goals, act, current, delta, sigma)
            teacher = precision.action_dist(current, goals, tuple(v.repeat(3, 1) for v in previous))[0]
            examples.append((anchor, goals, teacher, a[:, t + 1]))
    train = cfg["train"]
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=train["lr"])
    for _ in range(train["refine_steps"]):
        state = None
        loss = 0.0
        for t in range(z.size(1) - 1):
            e, p = model.observe(z[:, t], a[:, t], obs[:, t], r[:, t], s[:, t])
            u = model.factual_actor.ctrl(z[:, 0] if t == 0 else obs[:, t])
            state, gamma = model.update(u, e, p, state)
            if t == 0:
                continue
            anchor, goals, teacher, command = examples[t - 1]
            prediction = model.refine(anchor, goals, tuple(v.repeat(3, 1) for v in state), gamma.repeat(3, 1))
            loss = loss + F.mse_loss(prediction[: len(z)], command) + F.mse_loss(prediction, teacher)
        ea, _ = model.observe(pairs.z, pairs.a, pairs.ya, pairs.ya - pairs.ma, pairs.sa)
        eb, _ = model.observe(pairs.z, pairs.b, pairs.yb, pairs.yb - pairs.mb, pairs.sb)
        update(opt, loss / len(examples) + 0.05 * F.mse_loss(ea, eb))
    return model.eval()
