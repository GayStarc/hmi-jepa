"""Mode-specific diagonal, off-diagonal and nonlinear transport around HMI-0."""

import math

import torch
from scipy.optimize import lsq_linear
from torch import nn

from ..registry import TRANSPORT_REGISTRY
from .denoised import DenoisedHMI0
from .transport import build_transport_context


@TRANSPORT_REGISTRY.register("hmi_moe_v5")
class CrossChannelMixture(DenoisedHMI0):
    """The linear operator depends on pre-outcome context, never on the innovation."""

    def __init__(
        self,
        target_dim,
        latent_dim,
        action_dim,
        modes=4,
        hidden_dim=64,
        rank=4,
        min_std=0.06,
        max_std=2.0,
        entropy_weight=0.002,
        **kwargs,
    ):
        super().__init__(target_dim, latent_dim, action_dim, **kwargs)
        d = self.d = target_dim
        if modes < 1 or rank < 1 or not 0 < min_std < max_std:
            raise ValueError("Invalid mixture size, rank or scale bounds")
        self.modes, self.entropy_weight = modes, entropy_weight
        self.log_min, self.log_span = math.log(min_std), math.log(max_std / min_std)
        self.trunk = nn.Sequential(
            nn.Linear(latent_dim + 6 * action_dim + 2 * d, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
        )
        self.route_scale = nn.Linear(hidden_dim, 2 * modes)
        self.rank = d if d <= 6 else min(rank, d - 1)
        self.corrections = nn.Linear(hidden_dim, modes * d * (2 + self.rank))
        nn.init.zeros_(self.corrections.bias)
        nn.init.zeros_(self.corrections.weight)
        if d <= 6:
            self.register_buffer("support", 1 - torch.eye(d))
        else:
            # Disjoint input/output supports for EACH rank-one term. Subtracting
            # the diagonal after a dense factorization would destroy the rank bound.
            bits = torch.arange(self.rank) // 2 % (d - 1).bit_length()
            support = ((torch.arange(d)[:, None] >> bits) + torch.arange(self.rank)) % 2
            self.register_buffer("support", support.float())
            self.right = nn.Parameter(torch.randn(modes, d, self.rank) / math.sqrt(d))
        self.register_buffer("shrinkage", torch.ones(d, 3))

    def cross_apply(self, factors, r):
        left = factors * self.support
        if self.d <= 6:
            return (left * r[:, None, None, :]).sum(-1)
        right = self.right * (1 - self.support)
        projected = (right * r[:, None, :, None]).sum(-2)
        return (left * projected[:, :, None, :]).sum(-1)

    def transport(self, z_t, a, a_alt, r_t, sigma_a, sigma_alt, changes=None):
        anchor, info = super().transport(z_t, a, a_alt, r_t, sigma_a, sigma_alt, changes)
        h = self.trunk(build_transport_context(z_t, a, a_alt, sigma_a, sigma_alt))
        logits, scale = self.route_scale(h).chunk(2, -1)
        log_std = self.log_min + self.log_span * scale.sigmoid()
        raw = self.corrections(h).view(-1, self.modes, self.d, 2 + self.rank)
        diag, nl = raw[..., 0], raw[..., 1]
        cross = self.cross_apply(raw[..., 2:], r_t)
        components = torch.stack((diag * r_t[:, None], cross, nl), -1)
        branches = (logits.softmax(-1)[:, :, None, None] * components).sum(1)
        info.update(
            anchor=anchor,
            logits=logits,
            log_std=log_std,
            branches=branches,
            raw_correction=branches.sum(-1),
            mode_shifts=anchor[:, None] + (components * self.shrinkage).sum(-1),
            penalty=raw.square().mean((1, 2, 3)),
        )
        return anchor + (branches * self.shrinkage).sum(-1), info

    @torch.no_grad()
    def fit_shrinkage(self, anchor, branches, target, ridge=0.05):
        """Three bounded coefficients per output. Only inner-fold examples enter."""
        x = branches.detach().double().cpu()
        y = (target - anchor).double().cpu()
        eye = torch.eye(3, dtype=x.dtype) * math.sqrt(ridge)
        for j in range(self.d):
            design = torch.cat((x[:, j], eye))
            rhs = torch.cat((y[:, j], y.new_zeros(3)))
            alpha = lsq_linear(design.numpy(), rhs.numpy(), bounds=(0, 1), method="bvls")
            self.shrinkage[j].copy_(torch.from_numpy(alpha.x))

    def compute_symmetric_loss(
        self,
        z_t,
        a,
        a_alt,
        y_a,
        y_alt,
        mu_a,
        mu_alt,
        sigma_a,
        sigma_alt,
        *,
        weights=None,
        z_alt=None,
        changes_a=None,
        changes_b=None,
    ):
        def both(x, y):
            return torch.cat((x, y))

        def swap(x, y):
            return both(x, y), both(y, x)

        r, target = swap(y_a - mu_a, y_alt - mu_alt)
        changes = None if changes_a is None else both(changes_a, changes_b)
        pred, info = self.transport(
            both(z_t, z_t if z_alt is None else z_alt), *swap(a, a_alt), r, *swap(sigma_a, sigma_alt), changes
        )
        ls = info["log_std"]
        error = (target[:, None] - info["mode_shifts"]) * (-ls).exp()[..., None]
        logp = -0.5 * error.square().sum(-1) - self.d * (ls + 0.5 * math.log(2 * math.pi))
        log_router = info["logits"].log_softmax(-1)
        nll = -torch.logsumexp(logp + log_router, dim=1) / self.d
        neg_entropy = (log_router.exp() * log_router).sum(-1)
        usage = log_router.exp().mean(0)
        # Reward balanced aggregate usage while allowing confident local routes.
        balance = (usage * usage.clamp_min(1e-8).log()).sum()
        loss = (
            nll
            + (pred - target).square().mean(-1)
            + self.entropy_weight * (balance - 0.25 * neg_entropy)
            + 0.002 * info["penalty"]
        )
        if weights is not None:
            if weights.shape != (len(z_t),) or (weights < 0).any() or not weights.sum() > 0:
                raise ValueError("Invalid pair weights")
            loss = loss * both(weights, weights) / weights.mean()
        return dict(total=loss.mean(), nll=nll.mean(), entropy=-neg_entropy.mean())
