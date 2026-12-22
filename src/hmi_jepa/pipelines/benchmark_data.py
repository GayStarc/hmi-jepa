"""Deterministic split construction for the visual benchmark."""

from dataclasses import dataclass, fields

import numpy as np
import torch

from ..samplers import assert_disjoint_parents


def frames(images, device):
    return torch.as_tensor(np.stack(images), device=device, dtype=torch.float32).permute(0, 3, 1, 2)


@dataclass
class Transitions:
    parent: torch.Tensor
    action: torch.Tensor
    observed: torch.Tensor
    states: np.ndarray
    following: np.ndarray
    episode: np.ndarray
    time: np.ndarray


@dataclass
class Queries:
    parent: torch.Tensor
    a: torch.Tensor
    b: torch.Tensor
    observed: torch.Tensor
    goal: torch.Tensor
    states: np.ndarray
    target: np.ndarray
    contacts: np.ndarray
    snapshots: list
    disturbances: list


def collect_logs(env, rng, episodes, length, device):
    """One initialization per episode. Never restore or branch during logging."""
    before, after, actions, states, following = [], [], [], [], []
    for _ in range(episodes):
        state = env.reset(rng)
        obs = env.render(rng=rng)
        eps = env.sample_disturbance(rng, state)
        for _ in range(length):
            a = env.sample_action(rng, state)
            step = env.step_with_disturbance(a, eps, render_rng=rng)
            before.append(obs)
            after.append(step.obs)
            actions.append(a)
            states.append(state)
            following.append(step.next_state)
            state, obs = step.next_state, step.obs
    return Transitions(
        frames(before, device),
        torch.tensor(np.stack(actions), device=device, dtype=torch.float32),
        frames(after, device),
        np.stack(states),
        np.stack(following),
        np.arange(episodes).repeat(length),
        np.tile(np.arange(length), episodes),
    )


def collect_queries(env, rng, n, device):
    rows = []
    for _ in range(n):
        pair = env.sample_coupled_fork(rng)
        rows.append((pair, env.get_snapshot()))
    pairs, snapshots = zip(*rows)

    def actions(which):
        return torch.tensor(np.stack([getattr(p, which) for p in pairs]), device=device, dtype=torch.float32)

    return Queries(
        frames([p.parent_obs for p in pairs], device),
        actions("action_a"),
        actions("action_b"),
        frames([p.outcome_a.obs for p in pairs], device),
        frames([p.outcome_b.obs for p in pairs], device),
        np.stack([p.parent_state for p in pairs]),
        np.stack([p.outcome_b.next_state for p in pairs]),
        np.array(
            [[p.outcome_a.info.get("contact", False), p.outcome_b.info.get("contact", False)] for p in pairs]
        ),
        list(snapshots),
        [p.disturbance for p in pairs],
    )


def collect_splits(env, cfg, seed, device):
    streams = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(4)]
    factual = collect_logs(env, streams[0], cfg["factual"], 1, device)
    logs = collect_logs(env, streams[1], cfg["episodes"], cfg["persistence"], device)
    pool = collect_queries(env, streams[2], cfg["forks"], device)
    test = collect_queries(env, streams[3], cfg["test"], device)
    split = round(0.85 * len(pool.a))
    assert_disjoint_parents(
        factual=factual.states,
        logs=logs.states,
        train=pool.states[:split],
        val=pool.states[split:],
        test=test.states,
    )
    return factual, logs, pool, test, split


@dataclass
class Pairs:
    z: torch.Tensor
    a: torch.Tensor
    b: torch.Tensor
    ya: torch.Tensor
    yb: torch.Tensor
    ma: torch.Tensor
    mb: torch.Tensor
    sa: torch.Tensor
    sb: torch.Tensor
    ca: torch.Tensor
    cb: torch.Tensor
    z_alt: torch.Tensor
    weights: torch.Tensor

    def __getitem__(self, index):
        return Pairs(*(getattr(self, f.name)[index] for f in fields(self)))

    def symmetric_args(self):
        return self.z, self.a, self.b, self.ya, self.yb, self.ma, self.mb, self.sa, self.sb

    def forward_args(self):
        return self.mb, self.z, self.a, self.b, self.ya - self.ma, self.sa, self.sb
