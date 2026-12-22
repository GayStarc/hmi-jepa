"""ContactPush-2D environment: small stochastic pusher + large block with 4 contact quadrants."""

from __future__ import annotations

from typing import Optional

import numpy as np

from ..registry import ENV_REGISTRY
from .base import CounterfactualEnv, StepResult
from .renderer import (
    apply_dynamic_distractor,
    blank_canvas,
    draw_circle,
    draw_rect,
    draw_ring,
    make_grid,
)


@ENV_REGISTRY.register("contact_push")
class ContactPushEnv(CounterfactualEnv):
    """2D pusher + movable block (~41% contact rate) exposing 4 contact quadrants & visual predictability bias.

    State: [px, py, bx, by] (pusher center, block center).
    Readout: [px, py, bx, by] (full pose) with block displacement available in info.
    """

    name = "contact_push"
    state_dim = 4
    action_dim = 2
    readout_dim = 4
    action_limit = 1.0

    def __init__(
        self,
        image_size: int = 64,
        disturbance_mode: str = "actuator_offset",  # "actuator_offset" or "block_friction"
        pusher_radius: float = 0.065,
        block_half_size: float = 0.17,
        step_scale: float = 0.42,
        offset_sigma: float = 0.14,
        distractor: bool = False,
    ) -> None:
        super().__init__(image_size=image_size, distractor=distractor)
        self.disturbance_mode = str(disturbance_mode)
        self.pusher_radius = float(pusher_radius)
        self.block_half_size = float(block_half_size)
        self.step_scale = float(step_scale)
        self.offset_sigma = float(offset_sigma)
        self.contact_radius = self.pusher_radius + self.block_half_size
        self._state = np.zeros(self.state_dim, dtype=np.float64)

    def reset(self, rng: np.random.Generator) -> np.ndarray:
        # Place block near center and pusher in a near-contact ring so contact rate ~41%
        bx, by = rng.uniform(-0.22, 0.22, size=(2,))
        angle = rng.uniform(0.0, 2.0 * np.pi)
        dist = rng.uniform(self.contact_radius + 0.04, self.contact_radius + 0.24)
        px = np.clip(bx + dist * np.cos(angle), -0.82, 0.82)
        py = np.clip(by + dist * np.sin(angle), -0.82, 0.82)
        self._state = np.array([px, py, bx, by], dtype=np.float64)
        return self._state.copy()

    def sample_action(self, rng: np.random.Generator, state: Optional[np.ndarray] = None) -> np.ndarray:
        return rng.uniform(-self.action_limit, self.action_limit, size=(2,)).astype(np.float64)

    def sample_disturbance(self, rng: np.random.Generator, state: Optional[np.ndarray] = None) -> np.ndarray:
        if self.disturbance_mode == "actuator_offset":
            return rng.normal(0.0, 1.0, size=(2,)).astype(np.float64)
        # block_friction: scalar friction/slide multiplier
        return rng.uniform(0.35, 1.35, size=(1,)).astype(np.float64)

    def step_with_disturbance(
        self,
        action: np.ndarray,
        disturbance: np.ndarray,
        render_rng: Optional[np.random.Generator] = None,
    ) -> StepResult:
        a = np.clip(np.asarray(action, dtype=np.float64), -self.action_limit, self.action_limit)
        eps = np.asarray(disturbance, dtype=np.float64)
        prev = self._state.copy()
        p = prev[:2].copy()
        b = prev[2:].copy()

        if self.disturbance_mode == "actuator_offset":
            delta_p = self.step_scale * a + self.offset_sigma * eps[:2]
            slide_gain = 0.85
        else:
            delta_p = self.step_scale * a
            slide_gain = float(eps[0])

        # Sub-step swept collision for crisp, exact deterministic contact switches
        n_sub = 8
        dp_sub = delta_p / n_sub
        contact = False
        for _ in range(n_sub):
            p = np.clip(p + dp_sub, -0.88, 0.88)
            diff = b - p
            dist = float(np.linalg.norm(diff))
            if dist < self.contact_radius:
                contact = True
                normal = diff / max(dist, 1e-6)
                penetration = self.contact_radius - dist
                b = np.clip(b + slide_gain * penetration * normal, -0.78, 0.78)
                p = b - self.contact_radius * normal

        nxt = np.concatenate([p, b], axis=0)
        self._state = nxt
        obs = self.render(nxt, rng=render_rng)
        return StepResult(
            next_state=nxt.copy(),
            obs=obs,
            readout=self.extract_readout(nxt, prev),
            disturbance=eps.copy(),
            info={
                "contact": bool(contact),
                "block_disp": (b - prev[2:]).copy(),
                "pusher_pos": p.copy(),
                "block_pos": b.copy(),
            },
        )

    def extract_readout(self, state: np.ndarray, prev_state: Optional[np.ndarray] = None) -> np.ndarray:
        return state.astype(np.float32, copy=True)

    def render(
        self,
        state: Optional[np.ndarray] = None,
        size: Optional[int] = None,
        rng: Optional[np.random.Generator] = None,
        goal_state: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        s = self._state if state is None else state
        sz = self.image_size if size is None else int(size)
        xx, yy = make_grid(sz)
        img = blank_canvas(sz, (0.94, 0.94, 0.96))
        if self.distractor:
            img = apply_dynamic_distractor(img, rng)
        if goal_state is not None:
            draw_ring(img, xx, yy, float(goal_state[2]), float(goal_state[3]), 0.18, 0.025, (0.96, 0.76, 0.14))
        # Large visually dominant block vs small stochastic pusher (visual predictability bias)
        draw_rect(
            img, xx, yy, float(s[2]), float(s[3]), self.block_half_size, self.block_half_size, (0.20, 0.45, 0.85)
        )
        draw_circle(
            img, xx, yy, float(s[0]), float(s[1]), self.pusher_radius, (0.90, 0.25, 0.20), outline=(0.15, 0.15, 0.15)
        )
        return img
