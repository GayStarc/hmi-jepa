"""WallBounce-2D environment: slotted reflective barrier & state-feedback policy excitation eta."""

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


@ENV_REGISTRY.register("wall_bounce")
class WallBounceEnv(CounterfactualEnv):
    """2D particle bouncing off a central slotted barrier with configurable logging excitation eta_policy."""

    name = "wall_bounce"
    state_dim = 2
    action_dim = 2
    readout_dim = 2
    action_limit = 1.0

    def __init__(
        self,
        image_size: int = 64,
        eta_policy: float = 1.0,
        step_scale: float = 0.48,
        noise_sigma: float = 0.14,
        wall_x: float = 0.20,
        slot_half_y: float = 0.24,
        distractor: bool = False,
    ) -> None:
        super().__init__(image_size=image_size, distractor=distractor)
        self.eta_policy = float(eta_policy)
        self.step_scale = float(step_scale)
        self.noise_sigma = float(noise_sigma)
        self.wall_x = float(wall_x)
        self.slot_half_y = float(slot_half_y)
        self._feedback_m = np.array([[0.65, 0.20], [-0.20, 0.65]], dtype=np.float64)
        self._state = np.zeros(self.state_dim, dtype=np.float64)

    def reset(self, rng: np.random.Generator) -> np.ndarray:
        x = rng.uniform(-0.65, self.wall_x - 0.12)
        y = rng.uniform(-0.65, 0.65)
        self._state = np.array([x, y], dtype=np.float64)
        return self._state.copy()

    def sample_action(self, rng: np.random.Generator, state: Optional[np.ndarray] = None) -> np.ndarray:
        s = self._state if state is None else state
        if self.eta_policy >= 0.999:
            return rng.uniform(-self.action_limit, self.action_limit, size=(2,)).astype(np.float64)
        # Proposition 2 logging policy: a = -M s + eta_policy * zeta
        base = -self._feedback_m @ s
        zeta = rng.uniform(-self.action_limit, self.action_limit, size=(2,))
        return np.clip((1.0 - self.eta_policy) * base + self.eta_policy * zeta, -self.action_limit, self.action_limit)

    def sample_disturbance(self, rng: np.random.Generator, state: Optional[np.ndarray] = None) -> np.ndarray:
        return rng.normal(0.0, 1.0, size=(2,)).astype(np.float64)

    def step_with_disturbance(
        self,
        action: np.ndarray,
        disturbance: np.ndarray,
        render_rng: Optional[np.random.Generator] = None,
    ) -> StepResult:
        a = np.clip(np.asarray(action, dtype=np.float64), -self.action_limit, self.action_limit)
        eps = np.asarray(disturbance, dtype=np.float64)
        prev = self._state.copy()
        prop = prev + self.step_scale * a + self.noise_sigma * eps

        hit_wall = False
        # Check crossing of slotted barrier at x = wall_x
        if (prev[0] < self.wall_x <= prop[0]) or (prev[0] > self.wall_x >= prop[0]):
            t_hit = (self.wall_x - prev[0]) / (prop[0] - prev[0] + 1e-12)
            y_cross = prev[1] + t_hit * (prop[1] - prev[1])
            if abs(y_cross) > self.slot_half_y:
                hit_wall = True
                # Mirror reflection across x = wall_x (flips x-residual sign)
                prop[0] = 2.0 * self.wall_x - prop[0]

        # Outer arena reflective boundaries
        for axis in (0, 1):
            if prop[axis] > 0.88:
                hit_wall = True
                prop[axis] = 2.0 * 0.88 - prop[axis]
            elif prop[axis] < -0.88:
                hit_wall = True
                prop[axis] = -2.0 * 0.88 - prop[axis]

        nxt = np.clip(prop, -0.88, 0.88)
        self._state = nxt
        obs = self.render(nxt, rng=render_rng)
        return StepResult(
            next_state=nxt.copy(),
            obs=obs,
            readout=self.extract_readout(nxt, prev),
            disturbance=eps.copy(),
            info={"hit_wall": bool(hit_wall), "contact": bool(hit_wall)},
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
        img = blank_canvas(sz, (0.95, 0.95, 0.93))
        if self.distractor:
            img = apply_dynamic_distractor(img, rng)
        # Draw top & bottom segments of slotted barrier
        draw_rect(img, xx, yy, self.wall_x, 0.5 * (self.slot_half_y + 1.0), 0.035, 0.5 * (1.0 - self.slot_half_y), (0.22, 0.24, 0.30))
        draw_rect(img, xx, yy, self.wall_x, -0.5 * (self.slot_half_y + 1.0), 0.035, 0.5 * (1.0 - self.slot_half_y), (0.22, 0.24, 0.30))
        if goal_state is not None:
            draw_ring(img, xx, yy, float(goal_state[0]), float(goal_state[1]), 0.10, 0.025, (0.95, 0.72, 0.10))
        draw_circle(img, xx, yy, float(s[0]), float(s[1]), 0.075, (0.16, 0.52, 0.86), outline=(0.1, 0.1, 0.1))
        return img
