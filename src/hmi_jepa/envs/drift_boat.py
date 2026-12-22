"""DriftBoat (2D) environment: spatial current gradient with eddy scale L in [1.25, 1000]."""

from __future__ import annotations

from typing import Optional

import numpy as np

from ..registry import ENV_REGISTRY
from .base import CounterfactualEnv, StepResult
from .renderer import apply_dynamic_distractor, blank_canvas, draw_circle, draw_ring, make_grid


@ENV_REGISTRY.register("drift_boat")
class DriftBoatEnv(CounterfactualEnv):
    """2D boat navigating a spatially varying current field parameterized by eddy wavelength L."""

    name = "drift_boat"
    state_dim = 2
    action_dim = 2
    readout_dim = 2
    action_limit = 1.0

    def __init__(
        self,
        image_size: int = 64,
        eddy_length: float = 2.5,
        step_scale: float = 0.25,
        current_sigma: float = 0.16,
        distractor: bool = False,
    ) -> None:
        super().__init__(image_size=image_size, distractor=distractor)
        self.eddy_length = float(eddy_length)
        self.step_scale = float(step_scale)
        self.current_sigma = float(current_sigma)
        self._state = np.zeros(self.state_dim, dtype=np.float64)

    def reset(self, rng: np.random.Generator) -> np.ndarray:
        self._state = rng.uniform(-0.30, 0.30, size=(2,)).astype(np.float64)
        return self._state.copy()

    def sample_action(self, rng: np.random.Generator, state: Optional[np.ndarray] = None) -> np.ndarray:
        return rng.uniform(-self.action_limit, self.action_limit, size=(2,)).astype(np.float64)

    def sample_disturbance(self, rng: np.random.Generator, state: Optional[np.ndarray] = None) -> np.ndarray:
        # 4D harmonic eddy coefficients: (c_x, s_x, c_y, s_y) ~ N(0, I)
        return rng.normal(0.0, 1.0, size=(4,)).astype(np.float64)

    def _current_at(self, pos: np.ndarray, eps: np.ndarray) -> np.ndarray:
        # Spatial harmonic eddy evaluated at pos; as L -> 1000, cos -> 1 and sin -> 0 (purely additive)
        k = (2.0 * np.pi) / max(self.eddy_length, 1e-3)
        # Normalize boat-length scale (~0.25 arena units)
        px = pos[0] / 0.25
        py = pos[1] / 0.25
        ux = eps[0] * np.cos(k * px) + eps[1] * np.sin(k * py)
        uy = eps[2] * np.cos(k * py) + eps[3] * np.sin(k * px)
        return self.current_sigma * np.array([ux, uy], dtype=np.float64)

    def step_with_disturbance(
        self,
        action: np.ndarray,
        disturbance: np.ndarray,
        render_rng: Optional[np.random.Generator] = None,
    ) -> StepResult:
        a = np.clip(np.asarray(action, dtype=np.float64), -self.action_limit, self.action_limit)
        eps = np.asarray(disturbance, dtype=np.float64)
        prev = self._state.copy()
        # Midpoint evaluation couples action-induced displacement with spatial eddy gradient
        mid = prev + 0.5 * self.step_scale * a
        drift = self._current_at(mid, eps)
        nxt = np.clip(prev + self.step_scale * a + drift, -0.92, 0.92)
        self._state = nxt
        obs = self.render(nxt, rng=render_rng)
        return StepResult(
            next_state=nxt.copy(),
            obs=obs,
            readout=self.extract_readout(nxt, prev),
            disturbance=eps.copy(),
            info={"drift": drift.copy(), "eddy_length": self.eddy_length},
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
        img = blank_canvas(sz, (0.07, 0.34, 0.54))
        # Subtle water ripple lines
        ripples = 0.03 * np.sin(8.0 * np.pi * yy)
        img = np.clip(img + ripples[..., None], 0.0, 1.0)
        if self.distractor:
            img = apply_dynamic_distractor(img, rng)
        if goal_state is not None:
            draw_ring(img, xx, yy, float(goal_state[0]), float(goal_state[1]), 0.11, 0.025, (0.98, 0.82, 0.18))
        draw_circle(img, xx, yy, float(s[0]), float(s[1]), 0.09, (0.95, 0.42, 0.14), outline=(1.0, 1.0, 1.0))
        return img
