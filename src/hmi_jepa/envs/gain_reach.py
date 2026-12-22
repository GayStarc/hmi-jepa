"""GainReach-Dial (2D) environment: 2-DOF planar arm with hybrid offset-to-gain dial lambda."""

from __future__ import annotations

from typing import Optional

import numpy as np

from ..registry import ENV_REGISTRY
from .base import CounterfactualEnv, StepResult
from .renderer import (
    apply_dynamic_distractor,
    blank_canvas,
    draw_circle,
    draw_ring,
    draw_segment,
    make_grid,
)


@ENV_REGISTRY.register("gain_reach")
class GainReachEnv(CounterfactualEnv):
    """2-DOF arm with exact gain-dial factor alpha(a) = (1 - lambda) + lambda * a / a_max.

    Reproduces Balestriero et al.'s analytical rho_RR(lambda) = 2*lambda^2 / (3*((1-lambda)^2 + lambda^2/3))
    in joint space, plus folded cos(q1) and end-effector (x_ee, y_ee) readouts.
    """

    name = "gain_reach"
    state_dim = 2  # (q1, q2) in radians
    action_dim = 2
    readout_dim = 2  # joint space by default; helper provides EE and folded cos/sin
    action_limit = 1.0

    def __init__(
        self,
        image_size: int = 64,
        gain_lambda: float = 0.0,
        step_scale: float = 0.55,
        noise_sigma: float = 0.55,
        l1: float = 0.42,
        l2: float = 0.36,
        readout_type: str = "joints",  # "joints", "ee", "cos_q1", "sin_q1"
        distractor: bool = False,
    ) -> None:
        super().__init__(image_size=image_size, distractor=distractor)
        self.gain_lambda = float(gain_lambda)
        self.step_scale = float(step_scale)
        self.noise_sigma = float(noise_sigma)
        self.l1 = float(l1)
        self.l2 = float(l2)
        self.readout_type = str(readout_type)
        self.readout_dim = 1 if self.readout_type in ("cos_q1", "sin_q1") else 2
        self._state = np.zeros(self.state_dim, dtype=np.float64)

    @staticmethod
    def theoretical_rho_rr(gain_lambda: float) -> float:
        lam = float(gain_lambda)
        denom = 3.0 * ((1.0 - lam) ** 2 + (lam ** 2) / 3.0)
        return (2.0 * lam ** 2) / denom

    def forward_kinematics(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        q1, q2 = float(q[0]), float(q[1])
        elbow = np.array([self.l1 * np.cos(q1), self.l1 * np.sin(q1)], dtype=np.float64)
        ee = elbow + np.array([self.l2 * np.cos(q1 + q2), self.l2 * np.sin(q1 + q2)], dtype=np.float64)
        return elbow, ee

    def reset(self, rng: np.random.Generator) -> np.ndarray:
        self._state = rng.uniform(-1.1, 1.1, size=(2,)).astype(np.float64)
        return self._state.copy()

    def sample_action(self, rng: np.random.Generator, state: Optional[np.ndarray] = None) -> np.ndarray:
        return rng.uniform(-self.action_limit, self.action_limit, size=(2,)).astype(np.float64)

    def sample_disturbance(self, rng: np.random.Generator, state: Optional[np.ndarray] = None) -> np.ndarray:
        return rng.normal(0.0, 1.0, size=(2,)).astype(np.float64)

    def alpha(self, action: np.ndarray) -> np.ndarray:
        lam = self.gain_lambda
        return (1.0 - lam) + lam * (action / self.action_limit)

    def step_with_disturbance(
        self,
        action: np.ndarray,
        disturbance: np.ndarray,
        render_rng: Optional[np.random.Generator] = None,
    ) -> StepResult:
        a = np.clip(np.asarray(action, dtype=np.float64), -self.action_limit, self.action_limit)
        eps = np.asarray(disturbance, dtype=np.float64)
        prev = self._state.copy()
        gain_factor = self.alpha(a)
        nxt = prev + self.step_scale * a + self.noise_sigma * gain_factor * eps
        self._state = nxt
        obs = self.render(nxt, rng=render_rng)
        _, ee = self.forward_kinematics(nxt)
        return StepResult(
            next_state=nxt.copy(),
            obs=obs,
            readout=self.extract_readout(nxt, prev),
            disturbance=eps.copy(),
            info={
                "ee": ee,
                "cos_q1": float(np.cos(nxt[0])),
                "sin_q1": float(np.sin(nxt[0])),
                "alpha": gain_factor.copy(),
            },
        )

    def extract_readout(self, state: np.ndarray, prev_state: Optional[np.ndarray] = None) -> np.ndarray:
        if self.readout_type == "joints":
            return state.astype(np.float32, copy=True)
        if self.readout_type == "ee":
            _, ee = self.forward_kinematics(state)
            return ee.astype(np.float32)
        if self.readout_type == "cos_q1":
            return np.array([np.cos(state[0])], dtype=np.float32)
        if self.readout_type == "sin_q1":
            return np.array([np.sin(state[0])], dtype=np.float32)
        raise ValueError(f"Unknown readout_type: {self.readout_type}")

    def render(
        self,
        state: Optional[np.ndarray] = None,
        size: Optional[int] = None,
        rng: Optional[np.random.Generator] = None,
        goal_state: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        q = self._state if state is None else state
        sz = self.image_size if size is None else int(size)
        xx, yy = make_grid(sz)
        img = blank_canvas(sz, (0.95, 0.96, 0.98))
        if self.distractor:
            img = apply_dynamic_distractor(img, rng)
        elbow, ee = self.forward_kinematics(q)
        if goal_state is not None:
            _, goal_ee = self.forward_kinematics(goal_state)
            draw_ring(img, xx, yy, float(goal_ee[0]), float(goal_ee[1]), 0.09, 0.02, (0.95, 0.72, 0.12))
        draw_segment(img, xx, yy, 0.0, 0.0, float(elbow[0]), float(elbow[1]), 0.045, (0.18, 0.36, 0.72))
        draw_segment(
            img, xx, yy, float(elbow[0]), float(elbow[1]), float(ee[0]), float(ee[1]), 0.038, (0.14, 0.62, 0.45)
        )
        draw_circle(img, xx, yy, 0.0, 0.0, 0.06, (0.20, 0.20, 0.24))
        draw_circle(img, xx, yy, float(elbow[0]), float(elbow[1]), 0.05, (0.12, 0.24, 0.50))
        draw_circle(img, xx, yy, float(ee[0]), float(ee[1]), 0.065, (0.88, 0.22, 0.22))
        return img
