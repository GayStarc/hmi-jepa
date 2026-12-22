"""Abstract protocol and data containers for zero-error restorable counterfactual envs."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, Optional

import numpy as np


@dataclass(frozen=True)
class StateSnapshot:
    """Immutable exact state snapshot supporting bit-exact restoration."""

    state: np.ndarray
    meta: Dict[str, Any] = field(default_factory=dict)

    def clone(self) -> "StateSnapshot":
        return StateSnapshot(state=self.state.copy(), meta=dict(self.meta))


@dataclass
class StepResult:
    """Single macro-step transition outcome."""

    next_state: np.ndarray
    obs: np.ndarray  # float32 [H, W, 3] in [0, 1]
    readout: np.ndarray
    disturbance: np.ndarray
    info: Dict[str, Any] = field(default_factory=dict)


@dataclass
class CoupledFork:
    """Same-state, same-disturbance paired counterfactual transition."""

    parent_state: np.ndarray
    parent_obs: np.ndarray
    parent_readout: np.ndarray
    action_a: np.ndarray
    action_b: np.ndarray
    disturbance: np.ndarray
    outcome_a: StepResult
    outcome_b: StepResult


class CounterfactualEnv(ABC):
    """Unified interface for 2D CF-LeapBench and 3D MuJoCo OGBench Cube environments."""

    name: str
    state_dim: int
    action_dim: int
    readout_dim: int
    action_limit: float = 1.0

    def __init__(self, image_size: int = 64, distractor: bool = False) -> None:
        self.image_size = int(image_size)
        self.distractor = bool(distractor)
        self._state: np.ndarray = np.zeros(1, dtype=np.float64)

    @abstractmethod
    def reset(self, rng: np.random.Generator) -> np.ndarray:
        """Reset to a random valid physical state and return state copy."""

    def get_snapshot(self) -> StateSnapshot:
        return StateSnapshot(state=self._state.copy())

    def restore_snapshot(self, snapshot: StateSnapshot) -> None:
        self._state = snapshot.state.astype(np.float64, copy=True)

    @abstractmethod
    def sample_action(self, rng: np.random.Generator, state: Optional[np.ndarray] = None) -> np.ndarray:
        """Sample a logging-policy action."""

    @abstractmethod
    def sample_disturbance(self, rng: np.random.Generator, state: Optional[np.ndarray] = None) -> np.ndarray:
        """Sample unobserved event disturbance eps_t independent of action."""

    @abstractmethod
    def step_with_disturbance(
        self,
        action: np.ndarray,
        disturbance: np.ndarray,
        render_rng: Optional[np.random.Generator] = None,
    ) -> StepResult:
        """Advance one macro-step from current internal state under fixed disturbance."""

    @abstractmethod
    def extract_readout(self, state: np.ndarray, prev_state: Optional[np.ndarray] = None) -> np.ndarray:
        """Extract physical evaluation readout vector from full physical state."""

    @abstractmethod
    def render(
        self,
        state: Optional[np.ndarray] = None,
        size: Optional[int] = None,
        rng: Optional[np.random.Generator] = None,
        goal_state: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Render RGB image float32 [H, W, 3] in [0, 1]."""

    def sample_coupled_fork(
        self,
        rng: np.random.Generator,
        action_a: Optional[np.ndarray] = None,
        action_b: Optional[np.ndarray] = None,
    ) -> CoupledFork:
        """Sample exact same-state, same-disturbance counterfactual pair (a, a')."""
        s0 = self.reset(rng)
        snap = self.get_snapshot()
        obs0 = self.render(s0, rng=rng)
        rd0 = self.extract_readout(s0)
        eps = self.sample_disturbance(rng, s0)
        a = self.sample_action(rng, s0) if action_a is None else np.asarray(action_a, dtype=np.float64)
        b = self.sample_action(rng, s0) if action_b is None else np.asarray(action_b, dtype=np.float64)

        out_a = self.step_with_disturbance(a, eps, render_rng=rng)
        self.restore_snapshot(snap)
        out_b = self.step_with_disturbance(b, eps, render_rng=rng)
        self.restore_snapshot(snap)

        return CoupledFork(
            parent_state=s0,
            parent_obs=obs0,
            parent_readout=rd0,
            action_a=a,
            action_b=b,
            disturbance=eps,
            outcome_a=out_a,
            outcome_b=out_b,
        )

    def verify_exact_restoration(self, n_trials: int = 32, seed: int = 0) -> float:
        """Verify max |s_restored - s_orig| == 0.0 across random transitions."""
        rng = np.random.default_rng(seed)
        max_err = 0.0
        for _ in range(n_trials):
            s0 = self.reset(rng)
            snap = self.get_snapshot()
            eps = self.sample_disturbance(rng, s0)
            a = self.sample_action(rng, s0)
            out1 = self.step_with_disturbance(a, eps)
            self.restore_snapshot(snap)
            err_state = float(np.max(np.abs(self._state - s0)))
            out2 = self.step_with_disturbance(a, eps)
            err_step = float(np.max(np.abs(out1.next_state - out2.next_state)))
            max_err = max(max_err, err_state, err_step)
        return max_err
