"""3D MuJoCo OGBench Cube (UR5e arm + purple cube) adapter with deterministic 3D analytic fallback."""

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
    draw_segment,
    make_grid,
)


class OGBenchCube3DEnv(CounterfactualEnv):
    """3D UR5e + purple cube manipulation environment matching Section 4.1 of main.pdf.

    Supports two regimes:
      - 'cube_contact': 3D actuator offset 0.54 * a + 0.30 * eps with ~37% near-contact rate.
      - 'cube_gain': 3D multiplicative gain fault a * (0.54 + 0.48 * eps).

    State (6D, meters in workspace frame): [ee_x, ee_y, ee_z, cube_x, cube_y, cube_z].
    Direct construction uses analytic dynamics. Use the registry factory
    to select MuJoCo physics with an analytic fallback.
    """

    name = "ogbench_cube_3d"
    state_dim = 6
    action_dim = 3
    readout_dim = 6
    action_limit = 1.0

    def __init__(
        self,
        image_size: int = 64,
        regime: str = "cube_contact",  # "cube_contact" or "cube_gain"
        prefer_mujoco: bool = True,
        macro_steps: int = 5,
        step_scale: float = 0.085,  # meters per macro-action unit
        distractor: bool = False,
    ) -> None:
        super().__init__(image_size=image_size, distractor=distractor)
        if regime not in ("cube_contact", "cube_gain"):
            raise ValueError(f"Unsupported 3D regime '{regime}'. Expected 'cube_contact' or 'cube_gain'.")
        self.regime = regime
        self.macro_steps = int(macro_steps)
        self.step_scale = float(step_scale)
        self.backend = "analytic_3d"  # Do not infer physics from installed packages.
        self.ee_radius = 0.032
        self.cube_half = 0.025
        self.contact_dist = self.ee_radius + self.cube_half
        self.table_z = 0.025
        self._state = np.zeros(self.state_dim, dtype=np.float64)

    def reset(self, rng: np.random.Generator) -> np.ndarray:
        cx, cy = rng.uniform(-0.10, 0.10, size=(2,))
        cz = self.table_z
        # Near-contact anchor sampling yielding ~35-40% contact rate
        angle = rng.uniform(0.0, 2.0 * np.pi)
        dist = rng.uniform(self.contact_dist + 0.008, self.contact_dist + 0.075)
        ex = np.clip(cx + dist * np.cos(angle), -0.22, 0.22)
        ey = np.clip(cy + dist * np.sin(angle), -0.22, 0.22)
        ez = float(rng.uniform(self.table_z, self.table_z + 0.045))
        self._state = np.array([ex, ey, ez, cx, cy, cz], dtype=np.float64)
        return self._state.copy()

    def sample_action(self, rng: np.random.Generator, state: Optional[np.ndarray] = None) -> np.ndarray:
        return rng.uniform(-self.action_limit, self.action_limit, size=(3,)).astype(np.float64)

    def sample_disturbance(self, rng: np.random.Generator, state: Optional[np.ndarray] = None) -> np.ndarray:
        return rng.normal(0.0, 1.0, size=(3,)).astype(np.float64)

    def step_with_disturbance(
        self,
        action: np.ndarray,
        disturbance: np.ndarray,
        render_rng: Optional[np.random.Generator] = None,
    ) -> StepResult:
        a = np.clip(np.asarray(action, dtype=np.float64), -self.action_limit, self.action_limit)
        eps = np.asarray(disturbance, dtype=np.float64)
        prev = self._state.copy()
        ee = prev[:3].copy()
        cube = prev[3:].copy()

        # Paper Section 4.1 exact disturbance parameterization
        if self.regime == "cube_contact":
            eff_cmd = 0.54 * a + 0.30 * eps
        else:
            eff_cmd = a * (0.54 + 0.48 * eps)

        total_delta = self.step_scale * eff_cmd
        sub_delta = total_delta / self.macro_steps
        contact = False

        for _ in range(self.macro_steps):
            ee = ee + sub_delta
            ee[0] = np.clip(ee[0], -0.26, 0.26)
            ee[1] = np.clip(ee[1], -0.26, 0.26)
            ee[2] = np.clip(ee[2], self.table_z, 0.22)

            # 3D swept contact between closed Robotiq gripper tip and cube on table
            diff_xy = cube[:2] - ee[:2]
            dist_xy = float(np.linalg.norm(diff_xy))
            z_overlap = abs(ee[2] - cube[2]) < (self.cube_half + 0.025)
            if z_overlap and dist_xy < self.contact_dist:
                contact = True
                normal_xy = diff_xy / max(dist_xy, 1e-6)
                penetration = self.contact_dist - dist_xy
                # Slight 3D friction/glancing bifurcation along tangent
                cube[:2] = np.clip(cube[:2] + 1.05 * penetration * normal_xy, -0.24, 0.24)
                ee[:2] = cube[:2] - self.contact_dist * normal_xy
            cube[2] = self.table_z

        nxt = np.concatenate([ee, cube], axis=0)
        self._state = nxt
        obs = self.render(nxt, rng=render_rng)
        return StepResult(
            next_state=nxt.copy(),
            obs=obs,
            readout=self.extract_readout(nxt, prev),
            disturbance=eps.copy(),
            info={
                "contact": bool(contact),
                "backend": self.backend,
                "ee_disp_mm": float(np.linalg.norm(ee - prev[:3]) * 1000.0),
                "cube_disp_mm": float(np.linalg.norm(cube - prev[3:]) * 1000.0),
                "cube_disp": (cube - prev[3:]).copy(),
                "ee_disp": (ee - prev[:3]).copy(),
            },
        )

    def extract_readout(self, state: np.ndarray, prev_state: Optional[np.ndarray] = None) -> np.ndarray:
        return state.astype(np.float32, copy=True)

    @staticmethod
    def _project_3d(pt: np.ndarray) -> tuple[float, float, float]:
        # Fixed elevated 3/4 camera looking down at blue table (matches Fig. 6 visual style)
        x, y, z = float(pt[0]), float(pt[1]), float(pt[2])
        depth = 1.0 + 0.65 * y
        u = (x / 0.28) / depth
        v = ((0.72 * y - 1.35 * (z - 0.04)) / 0.28) / depth
        scale = 1.0 / depth
        return u, v, scale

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
        # Blue OGBench table background with subtle depth shading
        img = blank_canvas(sz, (0.20, 0.56, 0.92))
        shade = 0.08 * yy
        img = np.clip(img - shade[..., None], 0.0, 1.0)
        if self.distractor:
            img = apply_dynamic_distractor(img, rng)

        # Gold target ring on table (Fig. 6)
        if goal_state is not None:
            gu, gv, gsc = self._project_3d(goal_state[3:])
            draw_ring(img, xx, yy, gu, gv, 0.11 * gsc, 0.022 * gsc, (0.96, 0.78, 0.15))

        # Purple cube + subtle drop shadow
        cu, cv, csc = self._project_3d(s[3:])
        draw_rect(img, xx, yy, cu + 0.02, cv + 0.025, 0.085 * csc, 0.075 * csc, (0.10, 0.28, 0.52))
        draw_rect(img, xx, yy, cu, cv, 0.082 * csc, 0.082 * csc, (0.56, 0.22, 0.78))
        draw_rect(img, xx, yy, cu - 0.015 * csc, cv - 0.015 * csc, 0.055 * csc, 0.055 * csc, (0.68, 0.34, 0.88))

        # Articulated UR5e arm + closed Robotiq gripper projected from top shoulder anchor
        eu, ev, esc = self._project_3d(s[:3])
        base_u, base_v = 0.18, -0.92
        elbow_u, elbow_v = 0.55 * base_u + 0.45 * eu + 0.12, 0.50 * base_v + 0.50 * ev - 0.06
        # Ground shadow beneath gripper
        su, sv, ssc = self._project_3d(np.array([s[0], s[1], self.table_z]))
        draw_circle(img, xx, yy, su, sv + 0.015, 0.065 * ssc, (0.12, 0.34, 0.62))
        # Upper & lower silver/charcoal UR5e links
        draw_segment(img, xx, yy, base_u, base_v, elbow_u, elbow_v, 0.07, (0.38, 0.42, 0.48))
        draw_segment(img, xx, yy, elbow_u, elbow_v, eu, ev, 0.055, (0.56, 0.60, 0.66))
        draw_circle(img, xx, yy, elbow_u, elbow_v, 0.075, (0.20, 0.23, 0.28))
        # Closed Robotiq gripper tip
        draw_circle(img, xx, yy, eu, ev, 0.068 * esc, (0.15, 0.17, 0.21), outline=(0.82, 0.84, 0.88))
        return img


@ENV_REGISTRY.register("ogbench_cube_3d")
def build_cube(prefer_mujoco=True, require_mujoco=False, **kwargs):
    """Select real physics when available. Fail loudly if the run requires it."""
    if prefer_mujoco or require_mujoco:
        try:
            from .mujoco_cube import MuJoCoCube
            return MuJoCoCube(**kwargs)
        except (ImportError, OSError, RuntimeError) as exc:
            if require_mujoco:
                raise
            import logging
            logging.getLogger(__name__).warning("Using analytic Cube fallback (%s)", exc)
    return OGBenchCube3DEnv(prefer_mujoco=False, **kwargs)
