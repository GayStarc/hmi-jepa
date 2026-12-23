"""Optional real OGBench CubeEnv dynamics, exact MuJoCo integration snapshots."""

import os

import numpy as np

from .base import StateSnapshot, StepResult
from .ogbench_cube_3d import OGBenchCube3DEnv
from .renderer import apply_dynamic_distractor


class MuJoCoCube(OGBenchCube3DEnv):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        if not os.environ.get("DISPLAY"):
            os.environ.setdefault("MUJOCO_GL", "osmesa" if os.path.exists("/dev/alixpu_ppu0") else "egl")
        import mujoco as mj
        from ogbench.manipspace.envs.cube_env import CubeEnv

        self.mj = mj
        self.backend = "mujoco"
        self.sim = s = CubeEnv(
            "single",
            ob_type="states",
            mode="data_collection",
            width=256,
            height=256,
            visualize_info=False,
            terminate_at_goal=False,
            permute_blocks=False,
        )
        s.reset(seed=0)
        self.renderers = {}
        self.spec = mj.mjtState.mjSTATE_INTEGRATION
        self.cube_body = s.model.jnt_bodyid[s.model.joint("object_joint_0").id]
        for gid in s._cube_geom_ids_list[0]:
            s.model.geom_rgba[gid] = [0.65, 0.23, 0.92, 1]
        for gid in s._cube_target_geom_ids_list[0]:
            s.model.geom_rgba[gid, 3] = 0
        # Start every episode with an already closed gripper.
        s.data.ctrl[s._arm_actuator_ids] = s.data.qpos[s._arm_joint_ids]
        s.data.ctrl[s._gripper_actuator_ids] = 255
        mj.mj_step(s.model, s.data, nstep=400)
        self.closed = s.data.qpos.copy()
        self.render()

    def close(self):
        for r in self.renderers.values():
            r.close()
        self.renderers.clear()
        self.sim.close()

    def _read(self):
        s = self.sim
        return np.r_[s.data.site_xpos[s._pinch_site_id], s.data.joint("object_joint_0").qpos[:3]]

    def reset(self, rng):
        from ogbench.manipspace import lie

        s = self.sim
        self.mj.mj_resetData(s.model, s.data)
        s.data.qpos[:] = self.closed
        cube = np.r_[rng.uniform(0.36, 0.49), rng.uniform(-0.12, 0.12), 0.0201]
        angle = rng.uniform(-np.pi, np.pi)
        offset = rng.uniform(0.045, 0.078) * np.array([np.cos(angle), np.sin(angle)])
        tip = np.r_[cube[:2] + offset, rng.uniform(0.022, 0.035)]
        pose = lie.SE3.from_rotation_and_translation(s._effector_down_rotation, tip) @ s._T_pa
        s.data.qpos[s._arm_joint_ids] = s._ik.solve(pose.translation(), pose.rotation().wxyz, s._home_qpos)
        s.data.joint("object_joint_0").qpos[:] = np.r_[cube, 1.0, 0.0, 0.0, 0.0]
        self.mj.mj_forward(s.model, s.data)
        self._state = self._read()
        return self._state.copy()

    def get_snapshot(self):
        s = self.sim
        buf = np.empty(self.mj.mj_stateSize(s.model, self.spec))
        self.mj.mj_getState(s.model, s.data, buf, self.spec)
        return StateSnapshot(self._state.copy(), {"integration": buf})

    def restore_snapshot(self, snapshot):
        s = self.sim
        self.mj.mj_setState(s.model, s.data, snapshot.meta["integration"], self.spec)
        self.mj.mj_forward(s.model, s.data)
        self._state = self._read()

    def step_with_disturbance(self, action, disturbance, render_rng=None):
        s = self.sim
        a = np.clip(action, -1, 1)
        cmd = (
            0.54 * a + 0.30 * disturbance
            if self.regime == "cube_contact"
            else a * (0.54 + 0.48 * disturbance)
        )
        hit = False
        prev = self._state
        # Five OGBench relative XYZ controls, zero yaw, close command.
        for _ in range(self.macro_steps):
            s.set_control(np.r_[np.clip(cmd, -1, 1), 0.0, 1.0])
            # Detect transient impacts even if gripper and cube separate before
            # the end of a control interval. Exclude contacts with the world.
            for _ in range(s._n_steps):
                self.mj.mj_step(s.model, s.data)
                if not hit:
                    bodies = s.model.geom_bodyid[s.data.contact.geom]
                    hit = bool(((bodies == self.cube_body).any(1) & (bodies != 0).all(1)).any())
        self.mj.mj_forward(s.model, s.data)
        self._state = self._read()
        delta = self._state - prev
        return StepResult(
            self._state.copy(),
            self.render(rng=render_rng),
            self.extract_readout(self._state),
            disturbance.copy(),
            dict(
                contact=hit,
                backend=self.backend,
                ee_disp=delta[:3],
                cube_disp=delta[3:],
                ee_disp_mm=1000 * np.linalg.norm(delta[:3]),
                cube_disp_mm=1000 * np.linalg.norm(delta[3:]),
            ),
        )

    def render(self, state=None, size=None, rng=None, goal_state=None):
        if state is not None and not np.array_equal(state, self._state):
            raise ValueError("Restore the full MuJoCo snapshot before rendering a historical pose.")
        s = self.sim
        size = size or self.image_size
        if size not in self.renderers:
            self.renderers[size] = self.mj.Renderer(s.model, size, size)
        renderer = self.renderers[size]
        renderer.update_scene(s.data, camera="front_pixels")
        if size == 64:
            renderer.scene.flags[self.mj.mjtRndFlag.mjRND_SHADOW] = 0
        if goal_state is not None:
            # A marker in the presentation scene only. Never fed to the policy.
            scene = renderer.scene
            for theta in np.linspace(0, 2 * np.pi, 32, endpoint=False):
                p = goal_state[3:] + [0.034 * np.cos(theta), 0.034 * np.sin(theta), -0.017]
                self.mj.mjv_initGeom(
                    scene.geoms[scene.ngeom],
                    self.mj.mjtGeom.mjGEOM_SPHERE,
                    np.full(3, 0.004),
                    p,
                    np.eye(3).ravel(),
                    np.array([1, 0.76, 0.04, 1], np.float32),
                )
                scene.ngeom += 1
        img = renderer.render().astype(np.float32) / 255.0
        return apply_dynamic_distractor(img, rng) if self.distractor else img
