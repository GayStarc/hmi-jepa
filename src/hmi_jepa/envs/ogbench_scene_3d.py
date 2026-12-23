"""Native OGBench Scene tasks. Select MUJOCO_GL before importing MuJoCo."""

import os

import numpy as np

from ..registry import ENV_REGISTRY
from .base import CounterfactualEnv, StateSnapshot, StepResult
from .renderer import apply_dynamic_distractor


@ENV_REGISTRY.register("ogbench_scene_3d")
class OGBenchScene3DEnv(CounterfactualEnv):
    name = "ogbench_scene_3d"
    backend = "mujoco"
    action_dim = 3
    state_dim = readout_dim = 4
    params = {"scene_drawer": (0.54, 0.30), "scene_button": (0.42, 0.19)}

    def __init__(self, regime, image_size=64, require_mujoco=True, distractor=False):
        super().__init__(image_size, distractor)
        if regime not in self.params or not require_mujoco:
            raise ValueError("Scene requires a valid regime and native MuJoCo")
        if not os.environ.get("DISPLAY"):
            os.environ.setdefault("MUJOCO_GL", "osmesa")
        import mujoco as mj
        from ogbench.manipspace.envs.scene_env import SceneEnv

        self.mj = mj
        self.spec = mj.mjtState.mjSTATE_INTEGRATION
        self.regime = regime
        self.drawer = regime == "scene_drawer"
        e = self.env = SceneEnv("scene", mode="data_collection", visualize_info=False)
        e.reset(seed=0)
        m, d = self.model, self.data = e.model, e.data
        self.renderers = {}
        self.gripper = np.array(
            [m.body(i).name.startswith("ur5e/robotiq") for i in m.geom_bodyid]
        )
        self.handle = (m.geom_bodyid == m.body("drawer_link").id) & (
            m.geom_type == mj.mjtGeom.mjGEOM_CAPSULE
        )
        for ids in e._cube_target_geom_ids_list:
            m.geom_rgba[ids, 3] = 0
        for i in range(m.nsite):
            if "target" in m.site(i).name:
                m.site_rgba[i, 3] = 0
        e._cube_colors[0] = m.geom("object_0").rgba[:] = (0.64, 0.16, 0.94, 1)
        m.geom("floor").matid[0] = -1
        m.geom("floor").rgba[:] = (0.11, 0.38, 0.67, 1)
        m.vis.global_.offwidth = m.vis.global_.offheight = 256
        m.vis.quality.shadowsize = 512
        mj.mj_resetData(m, d)
        e._cur_button_states[:] = [int(self.drawer), 0]
        e._apply_button_states()
        d.qpos[e._arm_joint_ids] = d.ctrl[e._arm_actuator_ids] = e._home_qpos
        d.ctrl[e._gripper_actuator_ids] = 255.0
        d.joint("object_joint_0").qpos[:] = (0.395, 0.115, 0.02, 1, 0, 0, 0)
        mj.mj_step(m, d, nstep=250)
        self.home = self.get_snapshot()

    def get_snapshot(self):
        # Include the discrete locks in the same array used by the V5 cache.
        state = np.empty(self.mj.mj_stateSize(self.model, self.spec) + 2)
        self.mj.mj_getState(self.model, self.data, state[:-2], self.spec)
        state[-2:] = self.env._cur_button_states
        return StateSnapshot(self.pose(), {"integration": state})

    def restore_snapshot(self, snapshot):
        state = snapshot.meta["integration"]
        self.env._cur_button_states[:] = state[-2:].astype(int)
        self.env._apply_button_states()
        self.mj.mj_setState(self.model, self.data, state[:-2], self.spec)
        self.mj.mj_forward(self.model, self.data)
        self._state = self.pose()

    snapshot = get_snapshot
    restore = restore_snapshot

    def sample_action(self, rng, state=None):
        return rng.uniform(-1, 1, 3)

    def sample_disturbance(self, rng, state=None):
        return rng.normal(size=3)

    def extract_readout(self, state, prev_state=None):
        return state.astype(np.float32, copy=True)

    def render(self, state=None, size=None, rng=None, goal_state=None):
        if state is not None and not np.array_equal(state, self._state):
            raise ValueError("Restore the full scene snapshot first")
        size = size or self.image_size
        if size not in self.renderers:
            self.renderers[size] = self.mj.Renderer(self.model, size, size)
        renderer = self.renderers[size]
        renderer.update_scene(self.data, camera="front_pixels")
        if size == 64:
            renderer.scene.flags[self.mj.mjtRndFlag.mjRND_SHADOW] = 0
        img = renderer.render().astype(np.float32) / 255
        return apply_dynamic_distractor(img, rng) if self.distractor else img

    def close(self):
        for renderer in self.renderers.values():
            renderer.close()
        self.renderers.clear()
        self.env.close()

    def pose(self):
        d = self.data
        return np.r_[
            d.site_xpos[self.env._pinch_site_id],
            d.joint("drawer_slide").qpos[0]
            if self.drawer
            else self.env._cur_button_states[0],
        ]

    def hit(self):
        if not self.drawer:
            return bool(self.env._cur_button_states[0])
        return any(
            (self.gripper[a] and self.handle[b]) or (self.gripper[b] and self.handle[a])
            for a, b in self.data.contact.geom
        )

    def reset(self, rng):
        from ogbench.manipspace import lie

        mj = self.mj
        e, m, d = self.env, self.model, self.data
        for _ in range(60):
            self.restore(self.home)
            if self.drawer:
                q = rng.uniform(-0.16, 0)
                d.joint("drawer_slide").qpos[0] = q
                side = rng.choice([-1, 1])
                xyz = np.array(
                    [
                        0.33 + rng.uniform(-0.018, 0.018),
                        -0.26 - q + side * rng.uniform(0.023, 0.031),
                        rng.uniform(0.098, 0.123),
                    ]
                )
            else:
                xyz = rng.uniform([0.571, -0.059, 0.132], [0.589, -0.041, 0.147])
            target = (
                lie.SE3.from_rotation_and_translation(
                    lie.SO3.from_z_radians(np.pi / 2 if self.drawer else 0.0)
                    @ e._effector_down_rotation,
                    xyz,
                )
                @ e._T_pa
            )
            joints = e._ik.solve(
                target.translation(), target.rotation().wxyz, e._home_qpos
            )
            d.qpos[e._arm_joint_ids] = d.ctrl[e._arm_actuator_ids] = joints
            d.qvel[:] = d.qacc_warmstart[:] = 0
            mj.mj_step(m, d, nstep=60)
            mj.mj_forward(m, d)
            p = self.pose()
            if np.linalg.norm(p[:3] - xyz) > 0.01:
                continue
            if self.drawer and (self.hit() or abs(p[3] - q) > 0.0001):
                continue
            if not self.drawer and d.joint("buttonbox_joint_0").qpos[0] <= -0.019:
                continue
            self._state = p
            return p.copy()
        raise RuntimeError("No valid anchor")

    def step_with_disturbance(self, action, disturbance, render_rng=None):
        e, m, d = self.env, self.model, self.data
        gain, sigma = self.params[self.regime]
        xyz = gain * np.clip(action, -1, 1) + sigma * disturbance
        cmd = np.r_[np.clip(xyz, -1, 1), 0.0, 1.0]
        hit = False
        before = int(e._cur_button_states[0])
        for _ in range(5):
            e.pre_step()
            e.set_control(cmd)
            if self.drawer and not hit:
                for _ in range(e._n_steps):
                    self.mj.mj_step(m, d)
                    hit = hit or self.hit()
            else:
                self.mj.mj_step(m, d, nstep=e._n_steps)
            e.post_step()
        self.mj.mj_forward(m, d)
        self._state = self.pose()
        if not np.isfinite(self._state).all() or not np.isfinite(d.qvel).all():
            raise FloatingPointError("Non-finite scene transition")
        toggle = before != int(e._cur_button_states[0])
        return StepResult(
            self._state.copy(), self.render(rng=render_rng), self.extract_readout(self._state),
            disturbance.copy(), dict(contact=hit if self.drawer else toggle, toggle=toggle, backend=self.backend),
        )
