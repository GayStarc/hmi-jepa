"""V7 protocol tests with native OGBench and a small, real training pass."""

from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from hmi_jepa import ENV_REGISTRY
from hmi_jepa.envs import StateSnapshot
from hmi_jepa.eval import ResultStore
from hmi_jepa.pipelines.benchmark_data import collect_splits
from hmi_jepa.pipelines.benchmark_v7 import control_metrics, evaluate
from hmi_jepa.pipelines.rollouts import plan_data, rollout
from hmi_jepa.samplers import assert_disjoint_parents


def config():
    cfg = yaml.safe_load(Path("configs/benchmark_v7.yaml").read_text())
    cfg.update(seed=1, device="cpu")
    cfg["data"].update(factual=24, forks=16, episodes=4, test=20)
    cfg["train"].update(wm_epochs=1, batch=12, calibration_steps=3, head_steps=2,
                        refine_steps=2, actor_steps=2)
    cfg["eval"].update(plans=3, latency_iters=1, cuda_graph=False)
    return cfg


@pytest.fixture(params=["wall_bounce", "scene_drawer", "scene_button"])
def task(request):
    spec = config()["regimes"][request.param]
    if request.param.startswith("scene"):
        pytest.importorskip("mujoco")
        pytest.importorskip("ogbench")
    env = ENV_REGISTRY.build(spec["env"], **spec["kwargs"])
    try:
        yield request.param, env, spec
    finally:
        if hasattr(env, "close"):
            env.close()


@pytest.mark.parametrize("regime", ["scene_drawer", "scene_button"])
def test_exact_scene_restore_and_render(regime):
    pytest.importorskip("mujoco")
    pytest.importorskip("ogbench")
    env = ENV_REGISTRY.build("ogbench_scene_3d", regime=regime, require_mujoco=True)
    try:
        rng = np.random.default_rng(0)
        env.reset(rng)
        eps = env.sample_disturbance(rng)
        names = ("qpos", "qvel", "ctrl", "act", "qacc_warmstart")
        for _ in range(5):
            snapshot = env.snapshot()
            saved = [getattr(env.data, k).copy() for k in names]
            locks = env.env._cur_button_states.copy()
            action = env.sample_action(rng)
            expected = env.step_with_disturbance(action, eps)
            env.env._cur_button_states[:] = 1 - locks
            env.env._apply_button_states()
            env.restore(snapshot)
            np.testing.assert_array_equal(env.env._cur_button_states, locks)
            for k, array in zip(names, saved):
                np.testing.assert_array_equal(getattr(env.data, k), array)
            np.testing.assert_array_equal(env.snapshot().meta["integration"], snapshot.meta["integration"])
            actual = env.step_with_disturbance(action, eps)
            np.testing.assert_array_equal(actual.next_state, expected.next_state)
            np.testing.assert_array_equal(actual.obs, expected.obs)
            assert actual.info == expected.info and np.isfinite(actual.next_state).all()
        for size in (64, 256):
            image = env.render(size=size)
            assert image.shape == (size, size, 3) and image.dtype == np.float32
            assert 0 <= image.min() < image.max() <= 1
            np.testing.assert_array_equal(image, env.render(size=size, goal_state=env.pose()))
        assert env.backend == "mujoco"
    finally:
        env.close()


def test_no_scene_fallback():
    with pytest.raises(ValueError):
        ENV_REGISTRY.build("ogbench_scene_3d", regime="scene_button", require_mujoco=False)


def test_persistent_cohort_and_closed_loop(task):
    _, env, spec = task
    factual, logs, pool, test, split = collect_splits(env, config()["data"], 1, "cpu")
    assert_disjoint_parents(factual=factual.states, logs=logs.states, train=pool.states[:split],
                            val=pool.states[split:], test=test.states)
    with pytest.raises(ValueError):
        assert_disjoint_parents(train=pool.states, test=pool.states[:1])
    assert logs.time.tolist() == list(range(5)) * 4
    assert np.isfinite(logs.following).all()
    plan = plan_data(test, np.arange(3))
    trace = []
    # Replaying the held-out action must reach the exact target on the first try.
    def replay(*args, **kwargs):
        return test.b[:3]

    rollout(env, replay, plan, spec, 4, state_trace=trace)
    assert np.isfinite(trace).all()
    np.testing.assert_allclose(trace[0], plan["target"], rtol=0, atol=2e-5)
    for i in range(3):
        env.restore_snapshot(plan["snapshots"][i])
        for t in range(4):
            step = env.step_with_disturbance(test.b[i].numpy(), plan["eps"][i])
            np.testing.assert_array_equal(step.next_state, trace[t][i])


def test_button_requires_both_coordinates_at_same_step():
    plan = dict(target=np.array([[0., 0., 0., 1.]]), snapshots=[StateSnapshot(np.zeros(4))])
    trace = [np.array([[0., 0., 0., 0.]]), np.array([[0.021, 0., 0., 1.]])]
    spec = config()["regimes"]["scene_button"]
    assert control_metrics(trace, plan, spec)["success_pct"] == 0
    trace.append(np.array([[0.020, 0., 0., 1.]]))
    assert control_metrics(trace, plan, spec)["success_pct"] == 100


def test_all_methods_train_predict_control_and_anchor(tmp_path):
    cfg = config()
    env = ENV_REGISTRY.build("wall_bounce")
    cohorts = collect_splits(env, cfg["data"], cfg["seed"], "cpu")
    store = ResultStore(tmp_path / "smoke.jsonl")
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(2)
        evaluate(cfg, "wall_bounce", env, cohorts, store)
    finally:
        torch.set_num_threads(threads)
    rows = store.load_all()
    pred = {r.meta["label"]: r for r in rows if r.meta["group"] == "prediction"}
    ctrl = {r.meta["label"]: r for r in rows if r.meta["group"] == "control"}
    shared = {"LeWM", "CWM", "Fork-JEPA", "A2-JEPA", "HMI-JEPA"}
    assert set(pred) == shared | {"A-JEPA", "A-JEPA+Unwarp", "HMI-0 (Denoised Spatial)"}
    assert set(ctrl) == shared | {"INTACT", "cwm_intact_direct", "hmi_intact_subspace"}
    assert len({tuple(r.meta["plans"]) for r in rows}) == 1
    assert all(np.isfinite(list(r.metrics.values())).all() for r in rows)
    assert pred["HMI-JEPA"].transport == "hmi_moe_v5"
    assert ctrl["HMI-JEPA"].controller == "unified_hmi_v6"
    assert ctrl["HMI-JEPA"].metrics["first_action_max_abs"] == 0
    assert ctrl["HMI-JEPA"].metrics["first_step_pct"] == ctrl["hmi_intact_subspace"].metrics["first_step_pct"]
    assert all(r.metrics["b64_latency_ms"] > 0 for r in ctrl.values())


@pytest.mark.parametrize("name", ["scene_drawer", "scene_button", "cube_push"])
def test_parallel_rollout_is_bit_exact(name):
    pytest.importorskip("mujoco")
    pytest.importorskip("ogbench")
    from hmi_jepa.pipelines.simulator_pool import SimulatorPool

    spec = config()["regimes"][name]
    env = ENV_REGISTRY.build(spec["env"], **spec["kwargs"])
    rng = np.random.default_rng(8)
    try:
        snapshots = []
        for _ in range(3):
            env.reset(rng)
            snapshots.append(env.get_snapshot())
        eps = rng.normal(size=(3, 3))
        with SimulatorPool(spec, 2) as pool:
            for _ in range(4):
                actions = rng.uniform(-1, 1, (3, 3))
                new, results = pool.advance(snapshots, actions, eps)
                for i in range(3):
                    env.restore_snapshot(snapshots[i])
                    expected = env.step_with_disturbance(actions[i], eps[i])
                    np.testing.assert_array_equal(expected.obs, results[i].obs)
                    np.testing.assert_array_equal(expected.next_state, results[i].next_state)
                    np.testing.assert_array_equal(env.get_snapshot().meta["integration"],
                                                  new[i].meta["integration"])
                snapshots = new
    finally:
        env.close()


def test_toggle_changes_damping_and_is_restorable():
    pytest.importorskip("mujoco")
    pytest.importorskip("ogbench")
    env = ENV_REGISTRY.build("ogbench_scene_3d", regime="scene_button")
    try:
        env.reset(np.random.default_rng(5))
        locked = env.snapshot()
        assert env.model.joint("drawer_slide").damping[0] == 1e6
        outcome = env.step_with_disturbance(np.array([0., 0., -.95]), np.zeros(3))
        assert outcome.info["toggle"] and outcome.info["contact"]
        assert outcome.next_state[3] == 1
        unlocked = env.snapshot()
        env.restore(locked)
        assert env.model.joint("drawer_slide").damping[0] == 1e6
        env.restore(unlocked)
        assert env.model.joint("drawer_slide").damping[0] == 2
        np.testing.assert_array_equal(outcome.obs, env.render())
        for ids in env.env._cube_target_geom_ids_list:
            assert (env.model.geom_rgba[ids, 3] == 0).all()
    finally:
        env.close()


def test_ghost_rmse_excludes_other_contact_strata():
    from types import SimpleNamespace
    from hmi_jepa.pipelines.benchmark_v7 import cf_metrics

    query = SimpleNamespace(states=np.zeros((4, 2)), target=np.eye(4, 2),
                            contacts=np.array([[1, 0], [0, 0], [0, 1], [1, 1]], dtype=bool))
    pred = torch.tensor([[4., 4.], [9., 9.], [9., 9.], [9., 9.]])
    spec = config()["regimes"]["wall_bounce"]
    score = cf_metrics(pred, torch.zeros_like(pred), torch.ones(2), query, spec)
    assert score["hit_to_no_n"] == 1 and score["hit_to_no_rmse"] == 5
    query.contacts[:] = False
    score = cf_metrics(pred, torch.zeros_like(pred), torch.ones(2), query, spec)
    assert score["hit_to_no_n"] == 0 and "hit_to_no_rmse" not in score
