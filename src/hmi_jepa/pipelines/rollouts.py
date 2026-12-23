"""Closed-loop, paired image-goal evaluation under persistent hidden disturbances."""

import numpy as np
import torch

from ..envs import StateSnapshot
from .benchmark_data import frames


def plan_indices(test, spec, n):
    """Do not count goals already within tolerance at the initial state."""
    region = slice(*spec["target"])
    distance = np.linalg.norm((test.target - test.states)[:, region], axis=1)
    return np.flatnonzero(distance > spec["tolerance"])[:n]


def plan_data(test, indices):
    return dict(
        snapshots=[test.snapshots[i] for i in indices],
        eps=np.stack([test.disturbances[i] for i in indices]),
        goal=test.goal[indices],
        target=test.target[indices],
        parent=test.parent[indices],
        action=test.a[indices],
        observed=test.observed[indices],
    )


def save_demo(path, test, indices, policies, cfg, backend):
    # Save only tensors and plain metadata so torch.load(weights_only=True) works.
    data = plan_data(test, indices)
    snapshots = data.pop("snapshots")
    data = {k: torch.as_tensor(v).cpu() for k, v in data.items()}
    data["states"] = torch.tensor(np.stack([s.state for s in snapshots]))
    if backend == "mujoco":
        data["integration"] = torch.tensor(np.stack([s.meta["integration"] for s in snapshots]))
    torch.save(
        dict(
            inputs=data,
            indices=indices.tolist(),
            cfg=cfg,
            backend=backend,
            weights={k: v.state_dict() for k, v in policies.items()},
        ),
        path,
    )


def load_demo_inputs(saved, i, device):
    data = saved["inputs"]
    meta = {"integration": data["integration"][i].numpy()} if "integration" in data else {}
    result = {"snapshots": [StateSnapshot(data["states"][i].numpy(), meta)]}
    for key in ("parent", "goal", "action", "observed"):
        result[key] = data[key][i : i + 1].to(device)
    for key in ("eps", "target"):
        result[key] = data[key][i : i + 1].numpy()
    return result


@torch.inference_mode()
def rollout(env, policy, plan, spec, horizon, render=False, *, state_trace=None, simulator_pool=None):
    """First command retries the logged event. Later actions continue without rolling back."""
    snapshots = list(plan["snapshots"])
    parent, act, observed = plan["parent"], plan["action"], plan["observed"]
    belief = None
    errors, film = [], []
    region = slice(*spec["target"])
    if render:
        if len(snapshots) != 1:
            raise ValueError("Render one episode at a time")
        env.restore_snapshot(snapshots[0])
        # The renderer takes the marker center from the cube coordinates.
        # A gripper-target replay can supply its own display-only marker.
        marker = plan.get("display_goal", plan["target"][0])
        film.append(env.render(size=256, goal_state=marker))
    for t in range(horizon):
        result = policy(parent, act, observed, plan["goal"], belief, replan=t > 0)
        if isinstance(result, tuple):
            act, belief = result
        else:
            act = result
        if simulator_pool is not None:
            if render:
                raise ValueError("Presentation rendering requires a serial environment")
            snapshots, outputs = simulator_pool.advance(snapshots, act.cpu().numpy(), plan["eps"])
        else:
            outputs = []
            for i, command in enumerate(act.cpu().numpy()):
                env.restore_snapshot(snapshots[i])
                out = env.step_with_disturbance(command, plan["eps"][i])
                snapshots[i] = env.get_snapshot()
                outputs.append(out)
        if render:
            film.append(env.render(size=256, goal_state=marker))
        states = np.stack([o.next_state for o in outputs])
        if state_trace is not None:
            state_trace.append(states)
        errors.append(np.linalg.norm((states - plan["target"])[:, region], axis=1))
        # The predictor needs the PRE-action frame. At t=0 we retry the
        # original parent. Later commands start from the last observation.
        parent = parent if t == 0 else observed
        observed = frames([o.obs for o in outputs], parent.device)
    return np.stack(errors), film
