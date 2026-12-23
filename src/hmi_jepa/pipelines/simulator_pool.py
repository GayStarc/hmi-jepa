"""Process-local MuJoCo contexts for independent rows of a closed-loop rollout."""

import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from multiprocessing.util import Finalize

from .. import ENV_REGISTRY


def _init(spec):
    global _env
    _env = ENV_REGISTRY.build(spec["env"], **spec["kwargs"])
    if _env.backend != "mujoco":
        raise RuntimeError("Native physics required")
    Finalize(_env, _env.close, exitpriority=1)


def _step(snapshot, action, eps):
    _env.restore_snapshot(snapshot)
    result = _env.step_with_disturbance(action, eps)
    return _env.get_snapshot(), result


class SimulatorPool(ProcessPoolExecutor):
    def __init__(self, spec, workers):
        super().__init__(workers, mp_context=multiprocessing.get_context("spawn"),
                         initializer=_init, initargs=(spec,))

    def advance(self, snapshots, commands, disturbances):
        rows = self.map(_step, snapshots, commands, disturbances)
        states, outputs = zip(*rows)
        return list(states), list(outputs)
