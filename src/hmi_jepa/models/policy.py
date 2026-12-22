"""RGB-only export boundary for transport, direct control, and recurrent control."""

import torch
from torch import nn

from ..eval.metrics import measure_latency_ms
from .controllers import CWMINTACTDirect, INTACTDirect
from .denoised import token_changes
from .intent import BeliefHMIINTACTDirect


class CounterfactualPolicy(nn.Module):
    """Forward inputs are parent RGB, logged action, observed RGB and query.

    For transport the query is an alternative action. For control it is a goal
    image. Belief policies additionally accept a previous belief and reset mask,
    and return (action, updated belief). No mutable episode state is retained.
    """

    def __init__(self, world_model, *, transport=None, controller=None, readout_mode="feat"):
        super().__init__()
        if (transport is None) == (controller is None):
            raise ValueError("Specify one transport or one controller")
        if readout_mode not in ("feat", "readout"):
            raise ValueError("Unknown coordinate mode")
        self.world = world_model
        self.transport = transport
        self.controller = controller
        self.readout = readout_mode == "readout"
        self.spatial = getattr(transport, "spatial", None) is not None

    def forward(self, parent, action, observed, query, belief=None, reset=None, replan=False):
        wm = self.world
        frames = (parent, observed) if self.transport is not None else (parent, observed, query)
        batch = torch.cat(frames)
        if self.spatial:
            z, tokens = wm.encode_with_spatial(batch)
            changes = token_changes(*tokens.chunk(2))
        else:
            z = wm.encode(batch)
        y = wm.probe_readout(z) if self.readout else z
        values = y.chunk(len(frames))
        start, obs = values[:2]
        if replan:
            start = obs  # previous transition informs the residual, act from the current frame
        if isinstance(self.controller, INTACTDirect):
            return self.controller(start, values[2])
        predictor = wm.predict_readout_from_latent if self.readout else wm.predict_latent
        z0 = z[: len(parent)]
        if self.transport is not None:
            mu, sigma = predictor(torch.cat((z0, z0)), torch.cat((action, query)))
            ma, mb = mu.chunk(2)
            sa, sb = sigma.chunk(2)
            args = (mb, z0, action, query, obs - ma, sa, sb)
            if self.spatial:
                return self.transport(*args, changes)[0]
            return self.transport(*args)[0]
        ma, sa = predictor(z0, action)
        if isinstance(self.controller, CWMINTACTDirect):
            return self.controller(start, values[2], obs - ma)
        args = (start, values[2], action, obs, obs - ma, sa)
        if isinstance(self.controller, BeliefHMIINTACTDirect):
            return self.controller.step(*args, belief, reset)
        return self.controller(*args)

    @torch.inference_mode()
    def benchmark(self, inputs, *, compile_model=False, n_iters=40, n_warmup=8):
        module = self.eval()
        if compile_model:
            module = torch.compile(module, mode="reduce-overhead")
        metrics = {}
        for batch in (1, 64):
            args = tuple(x[torch.arange(batch, device=x.device) % len(x)] for x in inputs)
            mean, p95 = measure_latency_ms(
                lambda args=args: module(*args), inputs[0].device, n_warmup, n_iters
            )
            metrics.update({f"b{batch}_latency_ms": mean, f"b{batch}_p95_ms": p95})
        return metrics
