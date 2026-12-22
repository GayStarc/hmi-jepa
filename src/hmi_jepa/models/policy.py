"""RGB-only export boundary for transport, direct control, and recurrent control."""

import torch
from torch import nn

from ..eval.metrics import measure_latency_ms
from .controllers import CWMINTACTDirect, INTACTDirect
from .denoised import token_changes
from .belief_v5 import AmortizedT2ZSubspaceController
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
        if isinstance(controller, AmortizedT2ZSubspaceController) and readout_mode != "feat":
            raise ValueError("Precision belief is feature-only")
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
        else:
            z, tokens = wm.encode(batch), None
        return self.from_features(z, tokens, action, query, belief, reset, replan)

    def from_features(self, z, tokens, action, query, belief=None, reset=None, replan=False):
        wm = self.world
        if self.spatial:
            changes = token_changes(*tokens.chunk(2))
        y = wm.probe_readout(z) if self.readout else z
        values = y.chunk(2 if self.transport is not None else 3)
        start, obs = values[:2]
        if replan:
            start = obs  # previous transition informs the residual, act from the current frame
        if isinstance(self.controller, INTACTDirect):
            return self.controller(start, values[2])
        predictor = wm.predict_readout_from_latent if self.readout else wm.predict_latent
        z0 = z[: len(action)]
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
        if isinstance(self.controller, AmortizedT2ZSubspaceController):
            return self.controller.step(*args, belief, reset, parent=z0)
        if isinstance(self.controller, BeliefHMIINTACTDirect):
            return self.controller.step(*args, belief, reset)
        return self.controller(*args)

    @torch.inference_mode()
    def benchmark(
        self,
        inputs,
        *,
        compile_model=False,
        n_iters=40,
        n_warmup=24,
        cuda_graph=False,
        batches=(1, 64),
        head_only=False,
        replan=False,
    ):
        module = self.eval()
        if compile_model:
            module = torch.compile(module, mode="reduce-overhead")
        metrics = {}
        for batch in batches:
            device = inputs[0].device
            index = torch.arange(batch, device=device) % len(inputs[0])
            args = torch.utils._pytree.tree_map(lambda x: x[index], inputs)

            if head_only:
                # Time the entire plug-in starting at CLS + patches, including
                # PCA, token differencing, dynamics, gating and belief fusion.
                parent, action, observed, query, *state = args
                frames = (parent, observed) if self.transport is not None else (parent, observed, query)
                encoder = self.world.encoder
                cls, patches = encoder.extract(torch.cat(frames))

                def run():
                    return self.from_features(
                        encoder.project(cls, patches), patches, action, query, *state, replan=replan
                    )

                torch.testing.assert_close(run(), self(*args, replan=replan), atol=2e-4, rtol=2e-4)
            else:

                def run(args=args):
                    return module(*args, replan=replan)

            if cuda_graph and device.type == "cuda" and not compile_model:
                # Capture the entire RGB-to-output path with resident inputs.
                # Keep graph outputs live and verify replay against eager execution.
                stream = torch.cuda.Stream(device=device)
                stream.wait_stream(torch.cuda.current_stream(device))
                with torch.cuda.stream(stream):
                    for _ in range(4):
                        expected = run()
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph, stream=stream):
                        actual = run()
                    graph.replay()
                torch.cuda.current_stream(device).wait_stream(stream)
                torch.testing.assert_close(actual, expected, rtol=2e-4, atol=2e-4)
                run = graph.replay
            mean, p95 = measure_latency_ms(run, device, n_warmup, n_iters)
            metrics.update({f"b{batch}_latency_ms": mean, f"b{batch}_p95_ms": p95})
        return metrics
