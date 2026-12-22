"""HMI-JEPA: Hindsight Mental-Model Imagination JEPA & CF-LeapBench."""

from .registry import (
    CONTROLLER_REGISTRY,
    ENCODER_REGISTRY,
    ENV_REGISTRY,
    REGULARIZER_REGISTRY,
    SAMPLER_REGISTRY,
    GEOMETRY_REGISTRY,
    TRANSPORT_REGISTRY,
)

__all__ = [
    "ENV_REGISTRY",
    "ENCODER_REGISTRY",
    "REGULARIZER_REGISTRY",
    "SAMPLER_REGISTRY",
    "GEOMETRY_REGISTRY",
    "TRANSPORT_REGISTRY",
    "CONTROLLER_REGISTRY",
]
__version__ = "6.0.0"

# Load registration decorators consistently, including for library-only callers.
from . import envs, models, samplers  # noqa: E402,F401
