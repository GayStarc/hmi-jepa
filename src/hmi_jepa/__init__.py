"""HMI-JEPA: Hindsight Mental-Model Imagination JEPA & CF-LeapBench."""

from .registry import (
    CONTROLLER_REGISTRY,
    ENCODER_REGISTRY,
    ENV_REGISTRY,
    REGULARIZER_REGISTRY,
    TRANSPORT_REGISTRY,
)

__all__ = [
    "ENV_REGISTRY",
    "ENCODER_REGISTRY",
    "REGULARIZER_REGISTRY",
    "TRANSPORT_REGISTRY",
    "CONTROLLER_REGISTRY",
]
__version__ = "3.0.0"
