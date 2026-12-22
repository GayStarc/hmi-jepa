"""HMI-JEPA visual encoders, regularizers, world model, transport heads, and controllers."""

from .controllers import (
    CEMPlanner,
    CWMINTACTDirect,
    HMIGuardedA,
    HMIINTACTDirect,
    INTACTDirect,
)
from .encoders import CoordConvCNN, PatchViTTiny, PixelAE, VanillaCNN
from .regularizers import (
    AJEPABundle,
    ForkLookbackBundle,
    InverseDynamicsHead,
    LookbackHead,
    SADLBundle,
    SIGRegBundle,
    SIGRegIDMBundle,
    sigreg_loss,
)
from .transport import (
    HMI0VarianceGate,
    HMISparseTransport,
    RigidCWM,
    exact_linear_bayes_transport,
)
from .world_model import VisualJEPAWorldModel

__all__ = [
    "VanillaCNN",
    "CoordConvCNN",
    "PatchViTTiny",
    "PixelAE",
    "SIGRegBundle",
    "SIGRegIDMBundle",
    "SADLBundle",
    "AJEPABundle",
    "ForkLookbackBundle",
    "InverseDynamicsHead",
    "LookbackHead",
    "sigreg_loss",
    "VisualJEPAWorldModel",
    "RigidCWM",
    "HMI0VarianceGate",
    "HMISparseTransport",
    "exact_linear_bayes_transport",
    "CEMPlanner",
    "INTACTDirect",
    "CWMINTACTDirect",
    "HMIINTACTDirect",
    "HMIGuardedA",
]
