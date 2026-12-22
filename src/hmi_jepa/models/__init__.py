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
    AJEPAIDMBundle,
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
from .denoised import DenoisedHMI0, MixtureTransport, SpatialResidualGate
from .geometry import MonotoneUnwarp, SmoothMonotoneUnwarp
from .mixture_v5 import CrossChannelMixture
from .belief_v5 import AmortizedT2ZSubspaceController
from .intent import BeliefHMIINTACTDirect, SubspaceHMIINTACTDirect
from .dinov3_adapter import FrozenDINOv3
from .unified_v6 import UnifiedHMI
from .policy import CounterfactualPolicy
from .world_model import VisualJEPAWorldModel

__all__ = [
    "UnifiedHMI",
    "FrozenDINOv3",
    "CrossChannelMixture",
    "SmoothMonotoneUnwarp",
    "AmortizedT2ZSubspaceController",
    "CounterfactualPolicy",
    "AJEPAIDMBundle",
    "DenoisedHMI0",
    "MixtureTransport",
    "SpatialResidualGate",
    "MonotoneUnwarp",
    "BeliefHMIINTACTDirect",
    "SubspaceHMIINTACTDirect",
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
