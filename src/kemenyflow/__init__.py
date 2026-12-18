"""KemenyFlow: coarse-graining kinetic networks by minimizing the Kemeny score."""

from .api import KemenyFlow
from .config import EscapeConfig, KemenyFlowConfig, SparseConfig
from .network import KineticNetwork
from .result import ClusteringResult, StageRecord
from .synthetic import koskin_chain
from .visualization import plot_assignment_comparison, plot_optimization_history

__all__ = [
    "ClusteringResult",
    "EscapeConfig",
    "KemenyFlow",
    "KemenyFlowConfig",
    "KineticNetwork",
    "StageRecord",
    "SparseConfig",
    "koskin_chain",
    "plot_assignment_comparison",
    "plot_optimization_history",
]

__version__ = "0.1.0"
