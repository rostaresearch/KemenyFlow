"""Optional PyTorch models for learned basin escape."""

from .checkpoint import load_basin_flow_checkpoint, save_basin_flow_checkpoint
from .encoder import SparseGraphEncoder
from .flow import BasinFlowModel, FlowHead
from .historical import (
    HistoricalGraphSAGEEscapeModel,
    load_historical_graphsage_checkpoint,
)

__all__ = [
    "BasinFlowModel",
    "FlowHead",
    "HistoricalGraphSAGEEscapeModel",
    "SparseGraphEncoder",
    "load_basin_flow_checkpoint",
    "load_historical_graphsage_checkpoint",
    "save_basin_flow_checkpoint",
]
