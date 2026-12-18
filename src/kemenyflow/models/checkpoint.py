"""Versioned learned-escape checkpoint IO."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from ..network import KineticNetwork
from .flow import BasinFlowModel


def save_basin_flow_checkpoint(
    path: str | Path,
    model: BasinFlowModel,
    *,
    metadata: dict[str, Any] | None = None,
) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "format": model.checkpoint_format,
            "state_dict": model.state_dict(),
            "architecture": model.architecture,
            "n_clusters": model.n_clusters,
            "network_name": model.network_name,
            "metadata": dict(metadata or {}),
        },
        destination,
    )


def load_basin_flow_checkpoint(
    path: str | Path,
    network: KineticNetwork,
    *,
    device: str | torch.device = "cpu",
) -> tuple[BasinFlowModel, dict[str, Any]]:
    payload = torch.load(Path(path), map_location=device, weights_only=False)
    if payload.get("format") != BasinFlowModel.checkpoint_format:
        raise ValueError(
            "unsupported checkpoint format. Historical GraphSAGE checkpoints must be "
            "loaded through kemenyflow.models.historical; they are not silently "
            "loaded into the new sparse architecture."
        )
    architecture = payload["architecture"]
    model = BasinFlowModel(
        network,
        int(payload["n_clusters"]),
        embedding_dim=int(architecture["embedding_dim"]),
        hidden_dim=int(architecture["hidden_dim"]),
        graph_layers=int(architecture["graph_layers"]),
        flow_depth=int(architecture["flow_depth"]),
        dropout=float(architecture["dropout"]),
        device=device,
    )
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return model, dict(payload.get("metadata", {}))
