"""Explicit compatibility for the published historical GraphSAGE checkpoints.

The research checkpoints predate ``kemenyflow-basin-flow-v1`` and store only
GraphSAGE and flow-head weights.  This module reproduces their inference graph
without pretending they use the newer sparse encoder architecture.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as functional
from numpy.typing import ArrayLike, NDArray
from scipy import sparse
from torch import nn

from .encoder import scipy_to_torch_sparse
from .flow import FlowHead


def _binary_mean_operator(
    adjacency: ArrayLike | sparse.spmatrix,
    *,
    device: torch.device,
) -> torch.Tensor:
    graph = sparse.csr_matrix(adjacency, dtype=np.float32)
    graph.data[:] = 1.0
    graph.eliminate_zeros()
    degree = np.asarray(graph.sum(axis=1)).reshape(-1)
    if np.any(degree == 0.0):
        isolated = np.flatnonzero(degree == 0.0)
        raise ValueError(
            f"historical GraphSAGE adjacency contains isolated states: {isolated[:10].tolist()}"
        )
    operator = sparse.diags(1.0 / degree) @ graph
    return scipy_to_torch_sparse(operator, device=device)


class _HistoricalGraphSAGEEncoder(nn.Module):
    """Vectorized equivalent of the original recursive mean GraphSAGE code."""

    def __init__(
        self,
        features: NDArray[np.float32],
        adjacency: ArrayLike | sparse.spmatrix,
        weights: list[torch.Tensor],
        *,
        device: torch.device,
    ) -> None:
        super().__init__()
        self.register_buffer(
            "features",
            torch.as_tensor(features, dtype=torch.float32, device=device),
        )
        self.register_buffer(
            "graph_operator",
            _binary_mean_operator(adjacency, device=device),
        )
        self.weights = nn.ParameterList(
            nn.Parameter(weight.to(device=device, dtype=torch.float32), requires_grad=False)
            for weight in weights
        )

    def forward(self) -> torch.Tensor:
        values = self.features
        for weight in self.weights:
            neighbor_mean = torch.sparse.mm(self.graph_operator, values)
            values = functional.relu(
                functional.linear(torch.cat((values, neighbor_mean), dim=1), weight)
            )
            norms = torch.linalg.vector_norm(values, dim=1, keepdim=True)
            if torch.any(norms == 0.0):
                raise ValueError("historical GraphSAGE produced a zero-norm node embedding")
            values = values / norms
        return values


class HistoricalGraphSAGEEscapeModel(nn.Module):
    """Inference-only proposal model for a trusted historical checkpoint."""

    checkpoint_format = "historical-graphsage-basin-flow"

    def __init__(
        self,
        embedding: torch.Tensor,
        head: FlowHead,
        *,
        n_clusters: int,
        metadata: dict[str, Any],
    ) -> None:
        super().__init__()
        self.n_clusters = int(n_clusters)
        self.head = head
        self.register_buffer("embedding", embedding)
        self.metadata = metadata
        self.eval()

    @property
    def device(self) -> torch.device:
        return self.embedding.device

    def propose(
        self,
        labels: NDArray[np.int64],
        *,
        noise_scale: float,
        n_steps: int,
        rng: np.random.Generator,
    ) -> NDArray[np.int64]:
        values = torch.as_tensor(labels, dtype=torch.long, device=self.device)
        soft = functional.one_hot(values, num_classes=self.n_clusters).float()
        generator = torch.Generator(device=self.device)
        generator.manual_seed(int(rng.integers(0, np.iinfo(np.int32).max)))
        if noise_scale > 0.0:
            soft = soft + noise_scale * torch.randn(
                soft.shape,
                dtype=soft.dtype,
                device=soft.device,
                generator=generator,
            )
        step_size = 1.0 / n_steps
        with torch.no_grad():
            for step in range(n_steps):
                soft = soft + step_size * self.head(
                    self.embedding,
                    soft,
                    step * step_size,
                )
        return soft.argmax(dim=1).cpu().numpy().astype(np.int64)


def load_historical_graphsage_checkpoint(
    path: str | Path,
    adjacency: ArrayLike | sparse.spmatrix,
    *,
    node_features: ArrayLike | None = None,
    feature_random_state: int = 0,
    device: str | torch.device = "cpu",
) -> tuple[HistoricalGraphSAGEEscapeModel, dict[str, Any]]:
    """Load a trusted legacy checkpoint with its original feature protocol."""

    checkpoint_path = Path(path)
    try:
        payload = torch.load(
            checkpoint_path,
            map_location=device,
            weights_only=False,
        )
    except TypeError:  # pragma: no cover - compatibility with old PyTorch
        payload = torch.load(checkpoint_path, map_location=device)
    if not {"embed", "head", "args"}.issubset(payload):
        raise ValueError("not a historical GraphSAGE basin-flow checkpoint")

    arguments = dict(payload["args"])
    graph = sparse.csr_matrix(adjacency, dtype=np.float32)
    if graph.shape[0] != graph.shape[1]:
        raise ValueError("historical checkpoint adjacency must be square")
    n_clusters = int(arguments["n_partitions"])
    if graph.shape[0] <= n_clusters:
        raise ValueError("historical checkpoint has too many clusters for this graph")
    if node_features is None:
        from sklearn.decomposition import PCA

        n_components = min(graph.shape[0], int(arguments.get("feature_dim", 250)))
        features = PCA(
            n_components=n_components,
            random_state=feature_random_state,
        ).fit_transform(graph.toarray())
        feature_source = "PCA of the historical binary adjacency"
    else:
        features = np.asarray(node_features, dtype=np.float32)
        feature_source = "provided historical node features"
    features = np.asarray(features, dtype=np.float32)

    embed_state = payload["embed"]
    weight_keys = sorted(
        (key for key in embed_state if key.endswith(".weight")),
        key=lambda key: int(key.split(".")[1]),
    )
    weights = [embed_state[key] for key in weight_keys]
    if not weights or weights[0].shape[1] != 2 * features.shape[1]:
        raise ValueError("checkpoint GraphSAGE input dimension does not match features")

    torch_device = torch.device(device)
    encoder = _HistoricalGraphSAGEEncoder(
        features,
        graph,
        weights,
        device=torch_device,
    )
    head = FlowHead(
        int(arguments["embed_dim"]),
        n_clusters,
        hidden_dim=int(arguments["hidden_dim"]),
        depth=int(arguments["depth"]),
    ).to(torch_device)
    translated_head = {
        key.replace("time_embed.", "time_embedding."): value
        for key, value in payload["head"].items()
    }
    head.load_state_dict(translated_head)
    head.eval()
    with torch.no_grad():
        embedding = encoder()

    metadata = {
        "checkpoint_format": HistoricalGraphSAGEEscapeModel.checkpoint_format,
        "checkpoint_path": str(checkpoint_path),
        "checkpoint_sha256": hashlib.sha256(checkpoint_path.read_bytes()).hexdigest(),
        "feature_source": feature_source,
        "feature_dimension": int(features.shape[1]),
        "feature_random_state": int(feature_random_state),
        "training_arguments": arguments,
    }
    return (
        HistoricalGraphSAGEEscapeModel(
            embedding,
            head,
            n_clusters=n_clusters,
            metadata=metadata,
        ),
        metadata,
    )
