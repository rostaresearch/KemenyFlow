"""Neural flow field and inference wrapper for basin-level proposals."""

from __future__ import annotations

import numpy as np
import torch
from numpy.typing import NDArray
from torch import nn

from ..network import KineticNetwork
from .encoder import SparseGraphEncoder, normalized_graph_operator, scipy_to_torch_sparse
from .features import structural_features


class FlowHead(nn.Module):
    """Map graph embedding, soft labels and time to a per-label velocity."""

    def __init__(
        self,
        embedding_dim: int,
        n_clusters: int,
        *,
        time_dim: int = 16,
        hidden_dim: int = 128,
        depth: int = 3,
    ) -> None:
        super().__init__()
        if depth < 1:
            raise ValueError("depth must be at least 1")
        self.n_clusters = n_clusters
        self.time_embedding = nn.Linear(1, time_dim)
        input_dim = embedding_dim + n_clusters + time_dim
        layers: list[nn.Module] = []
        for _ in range(depth - 1):
            layers.extend((nn.Linear(input_dim, hidden_dim), nn.ReLU()))
            input_dim = hidden_dim
        layers.append(nn.Linear(input_dim, n_clusters))
        self.mlp = nn.Sequential(*layers)

    def forward(
        self,
        embedding: torch.Tensor,
        soft_labels: torch.Tensor,
        time_value: float,
    ) -> torch.Tensor:
        time_column = torch.full(
            (embedding.shape[0], 1),
            float(time_value),
            dtype=embedding.dtype,
            device=embedding.device,
        )
        encoded_time = self.time_embedding(time_column)
        return self.mlp(torch.cat((embedding, soft_labels, encoded_time), dim=1))


class BasinFlowModel(nn.Module):
    """Sparse graph encoder plus flow head implementing the proposal protocol."""

    checkpoint_format = "kemenyflow-basin-flow-v1"

    def __init__(
        self,
        network: KineticNetwork,
        n_clusters: int,
        *,
        node_features: NDArray[np.float32] | None = None,
        embedding_dim: int = 64,
        hidden_dim: int = 128,
        graph_layers: int = 3,
        flow_depth: int = 3,
        dropout: float = 0.0,
        device: str | torch.device = "cpu",
    ) -> None:
        super().__init__()
        self.network_name = network.name
        self.n_clusters = int(n_clusters)
        self.device = torch.device(device)
        features = structural_features(network) if node_features is None else node_features
        features = np.asarray(features, dtype=np.float32)
        if features.shape[0] != network.n_states:
            raise ValueError("node feature count does not match network states")
        self.register_buffer(
            "node_features",
            torch.tensor(features, dtype=torch.float32, device=self.device),
        )
        self.register_buffer(
            "graph_operator",
            scipy_to_torch_sparse(normalized_graph_operator(network), device=self.device),
        )
        self.encoder = SparseGraphEncoder(
            features.shape[1],
            hidden_dim=hidden_dim,
            output_dim=embedding_dim,
            n_layers=graph_layers,
            dropout=dropout,
        )
        self.head = FlowHead(
            embedding_dim,
            n_clusters,
            hidden_dim=hidden_dim,
            depth=flow_depth,
        )
        self.architecture = {
            "feature_dim": int(features.shape[1]),
            "embedding_dim": int(embedding_dim),
            "hidden_dim": int(hidden_dim),
            "graph_layers": int(graph_layers),
            "flow_depth": int(flow_depth),
            "dropout": float(dropout),
        }
        self.to(self.device)

    def encode(self) -> torch.Tensor:
        return self.encoder(self.node_features, self.graph_operator)

    def velocity(
        self,
        soft_labels: torch.Tensor,
        time_value: float,
        *,
        embedding: torch.Tensor | None = None,
    ) -> torch.Tensor:
        graph_embedding = self.encode() if embedding is None else embedding
        return self.head(graph_embedding, soft_labels, time_value)

    def propose(
        self,
        labels: NDArray[np.int64],
        *,
        noise_scale: float,
        n_steps: int,
        rng: np.random.Generator,
    ) -> NDArray[np.int64]:
        self.eval()
        values = torch.tensor(labels, dtype=torch.long, device=self.device)
        soft = torch.nn.functional.one_hot(values, num_classes=self.n_clusters).float()
        torch_generator = torch.Generator(device=self.device)
        torch_generator.manual_seed(int(rng.integers(0, np.iinfo(np.int32).max)))
        if noise_scale > 0:
            soft = soft + noise_scale * torch.randn(
                soft.shape,
                dtype=soft.dtype,
                device=soft.device,
                generator=torch_generator,
            )
        step_size = 1.0 / n_steps
        with torch.no_grad():
            embedding = self.encode()
            for step in range(n_steps):
                soft = soft + step_size * self.velocity(
                    soft,
                    step * step_size,
                    embedding=embedding,
                )
        return soft.argmax(dim=1).cpu().numpy().astype(np.int64)
