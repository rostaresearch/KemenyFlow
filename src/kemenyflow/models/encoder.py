"""Sparse-tensor graph encoder used by the learned escape model."""

from __future__ import annotations

import numpy as np
import torch
from scipy import sparse
from torch import nn

from ..network import KineticNetwork


def normalized_graph_operator(network: KineticNetwork) -> sparse.csr_matrix:
    """Return row-normalized, symmetrized graph connectivity with self loops."""

    graph = network.transition + network.transition.T
    graph = graph.tocsr(copy=True)
    graph.data[:] = 1.0
    graph.setdiag(1.0)
    graph.eliminate_zeros()
    degree = np.asarray(graph.sum(axis=1)).reshape(-1)
    return (sparse.diags(1.0 / degree) @ graph).tocsr()


def scipy_to_torch_sparse(
    matrix: sparse.spmatrix,
    *,
    device: torch.device,
) -> torch.Tensor:
    coo = sparse.coo_matrix(matrix, dtype=np.float32)
    indices = torch.tensor(np.vstack((coo.row, coo.col)), dtype=torch.long, device=device)
    values = torch.tensor(coo.data, dtype=torch.float32, device=device)
    with torch.sparse.check_sparse_tensor_invariants():
        tensor = torch.sparse_coo_tensor(
            indices,
            values,
            coo.shape,
            device=device,
            check_invariants=True,
        )
    return tensor.coalesce()


class SparseGraphEncoder(nn.Module):
    """Full-graph mean GraphSAGE implemented with sparse matrix products."""

    def __init__(
        self,
        input_dim: int,
        *,
        hidden_dim: int = 128,
        output_dim: int = 64,
        n_layers: int = 3,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if n_layers < 1:
            raise ValueError("n_layers must be at least 1")
        dimensions = [input_dim] + [hidden_dim] * max(0, n_layers - 1) + [output_dim]
        self.layers = nn.ModuleList(
            nn.Linear(2 * dimensions[index], dimensions[index + 1]) for index in range(n_layers)
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, features: torch.Tensor, graph: torch.Tensor) -> torch.Tensor:
        values = features
        for index, layer in enumerate(self.layers):
            neighbors = torch.sparse.mm(graph, values)
            values = layer(torch.cat((values, neighbors), dim=1))
            if index + 1 < len(self.layers):
                values = self.dropout(torch.relu(values))
        return values
