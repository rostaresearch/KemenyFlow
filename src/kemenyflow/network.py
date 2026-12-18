"""Canonical transition-network data container."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import sparse

from .validation import (
    as_transition_matrix,
    reversibility_residual,
    stationary_distribution,
    validate_stationary_distribution,
)


@dataclass(frozen=True, slots=True)
class KineticNetwork:
    """Validated Markov transition network used by every package component."""

    transition: sparse.csr_matrix
    stationary: NDArray[np.float64]
    name: str = "network"
    node_features: NDArray[np.float64] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_transition(
        cls,
        transition: ArrayLike | sparse.spmatrix,
        *,
        stationary: ArrayLike | None = None,
        name: str = "network",
        node_features: ArrayLike | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> KineticNetwork:
        matrix = as_transition_matrix(transition)
        pi = (
            stationary_distribution(matrix)
            if stationary is None
            else validate_stationary_distribution(stationary, matrix.shape[0])
        )
        residual = np.linalg.norm(np.asarray(pi @ matrix).reshape(-1) - pi, ord=1)
        if residual > 1e-7:
            raise ValueError(
                "provided stationary distribution does not satisfy pi @ T = pi; "
                f"L1 residual is {residual:.3e}"
            )

        features = None
        if node_features is not None:
            features = np.asarray(node_features, dtype=np.float64)
            if features.ndim != 2 or features.shape[0] != matrix.shape[0]:
                raise ValueError(
                    "node_features must have shape (n_states, n_features); "
                    f"received {features.shape}"
                )
            if not np.isfinite(features).all():
                raise ValueError("node_features contains NaN or infinite values")

        return cls(
            transition=matrix,
            stationary=pi,
            name=name,
            node_features=features,
            metadata=dict(metadata or {}),
        )

    @property
    def n_states(self) -> int:
        return int(self.transition.shape[0])

    @property
    def n_edges(self) -> int:
        return int(self.transition.nnz)

    @property
    def reversibility_residual(self) -> float:
        return reversibility_residual(self.transition, self.stationary)

    def is_reversible(self, tolerance: float = 1e-8) -> bool:
        return self.reversibility_residual <= tolerance
