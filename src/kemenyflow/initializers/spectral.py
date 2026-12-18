"""Reversible spectral k-means initializer for glassy graph fallback."""

from __future__ import annotations

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import eigsh

from ..network import KineticNetwork
from ._clustering import kmeans_multistart, standardize_columns
from .base import InitializationResult


def spectral_initialize(
    network: KineticNetwork,
    n_clusters: int,
    *,
    random_state: int = 0,
) -> InitializationResult:
    if not network.is_reversible():
        raise ValueError("the current spectral initializer requires a reversible transition matrix")
    sqrt_pi = np.sqrt(network.stationary)
    similarity = sparse.diags(sqrt_pi) @ network.transition @ sparse.diags(1.0 / sqrt_pi)
    similarity = (0.5 * (similarity + similarity.T)).tocsr()
    _, vectors = eigsh(
        similarity,
        k=n_clusters,
        which="LA",
        v0=np.random.default_rng(random_state).normal(size=network.n_states),
    )
    embedding = standardize_columns(vectors)
    labels = kmeans_multistart(
        embedding,
        n_clusters,
        random_state=random_state,
        n_init=10,
    )
    return InitializationResult(
        labels=np.asarray(labels, dtype=np.int64),
        method="spectral",
        metadata={"embedding_shape": list(embedding.shape)},
    )
