"""Dense all-pairs commute-distance initialization."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike
from scipy.cluster.hierarchy import cut_tree, linkage
from scipy.spatial.distance import squareform

from .base import InitializationResult


def full_commute_initialize(mfpt: ArrayLike, n_clusters: int) -> InitializationResult:
    matrix = np.asarray(mfpt, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("mfpt must be a square matrix")
    distance = matrix + matrix.T
    np.fill_diagonal(distance, 0.0)
    condensed = squareform(distance, checks=False)
    hierarchy = linkage(condensed, method="average")
    labels = cut_tree(hierarchy, n_clusters=[n_clusters]).reshape(-1)
    return InitializationResult(
        labels=np.asarray(labels, dtype=np.int64),
        method="full_commute",
        metadata={"distance_shape": list(distance.shape)},
    )
