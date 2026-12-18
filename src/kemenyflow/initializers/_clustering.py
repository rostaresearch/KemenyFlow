"""Small deterministic wrappers around SciPy clustering primitives."""

from __future__ import annotations

import warnings

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.cluster.vq import ClusterError, kmeans2


def standardize_columns(values: ArrayLike) -> NDArray[np.float64]:
    matrix = np.asarray(values, dtype=np.float64)
    mean = matrix.mean(axis=0)
    scale = matrix.std(axis=0)
    scale[scale <= np.finfo(np.float64).eps] = 1.0
    return (matrix - mean) / scale


def kmeans_multistart(
    values: ArrayLike,
    n_clusters: int,
    *,
    random_state: int,
    n_init: int = 10,
    max_iterations: int = 100,
) -> NDArray[np.int64]:
    """Run seeded k-means++ starts and retain the lowest-inertia result."""

    matrix = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(random_state)
    best_labels: NDArray[np.int64] | None = None
    best_inertia = np.inf
    for _ in range(n_init):
        seed = int(rng.integers(0, np.iinfo(np.int32).max))
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error", UserWarning)
                centers, labels = kmeans2(
                    matrix,
                    n_clusters,
                    iter=max_iterations,
                    minit="++",
                    missing="raise",
                    check_finite=True,
                    seed=seed,
                )
        except (ClusterError, UserWarning):
            continue
        labels = np.asarray(labels, dtype=np.int64)
        if np.unique(labels).size != n_clusters:
            continue
        inertia = float(np.sum((matrix - centers[labels]) ** 2))
        if inertia < best_inertia:
            best_inertia = inertia
            best_labels = labels.copy()
    if best_labels is None:
        raise RuntimeError("k-means failed to produce all requested clusters")
    return best_labels
