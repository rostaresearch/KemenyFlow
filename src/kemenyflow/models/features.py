"""Deterministic graph-only node features."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from ..network import KineticNetwork


def structural_features(network: KineticNetwork) -> NDArray[np.float32]:
    """Build compact graph-only features without densifying adjacency.

    The features are deliberately simple and reproducible: log degree,
    stationary mass, self-transition probability, outgoing transition entropy,
    and mean neighbor stationary mass.
    """

    transition = network.transition
    n_states = network.n_states
    degree = np.diff(transition.indptr).astype(np.float64)
    self_transition = transition.diagonal()

    entropy = np.zeros(n_states, dtype=np.float64)
    neighbor_mass = np.zeros(n_states, dtype=np.float64)
    for node in range(n_states):
        start, end = transition.indptr[node : node + 2]
        probabilities = transition.data[start:end]
        neighbors = transition.indices[start:end]
        positive = probabilities > 0
        entropy[node] = -float(np.sum(probabilities[positive] * np.log(probabilities[positive])))
        if neighbors.size:
            neighbor_mass[node] = float(np.mean(network.stationary[neighbors]))

    features = np.column_stack(
        (
            np.log1p(degree),
            np.log(network.stationary),
            self_transition,
            entropy,
            np.log(np.maximum(neighbor_mass, np.finfo(np.float64).tiny)),
        )
    )
    mean = features.mean(axis=0)
    scale = features.std(axis=0)
    scale[scale <= np.finfo(np.float64).eps] = 1.0
    return np.asarray((features - mean) / scale, dtype=np.float32)
