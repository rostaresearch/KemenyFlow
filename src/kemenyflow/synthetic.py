"""Small synthetic kinetic networks for examples and smoke tests."""

from __future__ import annotations

import numpy as np
from scipy import sparse

from .network import KineticNetwork


def koskin_chain(
    n_states: int,
    n_wells: int,
    *,
    beta: float = 4.0,
    holding_ratio: float = 9.0,
    random_state: int = 0,
) -> tuple[KineticNetwork, np.ndarray]:
    """Generate a reversible nearest-neighbor chain with metastable wells.

    The generated network is intentionally small and deterministic. It is
    useful for tutorials, installation checks and controlled scaling studies;
    it is not intended to reproduce a molecular dataset.
    """

    if n_wells < 2:
        raise ValueError("n_wells must be at least 2")
    if n_states <= n_wells:
        raise ValueError("n_states must exceed n_wells")
    if beta <= 0.0:
        raise ValueError("beta must be positive")
    if holding_ratio < 0.0:
        raise ValueError("holding_ratio must be non-negative")

    rng = np.random.default_rng(random_state)
    coordinate = np.linspace(0.0, 1.0, n_states)
    potential = 0.5 * (1.0 - np.cos(2.0 * np.pi * n_wells * coordinate))
    potential += 0.03 * rng.standard_normal(n_states)
    edge_weight = np.exp(-beta * np.maximum(potential[:-1], potential[1:]))
    weighted = sparse.diags(edge_weight, 1, shape=(n_states, n_states), format="csr")
    weighted = weighted + weighted.T
    off_degree = np.asarray(weighted.sum(axis=1)).reshape(-1)
    weighted = weighted + sparse.diags(holding_ratio * np.maximum(off_degree, 1e-12))
    degree = np.asarray(weighted.sum(axis=1)).reshape(-1)
    transition = sparse.diags(1.0 / degree) @ weighted
    stationary = degree / degree.sum()
    labels = np.minimum((coordinate * n_wells).astype(np.int64), n_wells - 1)
    network = KineticNetwork.from_transition(
        transition,
        stationary=stationary,
        name=f"koskin_1d_n{n_states}_m{n_wells}_seed{random_state}",
        metadata={
            "generator": "koskin_chain",
            "beta": beta,
            "holding_ratio": holding_ratio,
            "coordinate": coordinate,
            "potential": potential,
        },
    )
    return network, labels
