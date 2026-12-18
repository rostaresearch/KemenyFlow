"""Generate local-minimum-to-better-minimum training pairs."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ..optimizers.greedy import greedy_descent


@dataclass(frozen=True, slots=True)
class EscapePair:
    source: NDArray[np.int64]
    target: NDArray[np.int64]
    source_score: float
    target_score: float
    hamming: int
    block_size: int


def _relabel_block(
    labels: NDArray[np.int64],
    n_clusters: int,
    block_size: int,
    rng: np.random.Generator,
) -> NDArray[np.int64]:
    result = labels.copy()
    nodes = rng.choice(labels.size, size=min(block_size, labels.size), replace=False)
    for node in nodes:
        choices = np.delete(np.arange(n_clusters), result[node])
        result[node] = int(rng.choice(choices))
    return result


def generate_escape_pairs(
    prototype: ArrayLike,
    mfpt: ArrayLike,
    stationary: ArrayLike,
    n_clusters: int,
    *,
    n_local_minima: int = 30,
    attempts_per_minimum: int = 40,
    initial_block_max: int = 8,
    escape_block_min: int = 4,
    escape_block_max: int = 20,
    random_start_fraction: float = 0.7,
    greedy_max_moves: int = 10_000,
    tolerance: float = 1e-4,
    random_state: int = 0,
) -> list[EscapePair]:
    """Generate successful block-perturbation escapes for flow matching."""

    if not 0 <= random_start_fraction <= 1:
        raise ValueError("random_start_fraction must lie in [0, 1]")
    rng = np.random.default_rng(random_state)
    base = np.asarray(prototype, dtype=np.int64)
    minima: list[tuple[NDArray[np.int64], float]] = []
    for _ in range(n_local_minima):
        if rng.random() < random_start_fraction:
            start = rng.integers(0, n_clusters, size=base.size, dtype=np.int64)
        else:
            size = int(rng.integers(1, initial_block_max + 1))
            start = _relabel_block(base, n_clusters, size, rng)
        minimum = greedy_descent(
            start,
            mfpt,
            stationary,
            n_clusters,
            max_moves=greedy_max_moves,
            tolerance=min(tolerance, 1e-12),
        )
        minima.append((minimum.labels, minimum.score))

    pairs: list[EscapePair] = []
    for source, source_score in minima:
        for _ in range(attempts_per_minimum):
            block_size = int(rng.integers(escape_block_min, escape_block_max + 1))
            perturbed = _relabel_block(source, n_clusters, block_size, rng)
            target = greedy_descent(
                perturbed,
                mfpt,
                stationary,
                n_clusters,
                max_moves=greedy_max_moves,
                tolerance=min(tolerance, 1e-12),
            )
            if target.score < source_score - tolerance:
                pairs.append(
                    EscapePair(
                        source=source.copy(),
                        target=target.labels.copy(),
                        source_score=float(source_score),
                        target_score=float(target.score),
                        hamming=int(np.count_nonzero(source != target.labels)),
                        block_size=block_size,
                    )
                )
    return pairs
