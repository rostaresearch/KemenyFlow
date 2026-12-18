"""Go/no-go diagnostic for whether block perturbations expose escape signal."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from .greedy import greedy_descent


@dataclass(frozen=True, slots=True)
class EscapeSignal:
    attempts: int
    successes: int
    success_rate: float
    best_improvement: float
    median_hamming: float | None


def diagnose_escape_signal(
    labels: ArrayLike,
    baseline_score: float,
    mfpt: ArrayLike,
    stationary: ArrayLike,
    n_clusters: int,
    *,
    attempts: int = 100,
    block_min: int = 4,
    block_max: int = 20,
    random_state: int = 0,
    greedy_max_moves: int = 10_000,
    tolerance: float = 1e-12,
) -> EscapeSignal:
    rng = np.random.default_rng(random_state)
    start = np.asarray(labels, dtype=np.int64)
    improvements: list[float] = []
    hamming: list[int] = []
    for _ in range(attempts):
        proposal = start.copy()
        block_size = min(start.size, int(rng.integers(block_min, block_max + 1)))
        nodes = rng.choice(start.size, size=block_size, replace=False)
        for node in nodes:
            choices = np.delete(np.arange(n_clusters), proposal[node])
            proposal[node] = int(rng.choice(choices))
        result = greedy_descent(
            proposal,
            mfpt,
            stationary,
            n_clusters,
            max_moves=greedy_max_moves,
            tolerance=tolerance,
        )
        if result.score < baseline_score - tolerance:
            improvements.append(float(baseline_score - result.score))
            hamming.append(int(np.count_nonzero(result.labels != start)))
    return EscapeSignal(
        attempts=attempts,
        successes=len(improvements),
        success_rate=len(improvements) / attempts,
        best_improvement=max(improvements, default=0.0),
        median_hamming=float(np.median(hamming)) if hamming else None,
    )
