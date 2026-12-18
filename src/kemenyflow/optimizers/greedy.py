"""Exact best-improvement single-node descent."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ..objectives.dense_kemeny import IncrementalKemenyScorer, score_partition


@dataclass(frozen=True, slots=True)
class GreedyResult:
    labels: NDArray[np.int64]
    score: float
    n_moves: int
    score_history: tuple[float, ...]
    converged: bool


def greedy_descent(
    labels: ArrayLike,
    mfpt: ArrayLike,
    stationary: ArrayLike,
    n_clusters: int,
    *,
    max_moves: int = 10_000,
    tolerance: float = 1e-12,
    preserve_nonempty: bool = True,
) -> GreedyResult:
    """Run exact best-improvement descent until no improving flip remains."""

    scorer = IncrementalKemenyScorer(mfpt, stationary, n_clusters)
    scorer.initialize(labels)
    current_score = scorer.score()
    history = [current_score]
    converged = False

    for _ in range(max_moves):
        delta = scorer.delta_table(preserve_nonempty=preserve_nonempty)
        flat_index = int(np.argmin(delta))
        best_delta = float(delta.flat[flat_index])
        if best_delta >= -tolerance:
            converged = True
            break
        node, destination = np.unravel_index(flat_index, delta.shape)
        current_score += scorer.apply_move(int(node), int(destination))
        history.append(current_score)

    final_labels = scorer.labels.copy()
    # Recompute once to remove accumulated floating-point drift.
    exact_score = score_partition(final_labels, mfpt, stationary, n_clusters)
    history[-1] = exact_score
    return GreedyResult(
        labels=final_labels,
        score=exact_score,
        n_moves=len(history) - 1,
        score_history=tuple(float(value) for value in history),
        converged=converged,
    )
