"""Objective-gated learned basin escape."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .greedy import greedy_descent


class EscapeProposalModel(Protocol):
    """Minimal protocol implemented by learned or experimental proposal models."""

    def propose(
        self,
        labels: NDArray[np.int64],
        *,
        noise_scale: float,
        n_steps: int,
        rng: np.random.Generator,
    ) -> NDArray[np.int64]: ...


@dataclass(frozen=True, slots=True)
class EscapeResult:
    labels: NDArray[np.int64]
    score: float
    accepted: int
    attempted: int
    score_history: tuple[float, ...]


def basin_escape(
    labels: ArrayLike,
    initial_score: float,
    proposal_model: EscapeProposalModel,
    mfpt: ArrayLike,
    stationary: ArrayLike,
    n_clusters: int,
    *,
    noise_scale: float,
    n_steps: int,
    n_attempts: int,
    n_outer: int,
    random_state: int,
    greedy_max_moves: int,
    tolerance: float,
    preserve_nonempty: bool,
) -> EscapeResult:
    """Try learned proposals, greedily polish, and accept exact improvements."""

    rng = np.random.default_rng(random_state)
    current = np.asarray(labels, dtype=np.int64).copy()
    current_score = float(initial_score)
    history = [current_score]
    attempted = 0
    accepted = 0

    for _ in range(n_outer):
        best_labels = current
        best_score = current_score
        for _ in range(n_attempts):
            attempted += 1
            proposal = proposal_model.propose(
                current,
                noise_scale=noise_scale,
                n_steps=n_steps,
                rng=rng,
            )
            if np.unique(proposal).size != n_clusters:
                continue
            polished = greedy_descent(
                proposal,
                mfpt,
                stationary,
                n_clusters,
                max_moves=greedy_max_moves,
                tolerance=tolerance,
                preserve_nonempty=preserve_nonempty,
            )
            if polished.score < best_score - tolerance:
                best_labels = polished.labels
                best_score = polished.score
        if best_score >= current_score - tolerance:
            break
        current = best_labels.copy()
        current_score = best_score
        history.append(current_score)
        accepted += 1

    return EscapeResult(
        labels=current,
        score=current_score,
        accepted=accepted,
        attempted=attempted,
        score_history=tuple(history),
    )
