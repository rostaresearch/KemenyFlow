"""Exact single-state coordinate ascent for the shared Tau2 objective."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy import sparse

from .objective import IncrementalTau2Scorer


@dataclass(frozen=True, slots=True)
class Tau2GreedyResult:
    """Result and audit trail from exact Tau2 coordinate ascent."""

    labels: NDArray[np.int64]
    lambda2: float
    tau2_lag_steps: float
    lambda2_history: tuple[float, ...]
    cluster_populations: NDArray[np.float64]
    n_moves: int
    n_sweeps: int
    candidate_moves: int
    converged: bool


def maximize_tau2(
    initial_labels: NDArray[np.integer] | list[int],
    transition: sparse.spmatrix,
    stationary: NDArray[np.floating],
    n_clusters: int,
    *,
    random_state: int = 0,
    max_sweeps: int = 100,
    max_moves: int = 10_000,
    improvement_tolerance: float = 1e-12,
    min_cluster_population: float = 0.0,
) -> Tau2GreedyResult:
    """Reach an exact single-state local maximum of coarse lambda2."""

    scorer = IncrementalTau2Scorer(
        transition,
        stationary,
        initial_labels,
        n_clusters,
    )
    generator = np.random.default_rng(random_state)
    history = [scorer.score.lambda2]
    n_moves = 0
    candidate_moves = 0
    converged = False
    completed_sweeps = 0

    for sweep in range(max_sweeps):
        completed_sweeps = sweep + 1
        accepted_this_sweep = 0
        for state in generator.permutation(scorer.labels.size):
            source = int(scorer.labels[state])
            if scorer.counts[source] <= 1:
                continue
            source_population = scorer.score.cluster_populations[source]
            if source_population - scorer.state_masses[state] < min_cluster_population:
                continue

            best_destination = source
            best_flux = None
            best_score = scorer.score
            for destination in range(n_clusters):
                if destination == source:
                    continue
                candidate_moves += 1
                candidate_flux, candidate_score = scorer.candidate_move(
                    int(state),
                    destination,
                )
                if candidate_score.lambda2 > best_score.lambda2 + improvement_tolerance:
                    best_destination = destination
                    best_flux = candidate_flux
                    best_score = candidate_score
            if best_destination == source:
                continue
            scorer.apply_move(
                int(state),
                best_destination,
                best_flux,
                best_score,
            )
            history.append(best_score.lambda2)
            n_moves += 1
            accepted_this_sweep += 1
            if n_moves >= max_moves:
                break
        if n_moves >= max_moves:
            break
        if accepted_this_sweep == 0:
            converged = True
            break

    return Tau2GreedyResult(
        labels=scorer.labels.copy(),
        lambda2=scorer.score.lambda2,
        tau2_lag_steps=scorer.score.tau2_lag_steps,
        lambda2_history=tuple(float(value) for value in history),
        cluster_populations=scorer.score.cluster_populations.copy(),
        n_moves=n_moves,
        n_sweeps=completed_sweeps,
        candidate_moves=candidate_moves,
        converged=converged,
    )
