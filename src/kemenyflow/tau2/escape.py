"""Tau2-specific learned basin escape with an exact acceptance gate."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np
from numpy.typing import NDArray
from scipy import sparse

from .objective import score_partition
from .optimizer import maximize_tau2


class Tau2ProposalModel(Protocol):
    """Minimal proposal contract implemented by the graph flow model."""

    def propose(
        self,
        labels: NDArray[np.int64],
        *,
        noise_scale: float,
        n_steps: int,
        rng: np.random.Generator,
    ) -> NDArray[np.int64]: ...


@dataclass(frozen=True, slots=True)
class Tau2EscapeSearchConfig:
    """Inference budget for objective-gated learned proposals."""

    noise_scale: float = 0.25
    flow_steps: int = 20
    n_attempts: int = 12
    n_outer: int = 2
    proposals_to_polish: int = 1
    greedy_max_sweeps: int = 100
    greedy_max_moves: int = 10_000
    improvement_tolerance: float = 1e-12
    min_cluster_population: float = 0.0


@dataclass(frozen=True, slots=True)
class Tau2EscapeResult:
    """Final labels and audit counters from learned Tau2 escape."""

    labels: NDArray[np.int64]
    lambda2: float
    tau2_lag_steps: float
    cluster_populations: NDArray[np.float64]
    lambda2_history: tuple[float, ...]
    attempted_proposals: int
    valid_proposals: int
    polished_proposals: int
    accepted_outer_rounds: int
    greedy_candidate_moves: int
    greedy_accepted_moves: int
    greedy_sweeps: int


def learned_tau2_escape(
    labels: NDArray[np.integer],
    proposal_model: Tau2ProposalModel,
    transition: sparse.spmatrix,
    stationary: NDArray[np.floating],
    n_clusters: int,
    *,
    random_state: int,
    config: Tau2EscapeSearchConfig | None = None,
) -> Tau2EscapeResult:
    """Propose basin jumps, polish selected proposals, and accept exact gains.

    Raw Tau2 screening avoids running a full coordinate-ascent polish for every
    neural sample. The final decision is still exact: only a polished partition
    with a strictly larger recomputed coarse lambda2 can replace the incumbent.
    """

    settings = config or Tau2EscapeSearchConfig()
    if settings.n_attempts < 1 or settings.n_outer < 1:
        raise ValueError("n_attempts and n_outer must be positive")
    if settings.proposals_to_polish < 1:
        raise ValueError("proposals_to_polish must be positive")

    generator = np.random.default_rng(random_state)
    current = np.asarray(labels, dtype=np.int64).copy()
    current_score = score_partition(
        transition,
        stationary,
        current,
        n_clusters,
    )
    history = [current_score.lambda2]
    attempted = 0
    valid = 0
    polished_count = 0
    accepted = 0
    greedy_candidates = 0
    greedy_moves = 0
    greedy_sweeps = 0

    for _ in range(settings.n_outer):
        screened: list[tuple[float, NDArray[np.int64]]] = []
        seen: set[bytes] = set()
        for _ in range(settings.n_attempts):
            attempted += 1
            proposal = np.asarray(
                proposal_model.propose(
                    current,
                    noise_scale=settings.noise_scale,
                    n_steps=settings.flow_steps,
                    rng=generator,
                ),
                dtype=np.int64,
            )
            if proposal.shape != current.shape:
                continue
            if np.any(proposal < 0) or np.any(proposal >= n_clusters):
                continue
            if np.unique(proposal).size != n_clusters:
                continue
            key = proposal.tobytes()
            if key in seen:
                continue
            seen.add(key)
            raw = score_partition(
                transition,
                stationary,
                proposal,
                n_clusters,
            )
            if np.min(raw.cluster_populations) < settings.min_cluster_population:
                continue
            valid += 1
            screened.append((raw.lambda2, proposal))

        if not screened:
            break
        screened.sort(key=lambda item: item[0], reverse=True)
        best = None
        for _, proposal in screened[: settings.proposals_to_polish]:
            polished_count += 1
            polished = maximize_tau2(
                proposal,
                transition,
                stationary,
                n_clusters,
                random_state=int(generator.integers(0, np.iinfo(np.int32).max)),
                max_sweeps=settings.greedy_max_sweeps,
                max_moves=settings.greedy_max_moves,
                improvement_tolerance=settings.improvement_tolerance,
                min_cluster_population=settings.min_cluster_population,
            )
            greedy_candidates += polished.candidate_moves
            greedy_moves += polished.n_moves
            greedy_sweeps += polished.n_sweeps
            if best is None or polished.lambda2 > best.lambda2:
                best = polished

        if best is None or best.lambda2 <= current_score.lambda2 + settings.improvement_tolerance:
            break
        current = best.labels.copy()
        current_score = score_partition(
            transition,
            stationary,
            current,
            n_clusters,
        )
        history.append(current_score.lambda2)
        accepted += 1

    return Tau2EscapeResult(
        labels=current,
        lambda2=current_score.lambda2,
        tau2_lag_steps=current_score.tau2_lag_steps,
        cluster_populations=current_score.cluster_populations.copy(),
        lambda2_history=tuple(float(value) for value in history),
        attempted_proposals=attempted,
        valid_proposals=valid,
        polished_proposals=polished_count,
        accepted_outer_rounds=accepted,
        greedy_candidate_moves=greedy_candidates,
        greedy_accepted_moves=greedy_moves,
        greedy_sweeps=greedy_sweeps,
    )
