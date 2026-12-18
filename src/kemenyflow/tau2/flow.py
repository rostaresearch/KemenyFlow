"""Tau2Flow: maximize the slowest relaxation time of the coarse model.

The pipeline is a commute-time start, exact single-state ascent of the coarse
second eigenvalue, and optional learned escape with an exact acceptance gate.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from ..initializers import (
    full_commute_initialize,
    landmark_commute_initialize,
    spectral_initialize,
)
from ..network import KineticNetwork
from ..objectives import compute_dense_mfpt
from .escape import Tau2EscapeSearchConfig, learned_tau2_escape
from .optimizer import maximize_tau2


@dataclass(frozen=True, slots=True)
class Tau2FlowConfig:
    """Start, ascent and escape settings for one Tau2Flow run."""

    initializer: Literal["agglo_commute", "landmark_commute", "spectral"] = "agglo_commute"
    n_landmarks: int = 40
    max_sweeps: int = 100
    max_moves: int = 10_000
    improvement_tolerance: float = 1e-12
    min_cluster_population: float = 0.0
    solver_tolerance: float = 1e-8
    max_dense_memory_bytes: int = 4 * 1024**3
    search: Tau2EscapeSearchConfig = field(default_factory=Tau2EscapeSearchConfig)


@dataclass(frozen=True, slots=True)
class Tau2FlowResult:
    labels: NDArray[np.int64]
    lambda2: float
    tau2_lag_steps: float
    greedy_lambda2: float
    accepted_escape_rounds: int


def tau2flow(
    network: KineticNetwork,
    n_clusters: int,
    *,
    seed: int = 0,
    checkpoint_path: str | Path | None = None,
    config: Tau2FlowConfig | None = None,
    device: str = "cpu",
) -> Tau2FlowResult:
    """Run Tau2Flow on a kinetic network. Without a checkpoint, no escape is attempted."""

    settings = config or Tau2FlowConfig()
    transition, stationary = network.transition, network.stationary
    if settings.initializer == "agglo_commute":
        mfpt = compute_dense_mfpt(
            transition, stationary, max_memory_bytes=settings.max_dense_memory_bytes
        )
        initialized = full_commute_initialize(mfpt, n_clusters)
    elif settings.initializer == "landmark_commute":
        initialized = landmark_commute_initialize(
            network,
            n_clusters,
            n_landmarks=min(settings.n_landmarks, network.n_states),
            random_state=seed,
            tolerance=settings.solver_tolerance,
            require_reversible=False,
        )
    else:
        initialized = spectral_initialize(network, n_clusters, random_state=seed)

    greedy = maximize_tau2(
        initialized.labels,
        transition,
        stationary,
        n_clusters,
        random_state=seed,
        max_sweeps=settings.max_sweeps,
        max_moves=settings.max_moves,
        improvement_tolerance=settings.improvement_tolerance,
        min_cluster_population=settings.min_cluster_population,
    )
    if checkpoint_path is None:
        return Tau2FlowResult(
            labels=greedy.labels,
            lambda2=greedy.lambda2,
            tau2_lag_steps=greedy.tau2_lag_steps,
            greedy_lambda2=greedy.lambda2,
            accepted_escape_rounds=0,
        )

    from ..models.checkpoint import load_basin_flow_checkpoint

    model, _ = load_basin_flow_checkpoint(checkpoint_path, network, device=device)
    if model.n_clusters != n_clusters:
        raise ValueError("checkpoint cluster count does not match n_clusters")
    escaped = learned_tau2_escape(
        greedy.labels,
        model,
        transition,
        stationary,
        n_clusters,
        random_state=seed,
        config=settings.search,
    )
    return Tau2FlowResult(
        labels=escaped.labels,
        lambda2=escaped.lambda2,
        tau2_lag_steps=escaped.tau2_lag_steps,
        greedy_lambda2=greedy.lambda2,
        accepted_escape_rounds=escaped.accepted_outer_rounds,
    )
