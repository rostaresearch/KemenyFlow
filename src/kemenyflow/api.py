"""High-level, scope-aware KemenyFlow estimator."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
from numpy.typing import ArrayLike
from scipy import sparse

from .config import KemenyFlowConfig
from .initializers import (
    full_commute_initialize,
    landmark_commute_initialize,
    spectral_initialize,
)
from .network import KineticNetwork
from .objectives import compute_dense_mfpt, score_partition
from .optimizers import EscapeProposalModel, basin_escape, greedy_descent
from .result import ClusteringResult, StageRecord


class KemenyFlow:
    """Graph-only Kemeny clustering with optional learned basin escape."""

    def __init__(self, config: KemenyFlowConfig):
        self.config = config
        self.result_: ClusteringResult | None = None

    def fit_predict(
        self,
        transition: ArrayLike | sparse.spmatrix | KineticNetwork,
        *,
        stationary_distribution: ArrayLike | None = None,
        mfpt: ArrayLike | None = None,
        escape_model: EscapeProposalModel | None = None,
        name: str = "network",
        node_features: ArrayLike | None = None,
    ) -> ClusteringResult:
        """Run initialization, exact greedy polish, and optional learned escape."""

        total_start = time.perf_counter()
        network_start = time.perf_counter()
        network = (
            transition
            if isinstance(transition, KineticNetwork)
            else KineticNetwork.from_transition(
                transition,
                stationary=stationary_distribution,
                name=name,
                node_features=node_features,
            )
        )
        if self.config.n_clusters >= network.n_states:
            raise ValueError("n_clusters must be smaller than the number of states")
        timings: dict[str, float] = {"validation": time.perf_counter() - network_start}

        if self.config.backend != "dense":
            from .optimizers.sparse_pipeline import fit_sparse

            self.result_ = fit_sparse(network, self.config, escape_model=escape_model)
            return self.result_

        dense_mfpt = None if mfpt is None else np.asarray(mfpt, dtype=np.float64)
        if dense_mfpt is not None and dense_mfpt.shape != (network.n_states, network.n_states):
            raise ValueError("provided mfpt shape does not match the transition matrix")

        if self.config.initializer == "full_commute" and dense_mfpt is None:
            dense_start = time.perf_counter()
            dense_mfpt = compute_dense_mfpt(
                network.transition,
                network.stationary,
                max_memory_bytes=self.config.max_dense_memory_bytes,
            )
            timings["dense_mfpt"] = time.perf_counter() - dense_start

        initializer_start = time.perf_counter()
        if self.config.initializer == "landmark_commute":
            initialized = landmark_commute_initialize(
                network,
                self.config.n_clusters,
                n_landmarks=self.config.n_landmarks,
                random_state=self.config.random_state,
                tolerance=self.config.solver_tolerance,
                require_reversible=self.config.require_reversible_landmark,
            )
        elif self.config.initializer == "full_commute":
            initialized = full_commute_initialize(dense_mfpt, self.config.n_clusters)
        elif self.config.initializer == "spectral":
            initialized = spectral_initialize(
                network,
                self.config.n_clusters,
                random_state=self.config.random_state,
            )
        else:  # pragma: no cover - Literal typing and dataclass validation protect this
            raise ValueError(f"unsupported initializer: {self.config.initializer}")
        timings["initialization"] = time.perf_counter() - initializer_start

        if dense_mfpt is None:
            dense_start = time.perf_counter()
            dense_mfpt = compute_dense_mfpt(
                network.transition,
                network.stationary,
                max_memory_bytes=self.config.max_dense_memory_bytes,
            )
            timings["dense_mfpt"] = time.perf_counter() - dense_start

        initial_score = score_partition(
            initialized.labels,
            dense_mfpt,
            network.stationary,
            self.config.n_clusters,
        )
        stages: list[StageRecord] = [
            StageRecord(
                name="initialization",
                score=initial_score,
                elapsed_seconds=timings["initialization"],
                details={"method": initialized.method, **initialized.metadata},
            )
        ]

        greedy_start = time.perf_counter()
        greedy = greedy_descent(
            initialized.labels,
            dense_mfpt,
            network.stationary,
            self.config.n_clusters,
            max_moves=self.config.greedy_max_moves,
            tolerance=self.config.improvement_tolerance,
            preserve_nonempty=self.config.preserve_nonempty_clusters,
        )
        timings["greedy"] = time.perf_counter() - greedy_start
        stages.append(
            StageRecord(
                name="exact_greedy",
                score=greedy.score,
                elapsed_seconds=timings["greedy"],
                details={"n_moves": greedy.n_moves, "converged": greedy.converged},
            )
        )
        final_labels = greedy.labels
        final_score = greedy.score
        score_history = list(greedy.score_history)

        if self.config.escape.enabled:
            if escape_model is None:
                raise ValueError("escape.enabled=True requires an escape_model")
            escape_start = time.perf_counter()
            escaped = basin_escape(
                final_labels,
                final_score,
                escape_model,
                dense_mfpt,
                network.stationary,
                self.config.n_clusters,
                noise_scale=self.config.escape.noise_scale,
                n_steps=self.config.escape.flow_steps,
                n_attempts=self.config.escape.n_attempts,
                n_outer=self.config.escape.n_outer,
                random_state=self.config.random_state,
                greedy_max_moves=self.config.greedy_max_moves,
                tolerance=self.config.improvement_tolerance,
                preserve_nonempty=self.config.preserve_nonempty_clusters,
            )
            timings["escape"] = time.perf_counter() - escape_start
            final_labels = escaped.labels
            final_score = escaped.score
            score_history.extend(escaped.score_history[1:])
            stages.append(
                StageRecord(
                    name="learned_escape",
                    score=escaped.score,
                    elapsed_seconds=timings["escape"],
                    details={
                        "accepted_outer_rounds": escaped.accepted,
                        "attempted_proposals": escaped.attempted,
                        "noise_scale": self.config.escape.noise_scale,
                    },
                )
            )

        timings["total"] = time.perf_counter() - total_start
        metadata: dict[str, Any] = {
            "network": network.name,
            "n_states": network.n_states,
            "n_edges": network.n_edges,
            "reversibility_residual": network.reversibility_residual,
            "initializer": initialized.method,
        }
        result = ClusteringResult(
            labels=np.asarray(final_labels, dtype=np.int64),
            initial_labels=np.asarray(initialized.labels, dtype=np.int64).copy(),
            score=float(final_score),
            score_kind="absolute_dense_diff_kemeny",
            initial_score=float(initial_score),
            score_history=tuple(float(value) for value in score_history),
            n_clusters=self.config.n_clusters,
            random_state=self.config.random_state,
            stages=tuple(stages),
            timings=timings,
            config=self.config.to_dict(),
            metadata=metadata,
        )
        self.result_ = result
        return result

    @property
    def labels_(self) -> np.ndarray:
        if self.result_ is None:
            raise AttributeError("fit_predict must be called before labels_ is available")
        return self.result_.labels
