"""Typed configuration for the public clustering pipeline."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal

InitializerName = Literal["landmark_commute", "full_commute", "spectral"]


@dataclass(frozen=True, slots=True)
class EscapeConfig:
    """Inference controls for the learned basin-escape stage.

    Noise and search budgets are intentionally explicit because the checked-in
    experiments show that they materially change the final result.
    """

    enabled: bool = False
    noise_scale: float = 0.4
    n_attempts: int = 30
    n_outer: int = 5
    flow_steps: int = 50

    def __post_init__(self) -> None:
        if self.noise_scale < 0:
            raise ValueError("noise_scale must be non-negative")
        for name in ("n_attempts", "n_outer", "flow_steps"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be at least 1")


@dataclass(frozen=True, slots=True)
class SparseConfig:
    """Sparse solver and stochastic search controls, explicit in every result."""

    exact_diagonal: bool = False
    diagonal_probes: int = 256
    deflation_modes: int = 0
    cache_columns: int = 8
    verify_every: int = 50
    max_solver_iterations: int = 2000
    minimum_improvement: float = 5e-3

    def __post_init__(self):
        for name in ("diagonal_probes", "cache_columns", "verify_every", "max_solver_iterations"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be positive")
        if self.deflation_modes < 0 or self.minimum_improvement < 0:
            raise ValueError("sparse search thresholds must be nonnegative")


@dataclass(frozen=True, slots=True)
class KemenyFlowConfig:
    """Configuration for graph-only Kemeny clustering."""

    n_clusters: int
    initializer: InitializerName = "landmark_commute"
    n_landmarks: int = 100
    random_state: int = 0
    greedy_max_moves: int = 10_000
    improvement_tolerance: float = 1e-12
    preserve_nonempty_clusters: bool = True
    max_dense_memory_bytes: int = 4 * 1024**3
    solver_tolerance: float = 1e-8
    require_reversible_landmark: bool = True
    escape: EscapeConfig = field(default_factory=EscapeConfig)
    backend: Literal["dense", "sparse_lu", "sparse_amg"] = "dense"
    sparse: SparseConfig = field(default_factory=SparseConfig)

    def __post_init__(self) -> None:
        if self.backend not in {"dense", "sparse_lu", "sparse_amg"}:
            raise ValueError("backend must be dense, sparse_lu or sparse_amg")
        if self.backend != "dense" and self.initializer == "full_commute":
            raise ValueError("full_commute requires the dense backend")
        if self.n_clusters < 2:
            raise ValueError("n_clusters must be at least 2")
        if self.n_landmarks < self.n_clusters:
            raise ValueError("n_landmarks must be at least n_clusters")
        if self.greedy_max_moves < 1:
            raise ValueError("greedy_max_moves must be at least 1")
        if self.improvement_tolerance <= 0:
            raise ValueError("improvement_tolerance must be positive")
        if self.max_dense_memory_bytes < 1:
            raise ValueError("max_dense_memory_bytes must be positive")
        if self.solver_tolerance <= 0:
            raise ValueError("solver_tolerance must be positive")

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable configuration."""

        return asdict(self)
