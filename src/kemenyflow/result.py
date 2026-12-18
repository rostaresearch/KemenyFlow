"""Serializable result objects for clustering and benchmarking."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True, slots=True)
class StageRecord:
    """One accepted pipeline stage."""

    name: str
    score: float | None
    elapsed_seconds: float
    details: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class ClusteringResult:
    """Final labels plus enough provenance to reproduce the run."""

    labels: NDArray[np.int64]
    initial_labels: NDArray[np.int64]
    score: float
    score_kind: str
    initial_score: float
    score_history: tuple[float, ...]
    n_clusters: int
    random_state: int
    stages: tuple[StageRecord, ...]
    timings: dict[str, float]
    config: dict[str, Any]
    metadata: dict[str, Any] = field(default_factory=dict)
    peak_memory_mb: float | None = None

    def to_dict(self, *, include_labels: bool = True) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "score": float(self.score),
            "score_kind": self.score_kind,
            "initial_score": float(self.initial_score),
            "score_history": [float(value) for value in self.score_history],
            "n_clusters": int(self.n_clusters),
            "random_state": int(self.random_state),
            "stages": [asdict(stage) for stage in self.stages],
            "timings": {key: float(value) for key, value in self.timings.items()},
            "config": self.config,
            "metadata": self.metadata,
            "peak_memory_mb": self.peak_memory_mb,
        }
        if include_labels:
            payload["labels"] = self.labels.astype(int).tolist()
            payload["initial_labels"] = self.initial_labels.astype(int).tolist()
        return payload

    def save_json(self, path: str | Path, *, include_labels: bool = True) -> None:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(
            json.dumps(self.to_dict(include_labels=include_labels), indent=2, sort_keys=True)
            + "\n",
            encoding="utf-8",
        )
