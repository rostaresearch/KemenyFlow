"""Small, explicit IO helpers for network inputs and result labels."""

from __future__ import annotations

import os
import time
from uuid import uuid4
from pathlib import Path

import numpy as np
from scipy import sparse

from .network import KineticNetwork


def load_transition(
    path: str | Path,
    *,
    stationary_path: str | Path | None = None,
    name: str | None = None,
) -> KineticNetwork:
    """Load a dense `.npy`, sparse `.npz`, or text transition matrix."""

    source = Path(path)
    suffix = source.suffix.lower()
    if suffix == ".npy":
        transition = np.load(source)
    elif suffix == ".npz":
        try:
            transition = sparse.load_npz(source)
        except (ValueError, KeyError):
            archive = np.load(source, allow_pickle=False)
            if "transition" not in archive:
                raise ValueError(
                    f"{source} is not a SciPy sparse matrix and has no 'transition' array"
                ) from None
            transition = archive["transition"]
    else:
        transition = np.loadtxt(source)

    stationary = None if stationary_path is None else np.load(stationary_path)
    return KineticNetwork.from_transition(
        transition,
        stationary=stationary,
        name=name or source.stem,
        metadata={"source": str(source.resolve())},
    )


def save_labels(path: str | Path, labels: np.ndarray) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    np.save(destination, np.asarray(labels, dtype=np.int64))


def atomic_write_text(destination, text, *, encoding="utf-8"):
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.{uuid4().hex}.tmp")
    try:
        temporary.write_text(text, encoding=encoding)
        for attempt in range(8):
            try:
                os.replace(temporary, destination)
                return destination
            except OSError:
                if attempt == 7:
                    raise
                time.sleep(0.1 * (attempt + 1))
    finally:
        temporary.unlink(missing_ok=True)
