"""Shared initializer result type."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True, slots=True)
class InitializationResult:
    labels: NDArray[np.int64]
    method: str
    metadata: dict[str, Any] = field(default_factory=dict)
