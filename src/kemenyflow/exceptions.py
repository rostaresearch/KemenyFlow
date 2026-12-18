"""Domain-specific exceptions with actionable user messages."""


class KemenyFlowError(Exception):
    """Base class for package errors."""


class InvalidNetworkError(KemenyFlowError, ValueError):
    """Raised when a transition network violates the package contract."""


class MemoryBudgetError(KemenyFlowError, MemoryError):
    """Raised before an operation would exceed its configured memory budget."""


class SolverConvergenceError(KemenyFlowError, RuntimeError):
    """Raised when a numerical solver fails to meet its convergence criterion."""


class OptionalDependencyError(KemenyFlowError, ImportError):
    """Raised when an explicitly selected feature needs an optional dependency."""
