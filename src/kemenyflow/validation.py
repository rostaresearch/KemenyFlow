"""Validation and stationary-distribution utilities."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import sparse
from scipy.sparse.linalg import eigs

from .exceptions import InvalidNetworkError


def as_transition_matrix(
    transition: ArrayLike | sparse.spmatrix,
    *,
    stochastic_tolerance: float = 1e-8,
) -> sparse.csr_matrix:
    """Validate and return a finite row-stochastic CSR matrix."""

    if sparse.issparse(transition):
        matrix = sparse.csr_matrix(transition, dtype=np.float64, copy=True)
    else:
        array = np.asarray(transition, dtype=np.float64)
        if array.ndim != 2:
            raise InvalidNetworkError("transition must be a two-dimensional square matrix")
        matrix = sparse.csr_matrix(array)

    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise InvalidNetworkError(f"transition must be square; received shape {matrix.shape}")
    if matrix.shape[0] < 2:
        raise InvalidNetworkError("transition must contain at least two states")
    if matrix.data.size and not np.isfinite(matrix.data).all():
        raise InvalidNetworkError("transition contains NaN or infinite values")
    if matrix.data.size and float(matrix.data.min()) < -stochastic_tolerance:
        raise InvalidNetworkError("transition contains negative probabilities")

    # Remove harmless roundoff below zero before checking row sums.
    matrix.data[matrix.data < 0] = 0.0
    matrix.eliminate_zeros()
    row_sums = np.asarray(matrix.sum(axis=1)).reshape(-1)
    if not np.allclose(row_sums, 1.0, atol=stochastic_tolerance, rtol=0.0):
        largest = float(np.max(np.abs(row_sums - 1.0)))
        raise InvalidNetworkError(
            f"transition rows must sum to one; largest absolute row-sum error is {largest:.3e}"
        )
    return matrix


def validate_stationary_distribution(
    stationary: ArrayLike,
    n_states: int,
    *,
    tolerance: float = 1e-12,
) -> NDArray[np.float64]:
    """Validate, normalize, and flatten a stationary distribution."""

    pi = np.asarray(stationary, dtype=np.float64).reshape(-1)
    if pi.shape != (n_states,):
        raise InvalidNetworkError(
            f"stationary distribution must have shape ({n_states},); received {pi.shape}"
        )
    if not np.isfinite(pi).all() or np.any(pi < -tolerance):
        raise InvalidNetworkError("stationary distribution must be finite and non-negative")
    pi[pi < 0] = 0.0
    total = float(pi.sum())
    if total <= tolerance:
        raise InvalidNetworkError("stationary distribution has zero total mass")
    pi /= total
    if np.any(pi <= 0):
        raise InvalidNetworkError(
            "stationary distribution must be strictly positive; restrict the input to one "
            "irreducible communicating class"
        )
    return pi


def stationary_distribution(transition: sparse.csr_matrix) -> NDArray[np.float64]:
    """Compute the dominant left eigenvector of a stochastic matrix."""

    n_states = transition.shape[0]
    if n_states <= 3:
        values, vectors = np.linalg.eig(transition.toarray().T)
        index = int(np.argmin(np.abs(values - 1.0)))
        vector = np.real(vectors[:, index])
    else:
        _, vectors = eigs(transition.T.tocsc(), k=1, which="LM", maxiter=20_000)
        vector = np.real(vectors[:, 0])

    # Eigenvectors are sign-indeterminate. Absolute values are robust to a
    # global sign and to tiny component-level roundoff around zero.
    pi = np.abs(vector)
    pi = validate_stationary_distribution(pi, n_states)
    residual = np.linalg.norm(np.asarray(pi @ transition).reshape(-1) - pi, ord=1)
    if residual > 1e-7:
        raise InvalidNetworkError(
            f"failed to compute a stationary distribution; L1 residual is {residual:.3e}"
        )
    return pi


def reversibility_residual(
    transition: sparse.csr_matrix,
    stationary: NDArray[np.float64],
) -> float:
    """Return the maximum detailed-balance flux mismatch."""

    flux = sparse.diags(stationary) @ transition
    mismatch = flux - flux.T
    if mismatch.nnz == 0:
        return 0.0
    return float(np.max(np.abs(mismatch.data)))
