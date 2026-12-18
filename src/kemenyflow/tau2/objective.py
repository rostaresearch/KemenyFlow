"""Shared stationary-flux objective for the Tau2 benchmark.

For a crisp assignment ``g`` and stationary flux ``J = diag(pi) T``, the
coarse flux is

    F_ab = sum_{i:g(i)=a, j:g(j)=b} J_ij.

The benchmark uses the additive reversible projection ``(J + J.T) / 2`` for
every method.  The lumped transition matrix is ``P_ab = F_ab / mu_a``.  Its
second algebraic eigenvalue is evaluated through the symmetric matrix
``diag(mu)^(-1/2) F diag(mu)^(-1/2)``.  This gives a real, common-axis score
even when an input matrix has small detailed-balance residuals.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy import sparse


@dataclass(frozen=True, slots=True)
class Tau2Score:
    """Coarse slow-mode statistics for one partition."""

    lambda2: float
    tau2_lag_steps: float
    spectral_gap: float
    cluster_populations: NDArray[np.float64]
    coarse_transition: NDArray[np.float64]


def _validated_labels(
    labels: NDArray[np.integer] | list[int],
    n_states: int,
    n_clusters: int,
) -> NDArray[np.int64]:
    values = np.asarray(labels, dtype=np.int64).reshape(-1)
    if values.shape != (n_states,):
        raise ValueError(f"labels must have shape ({n_states},); received {values.shape}")
    if np.any(values < 0) or np.any(values >= n_clusters):
        raise ValueError(f"labels must be integers in [0, {n_clusters})")
    counts = np.bincount(values, minlength=n_clusters)
    if np.any(counts == 0):
        raise ValueError("every coarse cluster must contain at least one state")
    return values


def reversible_stationary_flux(
    transition: sparse.spmatrix,
    stationary: NDArray[np.floating],
) -> sparse.csr_matrix:
    """Return the common additive-reversible stationary flux."""

    matrix = sparse.csr_matrix(transition, dtype=np.float64)
    populations = np.asarray(stationary, dtype=np.float64).reshape(-1)
    if matrix.shape != (populations.size, populations.size):
        raise ValueError("transition and stationary shapes do not match")
    flux = matrix.multiply(populations[:, None]).tocsr()
    reversible = ((flux + flux.T) * 0.5).tocsr()
    reversible.eliminate_zeros()
    if np.any(np.asarray(reversible.sum(axis=1)).reshape(-1) <= 0.0):
        raise ValueError("stationary flux contains a state with zero mass")
    return reversible


def reversible_transition_matrix(
    transition: sparse.spmatrix,
    stationary: NDArray[np.floating],
) -> tuple[sparse.csr_matrix, NDArray[np.float64]]:
    """Return the row-stochastic operator induced by reversible stationary flux.

    This is the microstate operator used by methods that require a reversible
    transition matrix, such as PCCA+.  Returning its effective stationary
    distribution alongside it prevents small input stationarity residuals from
    leaking into the eigendecomposition.
    """

    flux = reversible_stationary_flux(transition, stationary)
    populations = np.asarray(flux.sum(axis=1), dtype=np.float64).reshape(-1)
    reversible_transition = (sparse.diags(1.0 / populations, format="csr") @ flux).tocsr()
    effective_stationary = populations / populations.sum()
    return reversible_transition, effective_stationary


def coarse_flux_from_labels(
    flux: sparse.spmatrix,
    labels: NDArray[np.integer] | list[int],
    n_clusters: int,
) -> NDArray[np.float64]:
    """Aggregate a sparse microstate flux into a dense coarse flux."""

    matrix = sparse.coo_matrix(flux, dtype=np.float64)
    values = _validated_labels(labels, matrix.shape[0], n_clusters)
    flat = values[matrix.row] * n_clusters + values[matrix.col]
    coarse = np.bincount(
        flat,
        weights=matrix.data,
        minlength=n_clusters * n_clusters,
    ).reshape(n_clusters, n_clusters)
    return 0.5 * (coarse + coarse.T)


def score_coarse_flux(
    coarse_flux: NDArray[np.floating],
    *,
    eigenvalue_tolerance: float = 1e-12,
) -> Tau2Score:
    """Evaluate lambda2 and its implied timescale from a reversible coarse flux."""

    flux = np.asarray(coarse_flux, dtype=np.float64)
    if flux.ndim != 2 or flux.shape[0] != flux.shape[1] or flux.shape[0] < 2:
        raise ValueError("coarse_flux must be a square matrix with size at least two")
    flux = 0.5 * (flux + flux.T)
    populations = flux.sum(axis=1)
    if np.any(populations <= 0.0):
        raise ValueError("all coarse clusters must have positive stationary mass")

    inverse_root = 1.0 / np.sqrt(populations)
    symmetric_transition = inverse_root[:, None] * flux * inverse_root[None, :]
    symmetric_transition = 0.5 * (symmetric_transition + symmetric_transition.T)
    eigenvalues = np.linalg.eigvalsh(symmetric_transition)
    lambda2 = float(np.clip(eigenvalues[-2], -1.0, 1.0))
    spectral_gap = float(max(0.0, 1.0 - lambda2))
    if lambda2 >= 1.0 - eigenvalue_tolerance:
        tau2 = float("inf")
    elif lambda2 > 0.0:
        tau2 = float(-1.0 / np.log(lambda2))
    else:
        tau2 = float("nan")
    transition = flux / populations[:, None]
    return Tau2Score(
        lambda2=lambda2,
        tau2_lag_steps=tau2,
        spectral_gap=spectral_gap,
        cluster_populations=populations,
        coarse_transition=transition,
    )


def score_partition(
    transition: sparse.spmatrix,
    stationary: NDArray[np.floating],
    labels: NDArray[np.integer] | list[int],
    n_clusters: int,
) -> Tau2Score:
    """Score one assignment on the benchmark's shared reversible Tau2 axis."""

    flux = reversible_stationary_flux(transition, stationary)
    coarse = coarse_flux_from_labels(flux, labels, n_clusters)
    return score_coarse_flux(coarse)


class IncrementalTau2Scorer:
    """Exact coarse-flux updates for single-state Tau2 moves."""

    def __init__(
        self,
        transition: sparse.spmatrix,
        stationary: NDArray[np.floating],
        labels: NDArray[np.integer] | list[int],
        n_clusters: int,
    ) -> None:
        self.n_clusters = int(n_clusters)
        self.flux = reversible_stationary_flux(transition, stationary)
        self.flux_csc = self.flux.tocsc()
        self.labels = _validated_labels(
            labels,
            self.flux.shape[0],
            self.n_clusters,
        ).copy()
        self.counts = np.bincount(
            self.labels,
            minlength=self.n_clusters,
        ).astype(np.int64)
        self.state_masses = np.asarray(self.flux.sum(axis=1)).reshape(-1)
        self.coarse_flux = coarse_flux_from_labels(
            self.flux,
            self.labels,
            self.n_clusters,
        )
        self.score = score_coarse_flux(self.coarse_flux)

    def _state_profiles(
        self,
        state: int,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], float]:
        row_start, row_end = self.flux.indptr[state : state + 2]
        row_indices = self.flux.indices[row_start:row_end]
        row_data = self.flux.data[row_start:row_end]
        outgoing = np.bincount(
            self.labels[row_indices],
            weights=row_data,
            minlength=self.n_clusters,
        ).astype(np.float64)

        col_start, col_end = self.flux_csc.indptr[state : state + 2]
        col_indices = self.flux_csc.indices[col_start:col_end]
        col_data = self.flux_csc.data[col_start:col_end]
        incoming = np.bincount(
            self.labels[col_indices],
            weights=col_data,
            minlength=self.n_clusters,
        ).astype(np.float64)
        self_flux = float(self.flux[state, state])
        return outgoing, incoming, self_flux

    def candidate_move(
        self,
        state: int,
        destination: int,
    ) -> tuple[NDArray[np.float64], Tau2Score]:
        """Evaluate one move without mutating the current assignment."""

        source = int(self.labels[state])
        if destination == source:
            return self.coarse_flux.copy(), self.score
        if not 0 <= destination < self.n_clusters:
            raise ValueError("destination is outside the cluster range")
        if self.counts[source] <= 1:
            raise ValueError("move would empty its source cluster")

        outgoing, incoming, self_flux = self._state_profiles(state)
        outgoing[source] -= self_flux
        incoming[source] -= self_flux
        candidate = self.coarse_flux.copy()
        candidate[source, :] -= outgoing
        candidate[destination, :] += outgoing
        candidate[:, source] -= incoming
        candidate[:, destination] += incoming
        candidate[source, source] -= self_flux
        candidate[destination, destination] += self_flux
        candidate = 0.5 * (candidate + candidate.T)
        candidate[np.abs(candidate) < 1e-15] = 0.0
        return candidate, score_coarse_flux(candidate)

    def apply_move(
        self,
        state: int,
        destination: int,
        candidate_flux: NDArray[np.floating] | None = None,
        candidate_score: Tau2Score | None = None,
    ) -> Tau2Score:
        """Apply a previously evaluated move and return the new exact score."""

        source = int(self.labels[state])
        if destination == source:
            return self.score
        if candidate_flux is None or candidate_score is None:
            candidate_flux, candidate_score = self.candidate_move(state, destination)
        self.labels[state] = destination
        self.counts[source] -= 1
        self.counts[destination] += 1
        self.coarse_flux = np.asarray(candidate_flux, dtype=np.float64)
        self.score = candidate_score
        return self.score
