"""Exact dense MFPT construction and incremental Kemeny scoring.

The objective decomposes over clusters K as

    E(z) = sum_K H_K / pi_K
    H_K = sum_{i,j in K} pi_i pi_j MFPT[i,j].

The incremental scorer maintains the sufficient statistics needed to evaluate
every one-node relabeling in O(n * m), then applies the selected move in O(n).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import sparse

from ..exceptions import MemoryBudgetError

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]


def estimate_dense_mfpt_working_bytes(n_states: int) -> int:
    """Conservative working-set estimate for dense MFPT construction."""

    # Dense T, fundamental matrix, output MFPT, and one solver workspace.
    return int(4 * n_states * n_states * np.dtype(np.float64).itemsize)


def compute_dense_mfpt(
    transition: ArrayLike | sparse.spmatrix,
    stationary: ArrayLike,
    *,
    max_memory_bytes: int | None = None,
) -> FloatArray:
    """Compute the discrete-time MFPT matrix from the fundamental matrix.

    The diagonal convention matches the historical repository implementation:
    MFPT[i, i] is the mean recurrence time 1 / pi[i], not zero.
    """

    n_states = int(transition.shape[0])
    estimate = estimate_dense_mfpt_working_bytes(n_states)
    if max_memory_bytes is not None and estimate > max_memory_bytes:
        raise MemoryBudgetError(
            "dense MFPT construction is estimated to require "
            f"{estimate / 1024**3:.2f} GiB, above the configured "
            f"{max_memory_bytes / 1024**3:.2f} GiB budget"
        )

    matrix = (
        sparse.csr_matrix(transition, dtype=np.float64).toarray()
        if sparse.issparse(transition)
        else np.asarray(transition, dtype=np.float64)
    )
    pi = np.asarray(stationary, dtype=np.float64).reshape(-1)
    fundamental = np.linalg.solve(
        np.eye(n_states, dtype=np.float64) - matrix + np.ones((n_states, 1)) @ pi[None, :],
        np.eye(n_states, dtype=np.float64),
    )
    mfpt = (np.diag(fundamental)[None, :] - fundamental + np.eye(n_states)) / pi[None, :]
    return np.asarray(mfpt, dtype=np.float64)


def validate_labels(labels: ArrayLike, n_states: int, n_clusters: int) -> IntArray:
    values = np.asarray(labels, dtype=np.int64).reshape(-1)
    if values.shape != (n_states,):
        raise ValueError(f"labels must have shape ({n_states},); received {values.shape}")
    if values.size and (int(values.min()) < 0 or int(values.max()) >= n_clusters):
        raise ValueError(f"labels must be integers in [0, {n_clusters})")
    return values


def score_partition(
    labels: ArrayLike,
    mfpt: ArrayLike,
    stationary: ArrayLike,
    n_clusters: int,
) -> float:
    """Return the exact dense differential Kemeny score for one partition."""

    matrix = np.asarray(mfpt, dtype=np.float64)
    pi = np.asarray(stationary, dtype=np.float64).reshape(-1)
    values = validate_labels(labels, matrix.shape[0], n_clusters)
    assignment = np.zeros((matrix.shape[0], n_clusters), dtype=np.float64)
    assignment[np.arange(matrix.shape[0]), values] = pi
    out = matrix @ assignment
    h = np.diag(assignment.T @ out)
    mass = np.bincount(values, weights=pi, minlength=n_clusters)
    nonempty = mass > 1e-15
    return float(np.sum(h[nonempty] / mass[nonempty]))


@dataclass(slots=True)
class IncrementalKemenyScorer:
    """Stateful exact scorer for all possible single-node moves."""

    mfpt: FloatArray
    stationary: FloatArray
    n_clusters: int
    labels: IntArray | None = None
    cluster_mass: FloatArray | None = None
    within_sum: FloatArray | None = None
    out: FloatArray | None = None
    incoming: FloatArray | None = None

    def __init__(self, mfpt: ArrayLike, stationary: ArrayLike, n_clusters: int):
        self.mfpt = np.asarray(mfpt, dtype=np.float64)
        if self.mfpt.ndim != 2 or self.mfpt.shape[0] != self.mfpt.shape[1]:
            raise ValueError("mfpt must be a square matrix")
        self.stationary = np.asarray(stationary, dtype=np.float64).reshape(-1)
        if self.stationary.shape != (self.mfpt.shape[0],):
            raise ValueError("stationary distribution and mfpt dimensions differ")
        self.n_clusters = int(n_clusters)
        self.labels = None
        self.cluster_mass = None
        self.within_sum = None
        self.out = None
        self.incoming = None

    def initialize(self, labels: ArrayLike) -> None:
        values = validate_labels(labels, self.mfpt.shape[0], self.n_clusters).copy()
        assignment = np.zeros((self.mfpt.shape[0], self.n_clusters), dtype=np.float64)
        assignment[np.arange(self.mfpt.shape[0]), values] = self.stationary
        self.labels = values
        self.out = self.mfpt @ assignment
        self.incoming = self.mfpt.T @ assignment
        self.within_sum = np.diag(assignment.T @ self.out).copy()
        self.cluster_mass = np.bincount(
            values,
            weights=self.stationary,
            minlength=self.n_clusters,
        ).astype(np.float64)

    def _require_state(self) -> tuple[IntArray, FloatArray, FloatArray, FloatArray, FloatArray]:
        if any(
            value is None
            for value in (
                self.labels,
                self.cluster_mass,
                self.within_sum,
                self.out,
                self.incoming,
            )
        ):
            raise RuntimeError("initialize(labels) must be called before scoring")
        return (
            self.labels,
            self.cluster_mass,
            self.within_sum,
            self.out,
            self.incoming,
        )

    def score(self) -> float:
        _, mass, within, _, _ = self._require_state()
        nonempty = mass > 1e-15
        return float(np.sum(within[nonempty] / mass[nonempty]))

    def _diagonal(self) -> FloatArray:
        return np.diag(self.mfpt)

    def _column(self, node: int) -> FloatArray:
        return self.mfpt[:, node]

    def _row(self, node: int) -> FloatArray:
        return self.mfpt[node, :]

    def delta_table(self, *, preserve_nonempty: bool = True) -> FloatArray:
        """Return delta-E for every `(node, destination_cluster)` move."""

        labels, mass, within, out, incoming = self._require_state()
        n_states = labels.size
        row = np.arange(n_states)
        pi = self.stationary
        diagonal = self._diagonal()

        out_old = out[row, labels]
        in_old = incoming[row, labels]
        within_old = within[labels]
        mass_old = mass[labels]

        new_within_old = within_old - pi * out_old - pi * in_old + pi**2 * diagonal
        new_mass_old = mass_old - pi
        new_within_destination = (
            within[None, :]
            + pi[:, None] * out
            + pi[:, None] * incoming
            + (pi**2 * diagonal)[:, None]
        )
        new_mass_destination = mass[None, :] + pi[:, None]

        old_contribution = np.divide(
            within,
            mass,
            out=np.zeros_like(within),
            where=mass > 1e-15,
        )
        old_source = np.divide(
            within_old,
            mass_old,
            out=np.zeros_like(within_old),
            where=mass_old > 1e-15,
        )
        new_source = np.divide(
            new_within_old,
            new_mass_old,
            out=np.zeros_like(new_within_old),
            where=new_mass_old > 1e-15,
        )
        new_destination = np.divide(
            new_within_destination,
            new_mass_destination,
            out=np.zeros_like(new_within_destination),
            where=new_mass_destination > 1e-15,
        )
        delta = (
            new_source[:, None] + new_destination - old_source[:, None] - old_contribution[None, :]
        )
        delta[row, labels] = 0.0

        if preserve_nonempty:
            counts = np.bincount(labels, minlength=self.n_clusters)
            singleton_nodes = counts[labels] == 1
            delta[singleton_nodes, :] = np.inf
            delta[row[singleton_nodes], labels[singleton_nodes]] = 0.0
        return delta

    def apply_move(self, node: int, destination: int) -> float:
        """Apply one move and return its exact objective change."""

        labels, mass, within, out, incoming = self._require_state()
        node = int(node)
        destination = int(destination)
        source = int(labels[node])
        if source == destination:
            return 0.0

        pi_node = float(self.stationary[node])
        old_source = within[source] / mass[source] if mass[source] > 1e-15 else 0.0
        old_destination = (
            within[destination] / mass[destination] if mass[destination] > 1e-15 else 0.0
        )
        diagonal = float(self._diagonal()[node])

        within[source] -= (
            pi_node * out[node, source] + pi_node * incoming[node, source] - pi_node**2 * diagonal
        )
        within[destination] += (
            pi_node * out[node, destination]
            + pi_node * incoming[node, destination]
            + pi_node**2 * diagonal
        )
        mass[source] -= pi_node
        mass[destination] += pi_node
        column, row = self._column(node), self._row(node)
        out[:, source] -= pi_node * column
        out[:, destination] += pi_node * column
        incoming[:, source] -= pi_node * row
        incoming[:, destination] += pi_node * row

        if mass[source] <= 1e-15:
            mass[source] = 0.0
            within[source] = 0.0
            out[:, source] = 0.0
            incoming[:, source] = 0.0
        labels[node] = destination

        new_source = within[source] / mass[source] if mass[source] > 1e-15 else 0.0
        new_destination = within[destination] / mass[destination]
        return float(new_source + new_destination - old_source - old_destination)
