"""Reusable sparse fundamental-matrix solves, never an all-pairs MFPT matrix.

AMG/Hutchinson construction follows master:687a89b/scalable_greedy.py.
Move algebra is shared with the dense scorer rather than copied from the
historical Krylov implementation. LU is a numerical reference; AMG requires
a reversible input and is the scalable alternative.
"""

from collections import OrderedDict

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import LinearOperator, cg, eigsh, splu

from ..exceptions import SolverConvergenceError
from .dense_kemeny import IncrementalKemenyScorer, validate_labels


class FundamentalSolver:
    def __init__(
        self, network, *, backend="sparse_lu", tolerance=1e-9, maxiter=2000, cache_columns=8
    ):
        self.network, self.backend = network, backend
        self.pi, self.n = network.stationary, network.n_states
        self.tolerance, self.maxiter = tolerance, maxiter
        self.n_solves, self.cache_columns = 0, cache_columns
        self.cache = OrderedDict()
        transition = network.transition
        if backend == "sparse_lu":
            ones = sparse.csc_matrix(np.ones((self.n, 1)))
            bordered = sparse.bmat(
                [
                    [sparse.eye(self.n) - transition, ones],
                    [sparse.csc_matrix(self.pi[None, :]), None],
                ],
                format="csc",
            )
            self.factor = splu(bordered)
        elif backend == "sparse_amg":
            if network.reversibility_residual > 1e-7:
                raise ValueError("sparse_amg requires a reversible transition network")
            import pyamg

            self.root_pi = np.sqrt(self.pi)
            symmetric = sparse.diags(self.root_pi) @ transition @ sparse.diags(1 / self.root_pi)
            self.laplacian = sparse.eye(self.n) - (symmetric + symmetric.T) * 0.5
            self.operator = LinearOperator(
                (self.n, self.n),
                dtype=np.float64,
                matvec=lambda x: self.laplacian @ x + self.root_pi * (self.root_pi @ x),
            )
            hierarchy = pyamg.smoothed_aggregation_solver(
                self.laplacian + sparse.eye(self.n) * 1e-8, B=self.root_pi[:, None]
            )
            self.preconditioner = hierarchy.aspreconditioner()
        else:
            raise ValueError(f"unsupported sparse backend: {backend}")

    def _cg(self, rhs):
        value, info = cg(
            self.operator,
            rhs,
            M=self.preconditioner,
            rtol=self.tolerance,
            atol=self.tolerance,
            maxiter=self.maxiter,
        )
        if info != 0:
            raise SolverConvergenceError(f"AMG-CG failed to converge: info={info}")
        return value

    def solve(self, rhs, *, transpose=False):
        self.n_solves += 1
        rhs = np.asarray(rhs, dtype=np.float64)
        if self.backend == "sparse_lu":
            value = self.factor.solve(np.r_[rhs, 0.0], trans="T" if transpose else "N")[: self.n]
            return value + (self.pi * rhs.sum() if transpose else np.ones(self.n) * (self.pi @ rhs))
        if transpose:
            return self.root_pi * self._cg(rhs / self.root_pi)
        return self._cg(self.root_pi * rhs) / self.root_pi

    def column(self, node, *, transpose=False):
        key = (node, transpose)
        if key not in self.cache:
            unit = np.zeros(self.n)
            unit[node] = 1
            self.cache[key] = self.solve(unit, transpose=transpose)
            if len(self.cache) > self.cache_columns:
                self.cache.popitem(last=False)
        self.cache.move_to_end(key)
        return self.cache[key]

    def diagonal(self, *, exact=False, probes=256, seed=0, deflate=0):
        if exact or self.backend == "sparse_lu":
            diagonal = np.empty(self.n)
            for node in range(self.n):
                unit = np.zeros(self.n)
                unit[node] = 1
                diagonal[node] = self.solve(unit)[node]
            return diagonal
        rng = np.random.default_rng(seed)
        diagonal = np.zeros(self.n)
        vectors = None
        if deflate:
            values, vectors = eigsh(
                self.laplacian,
                k=min(deflate, self.n - 2),
                which="SM",
                tol=self.tolerance,
                v0=rng.normal(size=self.n),
            )
            inverse = np.ones_like(values)
            np.divide(1, values, out=inverse, where=values > 1e-10)
            diagonal += (vectors * vectors) @ inverse
        estimate = np.zeros(self.n)
        for _ in range(probes):
            vector = rng.choice([-1.0, 1.0], size=self.n)
            if vectors is not None:
                vector -= vectors @ (vectors.T @ vector)
            self.n_solves += 1
            estimate += vector * self._cg(vector)
        return diagonal + estimate / probes

    def score(self, labels):
        value = 0.0
        for cluster in np.unique(labels):
            indicator = (labels == cluster).astype(float)
            mass = self.pi @ indicator
            value += (self.pi * indicator) @ self.solve(indicator) / mass
        return float(len(np.unique(labels)) - value)


class SparseIncrementalKemenyScorer(IncrementalKemenyScorer):
    """Dense scorer's move algebra backed by sparse solves and bounded caches."""

    def __init__(self, solver, n_clusters, diagonal):
        self.solver, self.diag_z = solver, diagonal
        self.stationary, self.n_clusters = solver.pi, n_clusters
        self.mfpt = None
        self.labels = self.cluster_mass = self.within_sum = self.out = self.incoming = None

    def initialize(self, labels):
        self.labels = validate_labels(labels, self.solver.n, self.n_clusters).copy()
        if len(np.unique(self.labels)) != self.n_clusters:
            raise ValueError("all requested clusters must be nonempty")
        self.cluster_mass = np.bincount(
            self.labels, weights=self.stationary, minlength=self.n_clusters
        )
        self.out = np.empty((self.solver.n, self.n_clusters))
        self.incoming = np.empty_like(self.out)
        self.within_sum = np.empty(self.n_clusters)
        for cluster in range(self.n_clusters):
            mask = (self.labels == cluster).astype(float)
            self.out[:, cluster] = self.diag_z @ mask - self.solver.solve(mask) + mask
            self.incoming[:, cluster] = (
                self.diag_z * self.cluster_mass[cluster]
                - self.solver.solve(self.stationary * mask, transpose=True)
            ) / self.stationary + mask
            self.within_sum[cluster] = (self.stationary * mask) @ self.out[:, cluster]

    def _diagonal(self):
        return 1 / self.stationary

    def _column(self, node):
        unit = np.zeros(self.solver.n)
        unit[node] = 1
        return (self.diag_z[node] - self.solver.column(node) + unit) / self.stationary[node]

    def _row(self, node):
        unit = np.zeros(self.solver.n)
        unit[node] = 1
        return (self.diag_z - self.solver.column(node, transpose=True) + unit) / self.stationary
