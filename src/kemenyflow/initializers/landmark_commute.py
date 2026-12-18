"""Scalable MFPT-to-landmark initialization for reversible kinetic graphs."""

from __future__ import annotations

import inspect

import numpy as np
from numpy.typing import NDArray
from scipy import sparse
from scipy.sparse.linalg import cg

from ..exceptions import SolverConvergenceError
from ..network import KineticNetwork
from ._clustering import kmeans_multistart, standardize_columns
from .base import InitializationResult


def choose_landmarks(
    stationary: NDArray[np.float64],
    n_landmarks: int,
    random_state: int,
) -> NDArray[np.int64]:
    """Choose high-mass anchors plus seeded random coverage nodes."""

    rng = np.random.default_rng(random_state)
    n_states = stationary.size
    count = min(int(n_landmarks), n_states)
    n_high_mass = count // 3
    high_mass = np.argsort(-stationary)[:n_high_mass]
    pool = np.setdiff1d(np.arange(n_states), high_mass, assume_unique=False)
    random_nodes = rng.choice(pool, size=count - n_high_mass, replace=False)
    return np.concatenate((high_mass, random_nodes)).astype(np.int64)


def _cg_solve(
    operator: sparse.csr_matrix,
    rhs: NDArray[np.float64],
    *,
    tolerance: float,
    use_amg: bool,
) -> NDArray[np.float64]:
    preconditioner = None
    if use_amg:
        try:
            import pyamg
        except ImportError:
            pyamg = None
        if pyamg is not None:
            hierarchy = pyamg.smoothed_aggregation_solver(operator, max_coarse=800)
            preconditioner = hierarchy.aspreconditioner()

    kwargs = {"maxiter": 8_000, "M": preconditioner}
    if "rtol" in inspect.signature(cg).parameters:
        kwargs.update({"rtol": tolerance, "atol": tolerance})
    else:  # SciPy < 1.12
        kwargs["tol"] = tolerance
    solution, info = cg(operator, rhs, **kwargs)
    if info != 0:
        reason = "iteration limit reached" if info > 0 else "illegal solver input"
        raise SolverConvergenceError(f"landmark MFPT CG failed: {reason} (info={info})")
    return np.asarray(solution, dtype=np.float64)


def mfpt_to_landmark(
    network: KineticNetwork,
    landmark: int,
    *,
    tolerance: float = 1e-8,
    use_amg: bool = True,
) -> NDArray[np.float64]:
    """Return MFPT from every state to one absorbing landmark."""

    n_states = network.n_states
    retained = np.concatenate((np.arange(landmark), np.arange(landmark + 1, n_states)))
    reduced = network.transition[retained][:, retained]
    sqrt_pi = np.sqrt(network.stationary[retained])
    symmetric = sparse.diags(sqrt_pi) @ reduced @ sparse.diags(1.0 / sqrt_pi)
    symmetric = (0.5 * (symmetric + symmetric.T)).tocsr()
    operator = (sparse.eye(retained.size, format="csr") - symmetric).tocsr()
    transformed = _cg_solve(operator, sqrt_pi, tolerance=tolerance, use_amg=use_amg)
    result = np.zeros(n_states, dtype=np.float64)
    result[retained] = transformed / sqrt_pi
    if np.any(result < -10 * tolerance) or not np.isfinite(result).all():
        raise SolverConvergenceError("landmark MFPT solution contains invalid values")
    result[result < 0] = 0.0
    return result


def landmark_commute_initialize(
    network: KineticNetwork,
    n_clusters: int,
    *,
    n_landmarks: int = 100,
    random_state: int = 0,
    tolerance: float = 1e-8,
    use_amg: bool = True,
    require_reversible: bool = True,
) -> InitializationResult:
    """Cluster the standardized MFPT-to-landmark embedding with k-means."""

    residual = network.reversibility_residual
    if require_reversible and residual > 1e-8:
        raise ValueError(
            "landmark_commute requires a reversible transition matrix; "
            f"detailed-balance residual is {residual:.3e}"
        )
    landmarks = choose_landmarks(network.stationary, n_landmarks, random_state)
    embedding = np.column_stack(
        [
            mfpt_to_landmark(network, int(node), tolerance=tolerance, use_amg=use_amg)
            for node in landmarks
        ]
    )
    transformed = standardize_columns(np.log1p(embedding))
    labels = kmeans_multistart(
        transformed,
        n_clusters,
        random_state=random_state,
        n_init=10,
    )
    return InitializationResult(
        labels=np.asarray(labels, dtype=np.int64),
        method="landmark_commute",
        metadata={
            "n_landmarks": int(landmarks.size),
            "landmarks": landmarks.tolist(),
            "embedding_shape": list(embedding.shape),
            "reversibility_residual": residual,
            "used_amg_if_available": bool(use_amg),
        },
    )
