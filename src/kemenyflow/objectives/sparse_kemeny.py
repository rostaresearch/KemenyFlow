"""Sparse relative Kemeny scoring without an all-pairs MFPT matrix."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike
from scipy import sparse
from scipy.sparse.linalg import splu


def score_relative_grounded(
    transition: sparse.spmatrix,
    stationary: ArrayLike,
    labels: ArrayLike,
) -> float:
    """Score a partition with one grounded sparse LU factorization.

    The returned `E_rel` omits the graph-dependent constant `trace(Z)`. It is
    suitable for comparing partitions of the same transition network.
    """

    matrix = sparse.csr_matrix(transition, dtype=np.float64)
    pi = np.asarray(stationary, dtype=np.float64).reshape(-1)
    values = np.asarray(labels, dtype=np.int64).reshape(-1)
    if values.shape != (matrix.shape[0],):
        raise ValueError("labels and transition dimensions differ")

    grounded = (sparse.eye(matrix.shape[0], format="csr") - matrix).tolil()
    grounded.rows[0] = [0]
    grounded.data[0] = [1.0]
    factor = splu(grounded.tocsc())

    term = 0.0
    nonempty = 0
    for cluster in np.unique(values):
        mask = (values == cluster).astype(np.float64)
        mass = float(pi @ mask)
        if mass <= 1e-15:
            continue
        rhs = mask - mass
        rhs[0] = 0.0
        grounded_solution = factor.solve(rhs)
        constant = mass - float(pi @ grounded_solution)
        cluster_term = float((pi * mask) @ grounded_solution) + constant * mass
        term += cluster_term / mass
        nonempty += 1
    return float(nonempty - term)
