"""Sparse pipeline with independently verified retained checkpoints.

AMG uses estimated move scores; this is not an exact one-flip optimality claim.
Only independently scored improvements are retained between verification points.
"""

import time

import numpy as np

from ..initializers import landmark_commute_initialize, spectral_initialize
from ..objectives.fundamental import FundamentalSolver, SparseIncrementalKemenyScorer
from ..result import ClusteringResult, StageRecord
from .greedy import GreedyResult


def sparse_descent(labels, solver, diagonal, config):
    scorer = SparseIncrementalKemenyScorer(solver, config.n_clusters, diagonal)
    scorer.initialize(labels)
    retained, best = scorer.labels.copy(), solver.score(scorer.labels)
    history = [best]
    moves = 0
    exact = config.backend == "sparse_lu" or config.sparse.exact_diagonal
    threshold = (
        config.improvement_tolerance
        if exact
        else max(config.improvement_tolerance, config.sparse.minimum_improvement)
    )
    stopped = False
    for step in range(config.greedy_max_moves):
        delta = scorer.delta_table(preserve_nonempty=True)
        flat = int(np.argmin(delta))
        if delta.flat[flat] >= -threshold:
            stopped = True
            break
        node, destination = np.unravel_index(flat, delta.shape)
        scorer.apply_move(node, destination)
        moves += 1
        if moves % config.sparse.verify_every == 0:
            score = solver.score(scorer.labels)
            if score < best - config.improvement_tolerance:
                retained, best = scorer.labels.copy(), score
                history.append(best)
    score = solver.score(scorer.labels)
    if score < best - config.improvement_tolerance:
        retained, best = scorer.labels.copy(), score
        history.append(best)
    # Numerical solver errors cannot turn an approximate search into a guarantee.
    converged = exact and stopped and np.array_equal(retained, scorer.labels)
    return GreedyResult(retained, best, moves, tuple(history), converged)


def fit_sparse(network, config, *, escape_model=None):
    start = time.perf_counter()
    solver = FundamentalSolver(
        network,
        backend=config.backend,
        tolerance=config.solver_tolerance,
        maxiter=config.sparse.max_solver_iterations,
        cache_columns=config.sparse.cache_columns,
    )
    diagonal = solver.diagonal(
        exact=config.sparse.exact_diagonal,
        probes=config.sparse.diagonal_probes,
        seed=config.random_state,
        deflate=config.sparse.deflation_modes,
    )
    setup = time.perf_counter() - start
    init_start = time.perf_counter()
    if config.initializer == "landmark_commute":
        initialized = landmark_commute_initialize(
            network,
            config.n_clusters,
            n_landmarks=config.n_landmarks,
            random_state=config.random_state,
            tolerance=config.solver_tolerance,
            require_reversible=config.require_reversible_landmark,
        )
    else:
        initialized = spectral_initialize(
            network, config.n_clusters, random_state=config.random_state
        )
    initial_score = solver.score(initialized.labels)
    init_time = time.perf_counter() - init_start
    greedy_start = time.perf_counter()
    result = sparse_descent(initialized.labels, solver, diagonal, config)
    greedy_time = time.perf_counter() - greedy_start
    stages = [
        StageRecord("initialization", initial_score, init_time, {"method": initialized.method}),
        StageRecord(
            "sparse_greedy",
            result.score,
            greedy_time,
            {
                "attempted_moves": result.n_moves,
                "converged": result.converged,
                "estimated_move_scores": config.backend == "sparse_amg"
                and not config.sparse.exact_diagonal,
            },
        ),
    ]
    history = list(result.score_history)
    escape_time = 0.0
    if config.escape.enabled:
        if escape_model is None:
            raise ValueError("escape.enabled=True requires an escape_model")
        rng = np.random.default_rng(config.random_state)
        escape_start = time.perf_counter()
        for _ in range(config.escape.n_outer):
            incumbent = result
            for _ in range(config.escape.n_attempts):
                proposal = escape_model.propose(
                    result.labels,
                    noise_scale=config.escape.noise_scale,
                    n_steps=config.escape.flow_steps,
                    rng=rng,
                )
                if np.unique(proposal).size != config.n_clusters:
                    continue
                candidate = sparse_descent(proposal, solver, diagonal, config)
                if candidate.score < incumbent.score - config.improvement_tolerance:
                    incumbent = candidate
            if incumbent.score >= result.score - config.improvement_tolerance:
                break
            result = incumbent
            history.append(result.score)
        escape_time = time.perf_counter() - escape_start
        stages.append(
            StageRecord("learned_escape", result.score, escape_time, {"objective_verified": True})
        )
    return ClusteringResult(
        labels=result.labels,
        initial_labels=initialized.labels,
        score=result.score,
        score_kind="relative_sparse_diff_kemeny",
        initial_score=initial_score,
        score_history=tuple(history),
        n_clusters=config.n_clusters,
        random_state=config.random_state,
        stages=tuple(stages),
        timings={
            "solver_setup": setup,
            "initialization": init_time,
            "greedy": greedy_time,
            "escape": escape_time,
            "total": time.perf_counter() - start,
        },
        config=config.to_dict(),
        metadata={
            "network": network.name,
            "backend": config.backend,
            "n_states": network.n_states,
            "n_edges": network.n_edges,
            "n_solves": solver.n_solves,
            "score_scope": "relative within the same network",
        },
    )
