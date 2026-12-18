"""Boundary-move parallel tempering, ported from master:687a89b/kells_tempering.py.

The historical script used deterministic energy-ordered swaps, not a Metropolis
replica-exchange acceptance rule. Both rules are explicit here; historical
reproduction selects ``historical_ordered`` and makes no detailed-balance claim.
"""

from dataclasses import dataclass

import numpy as np
from scipy import sparse

from ..objectives.dense_kemeny import IncrementalKemenyScorer, score_partition, validate_labels


@dataclass(frozen=True)
class TemperingConfig:
    replicas: int = 50
    steps: int = 4000
    initial_guesses: int = 2
    swap_every: int = 10
    minimum_temperature: float = 0.001
    maximum_temperature: float = 1.0
    swap_rule: str = "historical_ordered"

    def __post_init__(self):
        if min(self.replicas, self.steps, self.initial_guesses, self.swap_every) < 1:
            raise ValueError("tempering counts must be positive")
        if not 0 < self.minimum_temperature <= self.maximum_temperature:
            raise ValueError("invalid temperature range")
        if self.swap_rule not in {"historical_ordered", "metropolis"}:
            raise ValueError("unknown replica swap rule")


def _delta(scorer, node, destination):
    labels, mass, within, out, incoming = scorer._require_state()
    source = labels[node]
    weight = scorer.stationary[node]
    diagonal = scorer._diagonal()[node]
    new_source = (
        within[source]
        - weight * (out[node, source] + incoming[node, source])
        + weight**2 * diagonal
    )
    new_destination = (
        within[destination]
        + weight * (out[node, destination] + incoming[node, destination])
        + weight**2 * diagonal
    )
    return float(
        new_source / (mass[source] - weight)
        + new_destination / (mass[destination] + weight)
        - within[source] / mass[source]
        - within[destination] / mass[destination]
    )


def parallel_tempering(
    mfpt,
    stationary,
    adjacency,
    n_clusters,
    *,
    initial_labels=None,
    random_state=0,
    config=TemperingConfig(),
):
    rng = np.random.default_rng(random_state)
    n = len(stationary)
    if not 2 <= n_clusters < n:
        raise ValueError("require 2 <= n_clusters < n_states")
    graph = sparse.csr_matrix(adjacency != 0, dtype=np.int32)
    graph.setdiag(0)
    graph.eliminate_zeros()
    # Boundary membership is defined on an undirected support graph.
    if (graph != graph.T).nnz:
        raise ValueError("tempering requires symmetric adjacency support")
    degree = np.asarray(graph.sum(axis=1)).ravel()
    starts = []
    if initial_labels is not None:
        starts.append(validate_labels(initial_labels, n, n_clusters).copy())
    while len(starts) < config.initial_guesses:
        labels = rng.integers(0, n_clusters, size=n)
        if np.unique(labels).size == n_clusters:
            starts.append(labels)
    if any(np.unique(labels).size != n_clusters for labels in starts):
        raise ValueError("all requested initial clusters must be nonempty")
    best_labels = min(starts, key=lambda z: score_partition(z, mfpt, stationary, n_clusters)).copy()
    best = score_partition(best_labels, mfpt, stationary, n_clusters)
    replicas = []
    for _ in range(config.replicas):
        scorer = IncrementalKemenyScorer(mfpt, stationary, n_clusters)
        scorer.initialize(best_labels)
        neighbors = np.column_stack(
            [graph @ (best_labels == k).astype(np.int32) for k in range(n_clusters)]
        )
        replicas.append([scorer, neighbors, np.bincount(best_labels, minlength=n_clusters), best])
    temperatures = np.linspace(
        config.minimum_temperature, config.maximum_temperature, config.replicas
    )
    history = [best]
    for step in range(1, config.steps + 1):
        for index, replica in enumerate(replicas):
            scorer, neighbors, counts, energy = replica
            labels = scorer.labels
            movable = np.flatnonzero(
                (degree - neighbors[np.arange(n), labels] > 0) & (counts[labels] > 1)
            )
            if not len(movable):
                continue
            node = int(movable[rng.integers(len(movable))])
            destinations = np.flatnonzero(neighbors[node] > 0)
            destinations = destinations[destinations != labels[node]]
            destination = int(destinations[rng.integers(len(destinations))])
            change = _delta(scorer, node, destination)
            if change < 0 or rng.random() < np.exp(-change / temperatures[index]):
                source = labels[node]
                replica[3] += scorer.apply_move(node, destination)
                adjacent = graph.indices[graph.indptr[node] : graph.indptr[node + 1]]
                neighbors[adjacent, source] -= 1
                neighbors[adjacent, destination] += 1
                counts[source] -= 1
                counts[destination] += 1
                if replica[3] < best - 1e-12:
                    best, best_labels = replica[3], scorer.labels.copy()
        if step % config.swap_every == 0:
            for index in range(config.replicas - 1):
                first, second = replicas[index][3], replicas[index + 1][3]
                if config.swap_rule == "historical_ordered":
                    accept = second < first
                else:
                    log_probability = (1 / temperatures[index] - 1 / temperatures[index + 1]) * (
                        first - second
                    )
                    accept = np.log(max(rng.random(), np.finfo(float).tiny)) < log_probability
                if accept:
                    replicas[index], replicas[index + 1] = replicas[index + 1], replicas[index]
        history.append(best)
    best = score_partition(best_labels, mfpt, stationary, n_clusters)
    history[-1] = best
    return best_labels, best, np.asarray(history)
