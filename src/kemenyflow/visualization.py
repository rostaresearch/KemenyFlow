"""Optional plotting helpers for clustering results and kinetic networks."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import sparse

from .network import KineticNetwork
from .result import ClusteringResult

# ColorBrewer Set1/Paired colors, reordered so the most distinct hues appear
# first and yellow remains reserved for changed-assignment highlights.
_CLUSTER_COLORS = (
    "#377eb8",
    "#e41a1c",
    "#4daf4a",
    "#984ea3",
    "#ff7f00",
    "#a65628",
    "#f781bf",
    "#999999",
    "#a6cee3",
    "#b2df8a",
    "#fb9a99",
    "#cab2d6",
)


def plot_optimization_history(
    result: ClusteringResult,
    *,
    ax: Any | None = None,
) -> tuple[Any, Any]:
    """Plot the exact accepted score after every optimization step."""

    import matplotlib.pyplot as plt

    if ax is None:
        figure, ax = plt.subplots(figsize=(7.2, 3.2), constrained_layout=True)
    else:
        figure = ax.figure
    history = np.asarray(result.score_history, dtype=np.float64)
    steps = np.arange(history.size)
    ax.plot(steps, history, color="#176b87", linewidth=1.7)
    ax.scatter(steps, history, color="#d1495b", edgecolor="white", linewidth=0.4, s=24, zorder=3)
    ax.set(
        xlabel="Accepted optimization step",
        ylabel="Differential Kemeny score",
        title="Optimization history (lower is better)",
    )
    ax.grid(True, color="#d9dedb", linewidth=0.7, alpha=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    return figure, ax


def _stationary_flux(network: KineticNetwork) -> sparse.csr_matrix:
    directed_flux = sparse.diags(network.stationary) @ network.transition
    undirected_flux = (directed_flux + directed_flux.T).tocsr()
    undirected_flux.setdiag(0.0)
    undirected_flux.eliminate_zeros()
    return undirected_flux


def _force_directed_positions(
    graph_weights: sparse.csr_matrix,
    *,
    iterations: int,
    random_state: int,
) -> NDArray[np.float64]:
    try:
        import networkx as nx
    except ImportError as error:
        raise ImportError(
            "Force-directed layouts require NetworkX; install `kemenyflow[notebooks]` "
            "or pass an explicit positions array"
        ) from error

    graph = nx.from_scipy_sparse_array(graph_weights, create_using=nx.Graph)
    options: dict[str, Any] = {
        "iterations": iterations,
        "seed": random_state,
        "weight": "weight",
    }
    if graph.number_of_nodes() >= 500:
        options.update(method="energy", gravity=1.0)
    layout = nx.spring_layout(graph, **options)
    return np.asarray([layout[node] for node in range(graph_weights.shape[0])], dtype=np.float64)


def _display_edges(
    graph_weights: sparse.csr_matrix,
    *,
    max_edges: int,
) -> tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.float64]]:
    upper = sparse.triu(graph_weights, k=1, format="coo")
    if upper.nnz <= max_edges:
        return upper.row, upper.col, upper.data
    selected = np.argpartition(upper.data, -max_edges)[-max_edges:]
    return upper.row[selected], upper.col[selected], upper.data[selected]


def plot_assignment_comparison(
    network: KineticNetwork,
    initial_labels: ArrayLike,
    final_labels: ArrayLike,
    *,
    positions: ArrayLike | None = None,
    max_edges: int = 25_000,
    layout_iterations: int = 15,
    random_state: int = 0,
    titles: tuple[str, str] = ("Initializer assignment", "Final optimized assignment"),
    highlight_changes: bool = True,
    change_color: str = "#ffe45c",
    change_size_scale: float = 4.0,
    change_min_size: float = 28.0,
) -> tuple[Any, NDArray[np.object_], NDArray[np.float64]]:
    """Draw initial and final assignments on one shared network layout.

    When ``positions`` is omitted, a deterministic force-directed layout is
    computed from stationary transition flux. Only the strongest ``max_edges``
    are drawn for legibility; every state remains visible and colored by label.
    ``titles`` names the left and right panels. Cluster labels use a discrete,
    ColorBrewer-inspired qualitative palette. When ``highlight_changes`` is
    enabled, states with different labels between panels receive a yellow halo.
    ``change_size_scale`` and ``change_min_size`` control halo area for unusually
    large or dense networks without changing which states are highlighted.
    """

    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    from matplotlib.colors import BoundaryNorm, ListedColormap

    initial = np.asarray(initial_labels, dtype=np.int64).reshape(-1)
    final = np.asarray(final_labels, dtype=np.int64).reshape(-1)
    expected = (network.n_states,)
    if initial.shape != expected or final.shape != expected:
        raise ValueError(f"label arrays must both have shape {expected}")
    if max_edges < 1:
        raise ValueError("max_edges must be positive")
    if layout_iterations < 1:
        raise ValueError("layout_iterations must be positive")
    if len(titles) != 2:
        raise ValueError("titles must contain exactly two strings")
    if change_size_scale <= 0.0 or change_min_size <= 0.0:
        raise ValueError("change halo sizes must be positive")

    graph_weights = _stationary_flux(network)
    if positions is None:
        coordinates = _force_directed_positions(
            graph_weights,
            iterations=layout_iterations,
            random_state=random_state,
        )
    else:
        coordinates = np.asarray(positions, dtype=np.float64)
        if coordinates.shape != (network.n_states, 2):
            raise ValueError(f"positions must have shape ({network.n_states}, 2)")
        if not np.isfinite(coordinates).all():
            raise ValueError("positions contains NaN or infinite values")

    rows, columns, weights = _display_edges(graph_weights, max_edges=max_edges)
    segments = np.stack((coordinates[rows], coordinates[columns]), axis=1)
    if weights.size:
        scaled_weights = weights / weights.max()
        widths = 0.15 + 0.65 * np.sqrt(scaled_weights)
    else:
        widths = np.empty(0, dtype=np.float64)

    n_clusters = int(max(initial.max(initial=0), final.max(initial=0)) + 1)
    if n_clusters <= len(_CLUSTER_COLORS):
        colors = _CLUSTER_COLORS[:n_clusters]
    else:
        colors = tuple(plt.get_cmap("tab20", n_clusters)(np.arange(n_clusters)))
    color_map = ListedColormap(colors, name="kemenyflow_clusters")
    color_norm = BoundaryNorm(np.arange(-0.5, n_clusters + 0.5), n_clusters)
    node_size = float(np.clip(12_000 / network.n_states, 4.0, 34.0))
    changed_nodes = np.flatnonzero(initial != final)
    halo_size = max(change_min_size, change_size_scale * node_size)
    figure, axes = plt.subplots(1, 2, figsize=(12.0, 5.2), constrained_layout=True)
    scatter = None
    for ax, labels, title in zip(
        axes,
        (initial, final),
        titles,
        strict=True,
    ):
        ax.add_collection(
            LineCollection(segments, colors="#87908c", linewidths=widths, alpha=0.24, zorder=1)
        )
        if highlight_changes and changed_nodes.size:
            ax.scatter(
                coordinates[changed_nodes, 0],
                coordinates[changed_nodes, 1],
                color=change_color,
                s=halo_size,
                edgecolors="#7a5d00",
                linewidths=0.65,
                alpha=1.0,
                zorder=2,
                label=f"Changed assignment ({changed_nodes.size})",
            )
        scatter = ax.scatter(
            coordinates[:, 0],
            coordinates[:, 1],
            c=labels,
            cmap=color_map,
            norm=color_norm,
            s=node_size,
            edgecolors="white",
            linewidths=0.3,
            alpha=0.96,
            zorder=3,
        )
        ax.set_title(title)
        ax.set_aspect("equal", adjustable="datalim")
        ax.axis("off")
    figure.colorbar(
        scatter,
        ax=axes,
        ticks=np.arange(n_clusters),
        shrink=0.72,
        pad=0.02,
        label="Cluster label",
    )
    if highlight_changes and changed_nodes.size:
        handles, labels = axes[0].get_legend_handles_labels()
        figure.legend(
            handles,
            labels,
            loc="lower left",
            bbox_to_anchor=(0.015, 0.015),
            frameon=False,
            fontsize=9,
            markerscale=0.8,
        )
    return figure, axes, coordinates
