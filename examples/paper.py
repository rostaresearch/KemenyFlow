"""Load the four protein MSMs, models and best partitions shipped with this repository."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy import sparse

from kemenyflow import EscapeConfig, KemenyFlowConfig, KineticNetwork

ROOT = Path(__file__).resolve().parents[1]
SYSTEMS = json.loads((ROOT / "data" / "systems.json").read_text(encoding="utf-8"))


def load_network(name: str) -> KineticNetwork:
    folder = ROOT / "data" / name
    return KineticNetwork.from_transition(
        sparse.load_npz(folder / "transition.npz"),
        stationary=np.load(folder / "stationary.npy"),
        name=name,
    )


def best_partition(name: str, objective: str) -> np.ndarray:
    """objective is "kemeny" (lowest Kemeny score) or "tau2" (longest slowest relaxation time)."""
    return np.load(ROOT / "partitions" / objective / f"{name}.npy")


def kemenyflow_config(name: str, seed: int) -> KemenyFlowConfig:
    s = SYSTEMS[name]["kemenyflow"]
    return KemenyFlowConfig(
        n_clusters=SYSTEMS[name]["n_clusters"],
        initializer=s["initializer"],
        n_landmarks=s["n_landmarks"],
        greedy_max_moves=s["greedy_max_moves"],
        max_dense_memory_bytes=s["max_dense_memory_bytes"],
        solver_tolerance=s["solver_tolerance"],
        random_state=seed,
        escape=EscapeConfig(
            enabled=True,
            noise_scale=s["noise_scale"],
            n_attempts=s["n_attempts"],
            n_outer=s["n_outer"],
            flow_steps=s["flow_steps"],
        ),
    )


def kemeny_escape_model(name: str):
    """The trained GraphSAGE flow model on the microstate graph it was trained with."""
    from kemenyflow.models.historical import load_historical_graphsage_checkpoint

    graph = sparse.load_npz(ROOT / "data" / name / "escape_graph.npz").astype(np.float32)
    model, _ = load_historical_graphsage_checkpoint(
        ROOT / "models" / "kemeny" / f"{name}.pt",
        graph,
        feature_random_state=SYSTEMS[name]["kemenyflow"]["feature_random_state"],
    )
    return model


def tau2flow_config(name: str):
    from kemenyflow.tau2 import Tau2EscapeSearchConfig, Tau2FlowConfig

    s = SYSTEMS[name]["tau2flow"]
    base = Tau2FlowConfig(
        initializer=s["initializer"],
        n_landmarks=s["n_landmarks"],
        max_sweeps=s["max_sweeps"],
        max_moves=s["max_moves"],
        min_cluster_population=s["min_cluster_population"],
    )
    search = Tau2EscapeSearchConfig(
        noise_scale=s["noise_scale"],
        flow_steps=s["flow_steps"],
        n_attempts=s["n_attempts"],
        n_outer=s["n_outer"],
        proposals_to_polish=s["proposals_to_polish"],
        greedy_max_sweeps=base.max_sweeps,
        greedy_max_moves=base.max_moves,
        improvement_tolerance=base.improvement_tolerance,
        min_cluster_population=base.min_cluster_population,
    )
    return replace(base, search=search)
