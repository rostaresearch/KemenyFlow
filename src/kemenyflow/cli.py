"""Command-line interface for the stable package surface."""

from __future__ import annotations

import argparse
from pathlib import Path

from .api import KemenyFlow
from .config import KemenyFlowConfig
from .io import load_transition, save_labels


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="kemenyflow")
    subparsers = parser.add_subparsers(dest="command", required=True)
    fit = subparsers.add_parser("fit", help="cluster a transition matrix")
    fit.add_argument("transition", type=Path)
    fit.add_argument("--stationary", type=Path)
    fit.add_argument("--clusters", type=int, required=True)
    fit.add_argument(
        "--initializer",
        choices=("landmark_commute", "full_commute", "spectral"),
        default="landmark_commute",
    )
    fit.add_argument("--backend", choices=("dense", "sparse_lu", "sparse_amg"), default="dense")
    fit.add_argument("--landmarks", type=int, default=100)
    fit.add_argument("--seed", type=int, default=0)
    fit.add_argument("--max-dense-gib", type=float, default=4.0)
    fit.add_argument("--output", type=Path, default=Path("kemenyflow_result"))
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "fit":
        network = load_transition(args.transition, stationary_path=args.stationary)
        config = KemenyFlowConfig(
            n_clusters=args.clusters,
            initializer=args.initializer,
            n_landmarks=args.landmarks,
            random_state=args.seed,
            backend=args.backend,
            max_dense_memory_bytes=int(args.max_dense_gib * 1024**3),
        )
        result = KemenyFlow(config).fit_predict(network)
        save_labels(args.output.with_suffix(".labels.npy"), result.labels)
        result.save_json(args.output.with_suffix(".json"))
        print(f"score={result.score:.9g}")
        print(f"labels={args.output.with_suffix('.labels.npy')}")
        print(f"result={args.output.with_suffix('.json')}")
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
