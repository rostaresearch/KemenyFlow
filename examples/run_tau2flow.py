"""Run Tau2Flow with learned escape on one protein, as in the paper.

    python examples/run_tau2flow.py pentapeptide --seed 0
"""

import argparse

import numpy as np
from paper import ROOT, SYSTEMS, load_network, tau2flow_config

from kemenyflow.tau2 import tau2flow

parser = argparse.ArgumentParser()
parser.add_argument("system", choices=sorted(SYSTEMS))
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--out", help="save the final partition to this .npy file")
args = parser.parse_args()

result = tau2flow(
    load_network(args.system),
    SYSTEMS[args.system]["n_clusters"],
    seed=args.seed,
    checkpoint_path=ROOT / "models" / "tau2" / f"{args.system}.pt",
    config=tau2flow_config(args.system),
)
print(f"greedy ascent    tau2 = {-1.0 / np.log(result.greedy_lambda2):.4f}")
print(f"learned escape   tau2 = {result.tau2_lag_steps:.4f}  ({result.accepted_escape_rounds} accepted rounds)")
if args.out:
    np.save(args.out, result.labels)
