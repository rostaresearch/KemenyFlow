"""Run KemenyFlow with learned escape on one protein, as in the paper.

    python examples/run_kemenyflow.py pentapeptide --seed 0
"""

import argparse

import numpy as np
from paper import SYSTEMS, kemeny_escape_model, kemenyflow_config, load_network

from kemenyflow import KemenyFlow

parser = argparse.ArgumentParser()
parser.add_argument("system", choices=sorted(SYSTEMS))
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--out", help="save the final partition to this .npy file")
args = parser.parse_args()

network = load_network(args.system)
result = KemenyFlow(kemenyflow_config(args.system, args.seed)).fit_predict(
    network, escape_model=kemeny_escape_model(args.system)
)
for stage in result.stages:
    print(f"{stage.name:<16} K = {stage.score:.4f}")
if args.out:
    np.save(args.out, result.labels)
