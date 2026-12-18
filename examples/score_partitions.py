"""Score the best partitions of the four proteins.

Prints the Kemeny score K (lower is better) of the best Kemeny partition and the slowest
relaxation time tau2 (higher is better) of the best tau2 partition, both in units of the
MSM lag time. HP35 builds a dense 4,000 x 4,000 MFPT matrix and takes the longest.
"""

from paper import SYSTEMS, best_partition, load_network

from kemenyflow.objectives import compute_dense_mfpt, score_partition
from kemenyflow.tau2 import score_partition as tau2_score

print(f"{'system':<14}{'states':>7}{'m':>4}{'K':>16}{'tau2':>12}")
for name, info in SYSTEMS.items():
    network = load_network(name)
    m = info["n_clusters"]
    mfpt = compute_dense_mfpt(network.transition, network.stationary)
    k = score_partition(best_partition(name, "kemeny"), mfpt, network.stationary, m)
    tau2 = tau2_score(network.transition, network.stationary, best_partition(name, "tau2"), m)
    print(f"{name:<14}{network.n_states:>7}{m:>4}{k:>16.4f}{tau2.tau2_lag_steps:>12.4f}")
