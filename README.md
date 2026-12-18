# KemenyFlow

Code, trained models and optimal partitions for

> P. J. Buigues, A. Sehli and E. Rosta, *KemenyFlow: Exact Greedy Search and Learned Escape for Coarse-Graining Kinetic Networks*, submitted to J. Phys. Chem. B.

KemenyFlow groups the microstates of a Markov state model (MSM) into macrostates by minimizing the Kemeny score, the stationary-weighted sum of mean first-passage times within macrostates. It starts from a commute-time partition, refines it by exact greedy descent, and escapes local minima with a graph neural network trained by flow matching. A proposal is kept only if the exact score decreases. Tau2Flow applies the same search to the slowest relaxation time of the coarse model.

## Install

```bash
pip install ".[ml]"
```

The core package needs only NumPy and SciPy. The `ml` extra adds PyTorch and scikit-learn for the learned escape.

## Contents

| Folder | Contents |
|---|---|
| `src/kemenyflow/` | Commute-time starts, exact Kemeny scoring, greedy descent and learned escape |
| `src/kemenyflow/tau2/` | Slowest relaxation time objective, greedy ascent and learned escape (Tau2Flow) |
| `data/<system>/` | `transition.npz` (sparse transition matrix), `stationary.npy` and `escape_graph.npz`, the microstate graph read by the Kemeny model |
| `data/systems.json` | Number of macrostates and the search settings used in the paper for each system |
| `models/kemeny/`, `models/tau2/` | Trained escape models for the Kemeny score and for the slowest relaxation time |
| `partitions/kemeny/`, `partitions/tau2/` | Partition with the lowest Kemeny score and partition with the longest slowest relaxation time, one macrostate label per microstate |
| `examples/` | Scripts that score the partitions and run both searches |

The four systems are FiP35 (160 microstates, 6 macrostates), the pentapeptide (250, 5), NTL9 (1,199, 7) and HP35 (4,000, 10). Only the transition matrices and stationary distributions are provided, not the simulation trajectories. Please cite the original simulations when you use them (FiP35: Zenodo 10.5281/zenodo.15267362, NTL9: doi 10.1038/s41467-023-41343-1, HP35: Piana, Lindorff-Larsen and Shaw, PNAS 2012, doi 10.1073/pnas.1201811109, pentapeptide: PyEMMA example data).

## Usage

Score the optimal partitions:

```bash
python examples/score_partitions.py
```

```
system         states   m               K        tau2
fip35             160   6        171.7738     85.8992
pentapeptide      250   5        258.6657     18.0080
ntl9             1199   7       1467.3605    129.8666
hp35             4000  10       4266.8186     55.3171
```

Both quantities are in units of the MSM lag time. Lower K and longer tau2 are better.

Run KemenyFlow or Tau2Flow with the trained models:

```bash
python examples/run_kemenyflow.py pentapeptide --seed 0
python examples/run_tau2flow.py pentapeptide --seed 0
```

On your own MSM:

```python
from kemenyflow import KemenyFlow, KemenyFlowConfig

result = KemenyFlow(KemenyFlowConfig(n_clusters=5, initializer="full_commute")).fit_predict(
    transition, stationary_distribution=pi
)
print(result.score, result.labels)
```

`transition` is a row-stochastic NumPy or SciPy sparse matrix and `pi` its stationary distribution. Each trained model applies only to the network it was trained on.

## License

MIT, see `LICENSE`.
