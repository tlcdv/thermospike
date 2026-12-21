# thermospike

[![PyPI](https://img.shields.io/pypi/v/thermospike)](https://pypi.org/project/thermospike/)
[![tests](https://github.com/tlcdv/thermospike/actions/workflows/tests.yml/badge.svg)](https://github.com/tlcdv/thermospike/actions/workflows/tests.yml)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.23959919.svg)](https://doi.org/10.5281/zenodo.23959919)

Stochastic spiking neurons that sample from Boltzmann distributions. The library counts what each sample costs in random bits, synaptic events and multiply adds.

thermospike sits between two fields. Thermodynamic and probabilistic computing use physical noise to sample (p-bits, Gibbs samplers). Neuromorphic engineering uses spikes and event driven synapses. Neural sampling theory (Buesing, Bill, Nessler and Maass, 2011) shows that a network of stochastic spiking neurons with a refractory period samples from the same Boltzmann distribution as a p-bit network. thermospike implements both and measures the difference in cost.

## Scope

thermospike is a general library. It is the neutral layer between a model description and many stochastic back ends, with one cost count. The agent of The Consciousness Research is its first serious client. The library makes no claim about consciousness.

## Status

Version 0.2.0. Dense and sparse networks in pure Python and NumPy, with graph colouring and vectorised chromatic samplers. Samplers are checked against exact enumeration up to 20 neurons and against an exact O(n) transfer-matrix solver on 1D Ising chains above 20 neurons (tested at 32 neurons). An FPGA reference design is planned and does not exist yet.

## Install

```
pip install thermospike
```

From source:

```
git clone https://github.com/tlcdv/thermospike
cd thermospike
pip install -e ".[test]"
pytest
```

## Example

```python
from thermospike import (
    ChromaticSpikingSampler,
    NumpyNoise,
    exact_chain_marginals,
    random_chain,
)

model = random_chain(32, scale=0.8, seed=0)     # 2^32 states, beyond enumeration
sampler = ChromaticSpikingSampler(model, NumpyNoise(seed=0), tau=4)
samples = sampler.sample(20000, burn_in=200)

exact = exact_chain_marginals(model)
print(abs(samples.mean(axis=0) - exact["marginals"]).max())
print(sampler.counters)                          # random bits, spikes, synaptic events, sparse & dense MACs
```

## What is in the library

| Part | Contents |
|---|---|
| `BoltzmannMachine`, `BoltzmannMachine.from_edges` | Binary neurons (0 silent, 1 active), symmetric weights, biases, CSR sparse storage |
| `graph_coloring` | Exact 2-colouring for bipartite graphs (chains, 2D grids, trees, RBMs), DSATUR fallback for general graphs |
| `PBitSampler`, `ChromaticPBitSampler` | Sequential and vectorised block-Gibbs p-bit samplers |
| `SpikingSampler`, `ChromaticSpikingSampler` | Sequential and vectorised neural sampling with refractory period `tau`. With `tau=1` it matches the p-bit sampler |
| `NumpyNoise`, `LFSRNoise` | Software noise, and a 32 bit Galois LFSR model of cheap FPGA noise, with scalar and vectorised draws |
| `Counters` | Updates, random draws, random bits, spikes, state changes, synaptic events, sparse and dense multiply adds |
| `exact_distribution`, `kl_divergence` | Exact checks by enumeration up to 20 neurons |
| `exact_chain_marginals` | Exact O(n) log-space transfer-matrix marginals, adjacent pair correlations and mean energy for 1D chains of any length |
| `effective_sample_size`, `integrated_autocorrelation_time` | Mixing diagnostics, so costs are compared per independent sample |
| `and_gate`, `max_cut`, `random_machine`, `ising_chain`, `random_chain`, `grid_machine`, `sparse_random_machine` | Dense and sparse example problems |
| `devices.JartTudVcm`, `devices.PulseMapDevice`, `devices.OperatingConditions` | Device layer (in development): an HfOx memristive cell model in NumPy and ngspice, and a fast layer fitted from ngspice pulse runs, with ambient temperature and radiation dose as parameters. See `docs/devices/README.md` |

## Cost measurements (v0.2.0)

In v0.1.0, a single 8-neuron random machine gave the hypothesis that spiking neural sampling at `tau = 4` and `tau = 8` costs more per effective sample than p-bit sampling, while a 16-bit LFSR halves random bits without losing quality.

In v0.2.0, `examples/compare_cost.py` was run across **5 random machines × 3 sampler seeds** (15 runs per sampler, 20,000 sweeps after 200 burn-in sweeps) on three topologies: dense 8-neuron machines, sparse 32-neuron 1D chains (checked against `exact_chain_marginals`, above the 20-neuron enumeration limit), and sparse 6×6 (36-neuron) 2D grids. ESS is the worst case over every neuron and the energy. Every cost is per effective sample (`sMAC`: sparse multiply adds over nonzero edges; `dMAC`: dense multiply adds).

### Dense 8-neuron machines (`scale=1.0`, 28 edges, sequential)

```
python examples/compare_cost.py --topology dense --neurons 8 --machines 5 --sweeps 20000 --seeds 0 1 2 --scale 1.0
```

| Sampler | KL mean | ESS mean (sd) | Bits/ESS | Syn ev/ESS | sMAC/ESS | dMAC/ESS |
|---|---|---|---|---|---|---|
| p-bit, NumPy (32-bit) | 0.00508 | 13622 (1164) | 378.7 | 18.63 | 82.8 | 82.8 |
| p-bit, 16-bit LFSR | 0.00536 | 13584 (1251) | 190.2 | 18.79 | 83.2 | 83.2 |
| spiking, tau 2 | 0.00581 | 9038 (611) | 397.5 | 20.10 | 86.9 | 86.9 |
| spiking, tau 4 | 0.00647 | 4751 (306) | 592.5 | 26.27 | 129.6 | 129.6 |
| spiking, tau 8 | 0.00916 | 2433 (195) | 997.7 | 33.67 | 218.2 | 218.2 |

### Sparse 32-neuron 1D chains (`scale=0.8`, 31 edges, 2-colour chromatic, exact check above 20 neurons)

```
python examples/compare_cost.py --topology chain --neurons 32 --machines 5 --sweeps 20000 --seeds 0 1 2 --scale 0.8 --chromatic
```

| Sampler | max \|Δmarginal\| | ESS mean (sd) | Bits/ESS | Syn ev/ESS | sMAC/ESS | dMAC/ESS |
|---|---|---|---|---|---|---|
| p-bit, NumPy (32-bit) | 0.00777 | 12230 (1383) | 1697.6 | 41.07 | 102.8 | 1644.5 |
| p-bit, 16-bit LFSR | 0.00911 | 12288 (948) | 838.1 | 40.62 | 101.5 | 1623.8 |
| spiking, tau 2 | 0.00867 | 8064 (657) | 1890.6 | 42.43 | 114.5 | 1831.5 |
| spiking, tau 4 | 0.01251 | 4709 (369) | 2667.1 | 45.83 | 161.6 | 2583.8 |
| spiking, tau 8 | 0.01656 | 2649 (73) | 4203.8 | 47.57 | 254.8 | 4072.4 |

### Sparse 6×6 (36-neuron) 2D grids (`scale=0.8`, 60 edges, 2-colour chromatic)

```
python examples/compare_cost.py --topology grid --rows 6 --cols 6 --machines 5 --sweeps 20000 --seeds 0 1 2 --scale 0.8 --chromatic
```

| Sampler | ESS mean (sd) | Bits/ESS | Syn ev/ESS | sMAC/ESS | dMAC/ESS |
|---|---|---|---|---|---|
| p-bit, NumPy (32-bit) | 11336 (976) | 2046.5 | 80.07 | 213.2 | 2238.4 |
| p-bit, 16-bit LFSR | 11093 (921) | 1045.2 | 81.78 | 217.8 | 2286.4 |
| spiking, tau 2 | 7404 (761) | 2328.5 | 84.37 | 241.9 | 2546.8 |
| spiking, tau 4 | 4390 (534) | 3256.3 | 90.93 | 337.7 | 3561.6 |
| spiking, tau 8 | 2433 (187) | 5206.9 | 96.60 | 539.0 | 5695.1 |

### Does the v0.1.0 result stand?

**Yes.** Across all three topologies (15 random machines, 3 seeds each):

- **Spiking at `tau = 4` and `tau = 8` costs more per effective sample than p-bit sampling on every count**: `1.57x–1.58x` (`tau = 4`) and `2.50x–2.64x` (`tau = 8`) on random bits and sparse multiply adds (cheaper on **0 of 5** machines in every topology). On synaptic events per ESS the gap narrows on sparse networks (`1.13x–1.14x` at `tau = 4`, `1.18x–1.22x` at `tau = 8`, vs `1.50x` and `1.99x` dense), but p-bit remains cheaper on average.
- **The small `tau = 2` saving seen on one machine in v0.1.0 does not hold in general**: across 5 machines, `tau = 2` averages `1.05x–1.13x` on bits and sparse multiply adds (cheaper on 1/5 dense, 1/5 chain, and 0/5 grid machines).
- **A 16-bit LFSR halves random bits per ESS on 5 of 5 machines in every topology** (`0.50x–0.51x`) with no measured loss of distribution quality.
- **Sparsity cuts multiply adds sharply** (`16x` on 32-neuron chains, `10.5x` on 6×6 grids) for both p-bit and spiking samplers equally.

Event counts are not joules. An energy claim needs a measured hardware cost for each kind of event.

## Plan

1. One back end contract, with export and cross-checks against external stochastic libraries.
2. An FPGA reference design (Tang Nano 9K) with a host script that checks the hardware samples against exact distributions and measures hardware energy per event.
3. Spiking variants that test whether the per-sweep saving can be kept without the extra autocorrelation.
4. Verified sampling primitives built on the neutral layer.

Issues and pull requests are welcome.

## References

- L. Buesing, J. Bill, B. Nessler, W. Maass. Neural Dynamics as Sampling. PLoS Computational Biology, 2011.
- K. Y. Camsari, R. Faria, B. M. Sutton, S. Datta. Stochastic p-bits for invertible logic. Physical Review X, 2017.

## Citing

Cite the archived release on Zenodo, [doi:10.5281/zenodo.23959919](https://doi.org/10.5281/zenodo.23959919). This DOI always resolves to the newest version. `CITATION.cff` has the full entry.

## License

MIT
