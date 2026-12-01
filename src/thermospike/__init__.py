"""thermospike: stochastic spiking neurons that sample, with noise as the resource."""

from .diagnostics import autocorrelation, effective_sample_size, integrated_autocorrelation_time
from .exact import (
    all_states,
    empirical_distribution,
    exact_chain_marginals,
    exact_distribution,
    kl_divergence,
    state_index,
)
from .model import BoltzmannMachine, graph_coloring
from .noise import LFSRNoise, NoiseSource, NumpyNoise
from .problems import (
    and_gate,
    cut_size,
    grid_machine,
    ising_chain,
    max_cut,
    random_chain,
    random_machine,
    sparse_random_machine,
)
from .samplers import (
    ChromaticPBitSampler,
    ChromaticSpikingSampler,
    Counters,
    PBitSampler,
    SpikingSampler,
)

__version__ = "0.2.0"

__all__ = [
    "BoltzmannMachine",
    "ChromaticPBitSampler",
    "ChromaticSpikingSampler",
    "Counters",
    "LFSRNoise",
    "NoiseSource",
    "NumpyNoise",
    "PBitSampler",
    "SpikingSampler",
    "all_states",
    "and_gate",
    "autocorrelation",
    "cut_size",
    "effective_sample_size",
    "empirical_distribution",
    "exact_chain_marginals",
    "exact_distribution",
    "graph_coloring",
    "grid_machine",
    "integrated_autocorrelation_time",
    "ising_chain",
    "kl_divergence",
    "max_cut",
    "random_chain",
    "random_machine",
    "sparse_random_machine",
    "state_index",
]
