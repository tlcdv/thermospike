"""Samplers that run a Boltzmann machine with stochastic neurons.

PBitSampler is sequential Gibbs sampling. Each neuron is a p-bit that turns on
with probability sigmoid(beta * u), where u is its membrane potential.

SpikingSampler is neural sampling with an absolute refractory period
(Buesing, Bill, Nessler and Maass, PLoS Comput Biol 2011). A neuron that
spikes stays active for tau steps. Outside that period it spikes with
probability sigmoid(beta * u - log(tau)). The active neurons are samples from
the same Boltzmann distribution, and the neuron draws no random bits while
it is refractory. With tau = 1 it is the p-bit sampler.

ChromaticPBitSampler and ChromaticSpikingSampler update every free neuron of
each independent colour class in parallel using vectorised NumPy operations,
preserving the exact stationary Boltzmann distribution.
"""

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .model import BoltzmannMachine, graph_coloring
from .noise import NoiseSource


@dataclass
class Counters:
    """Work done by a sampler. These are event counts, not joules."""

    updates: int = 0              # neuron update steps
    random_draws: int = 0         # uniform numbers drawn
    random_bits: int = 0          # bits behind those draws
    spikes: int = 0               # p-bit: off to on events. Spiking: every spike, also one that extends an active period
    state_changes: int = 0        # on to off and off to on events
    synaptic_events: int = 0      # fan out of every state change (event driven cost)
    dense_multiply_adds: int = 0  # cost of recomputing every potential from scratch (dense)
    sparse_multiply_adds: int = 0  # cost of recomputing potentials over nonzero couplings only


def sigmoid(x: float) -> float:
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    e = math.exp(x)
    return e / (1.0 + e)


def _sigmoid_array(x: np.ndarray) -> np.ndarray:
    """Overflow-free vectorised logistic sigmoid."""
    exp_neg = np.exp(-np.abs(x))
    return np.where(x >= 0.0, 1.0 / (1.0 + exp_neg), exp_neg / (1.0 + exp_neg))


class _Sampler:
    def __init__(self, model: BoltzmannMachine, noise: NoiseSource, beta: float = 1.0,
                 clamp: Optional[Dict[int, int]] = None, initial: Optional[np.ndarray] = None):
        self.model = model
        self.noise = noise
        self.beta = beta
        self.clamp = dict(clamp or {})
        self.z = np.zeros(model.n) if initial is None else np.asarray(initial, dtype=float).copy()
        for k, value in self.clamp.items():
            self.z[k] = value
        self.free = [k for k in range(model.n) if k not in self.clamp]
        self.counters = Counters()

    def _draw(self) -> float:
        bits_before = self.noise.bits_used
        value = self.noise.uniform()
        self.counters.random_draws += 1
        self.counters.random_bits += self.noise.bits_used - bits_before
        return value

    def _set(self, k: int, value: int) -> None:
        if self.z[k] != value:
            self.counters.state_changes += 1
            self.counters.synaptic_events += int(self.model.fan_out[k])
            self.z[k] = value

    def _potential(self, k: int) -> float:
        self.counters.dense_multiply_adds += self.model.n - 1
        self.counters.sparse_multiply_adds += int(self.model.fan_out[k])
        return self.model.potential(self.z, k)

    def _update(self, k: int) -> None:
        raise NotImplementedError

    def sweep(self) -> None:
        """Update every free neuron once, in index order."""
        for k in self.free:
            self.counters.updates += 1
            self._update(k)

    def sample(self, n_samples: int, burn_in: int = 100) -> np.ndarray:
        """Run burn_in sweeps, then return the state after each of n_samples sweeps."""
        for _ in range(burn_in):
            self.sweep()
        out = np.empty((n_samples, self.model.n), dtype=np.int8)
        for i in range(n_samples):
            self.sweep()
            out[i] = self.z
        return out


class PBitSampler(_Sampler):
    """Sequential Gibbs sampling with p-bit neurons."""

    def _update(self, k: int) -> None:
        p_on = sigmoid(self.beta * self._potential(k))
        value = 1 if self._draw() < p_on else 0
        if value == 1 and self.z[k] == 0:
            self.counters.spikes += 1
        self._set(k, value)


class SpikingSampler(_Sampler):
    """Neural sampling with stochastic spiking neurons and a refractory period of tau steps."""

    def __init__(self, model: BoltzmannMachine, noise: NoiseSource, tau: int = 1, **kwargs):
        if tau < 1:
            raise ValueError("tau must be at least 1")
        super().__init__(model, noise, **kwargs)
        self.tau = tau
        self.log_tau = math.log(tau)
        # Steps left in the active period. A neuron is active while this is 1 or more.
        self.refractory = np.where(self.z == 1, 1, 0)

    def _update(self, k: int) -> None:
        if self.refractory[k] > 1:
            self.refractory[k] -= 1
            return
        p_spike = sigmoid(self.beta * self._potential(k) - self.log_tau)
        if self._draw() < p_spike:
            self.refractory[k] = self.tau
            self.counters.spikes += 1
            self._set(k, 1)
        else:
            self.refractory[k] = 0
            self._set(k, 0)


def _validate_and_filter_colors(
    model: BoltzmannMachine,
    free_set: set,
    colors: Optional[Sequence[Sequence[int]]],
) -> List[np.ndarray]:
    raw = graph_coloring(model) if colors is None else [np.asarray(g, dtype=np.int64) for g in colors]
    seen_free = set()
    filtered: List[np.ndarray] = []
    for group in raw:
        nodes = [int(k) for k in group if int(k) in free_set]
        if not nodes:
            continue
        node_set = set(nodes)
        if len(node_set) != len(nodes) or not seen_free.isdisjoint(node_set):
            raise ValueError("colors must partition the free neurons without duplicates")
        for k in nodes:
            nbrs, _ = model.neighbors(k)
            if not node_set.isdisjoint(int(j) for j in nbrs):
                raise ValueError(f"colour class contains adjacent neurons (neuron {k})")
        seen_free.update(node_set)
        filtered.append(np.asarray(nodes, dtype=np.int64))
    if seen_free != free_set:
        raise ValueError("colors must cover every free neuron")
    return filtered


def _compile_color_block(
    model: BoltzmannMachine,
    nodes: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """Pre-extract sparse incoming edges for one colour class so sweep() is pure vectorised NumPy."""
    local_rows: List[int] = []
    col_indices: List[int] = []
    weights: List[float] = []
    for local_i, k in enumerate(nodes):
        nbrs, w = model.neighbors(int(k))
        if len(nbrs) > 0:
            local_rows.extend([local_i] * len(nbrs))
            col_indices.extend(nbrs.tolist())
            weights.extend(w.tolist())
    return (
        nodes,
        model.biases[nodes],
        np.asarray(local_rows, dtype=np.int64),
        np.asarray(col_indices, dtype=np.int64),
        np.asarray(weights, dtype=np.float64),
        int(model.fan_out[nodes].sum()),
    )


class _ChromaticSampler(_Sampler):
    """Base for vectorised chromatic samplers that update each independent colour class together."""

    def __init__(
        self,
        model: BoltzmannMachine,
        noise: NoiseSource,
        beta: float = 1.0,
        clamp: Optional[Dict[int, int]] = None,
        initial: Optional[np.ndarray] = None,
        colors: Optional[Sequence[Sequence[int]]] = None,
    ):
        super().__init__(model, noise, beta=beta, clamp=clamp, initial=initial)
        self.colors = _validate_and_filter_colors(model, set(self.free), colors)
        self._blocks = [_compile_color_block(model, g) for g in self.colors]

    def _draw_array(self, size: int) -> np.ndarray:
        bits_before = self.noise.bits_used
        values = self.noise.uniform_array(size)
        self.counters.random_draws += size
        self.counters.random_bits += self.noise.bits_used - bits_before
        return values

    def _block_potentials(
        self,
        n_nodes: int,
        biases: np.ndarray,
        local_rows: np.ndarray,
        col_indices: np.ndarray,
        edge_weights: np.ndarray,
    ) -> np.ndarray:
        if len(edge_weights) == 0:
            return biases.copy()
        return biases + np.bincount(
            local_rows, weights=edge_weights * self.z[col_indices], minlength=n_nodes
        )


class ChromaticPBitSampler(_ChromaticSampler):
    """Vectorised block-Gibbs p-bit sampler over independent graph colour classes."""

    def sweep(self) -> None:
        n_minus_1 = self.model.n - 1
        fan_out = self.model.fan_out
        for nodes, biases, local_rows, col_indices, edge_weights, sparse_macs in self._blocks:
            m = len(nodes)
            self.counters.updates += m
            self.counters.dense_multiply_adds += m * n_minus_1
            self.counters.sparse_multiply_adds += sparse_macs
            u = self._block_potentials(m, biases, local_rows, col_indices, edge_weights)
            p_on = _sigmoid_array(self.beta * u)
            new_val = (self._draw_array(m) < p_on).astype(np.float64)
            old_val = self.z[nodes]
            self.counters.spikes += int(np.count_nonzero((new_val == 1.0) & (old_val == 0.0)))
            changed = new_val != old_val
            n_changed = int(np.count_nonzero(changed))
            if n_changed:
                self.counters.state_changes += n_changed
                self.counters.synaptic_events += int(fan_out[nodes[changed]].sum())
                self.z[nodes] = new_val


class ChromaticSpikingSampler(_ChromaticSampler):
    """Vectorised chromatic neural sampling with refractory period ``tau``."""

    def __init__(
        self,
        model: BoltzmannMachine,
        noise: NoiseSource,
        tau: int = 1,
        beta: float = 1.0,
        clamp: Optional[Dict[int, int]] = None,
        initial: Optional[np.ndarray] = None,
        colors: Optional[Sequence[Sequence[int]]] = None,
    ):
        if tau < 1:
            raise ValueError("tau must be at least 1")
        super().__init__(model, noise, beta=beta, clamp=clamp, initial=initial, colors=colors)
        self.tau = tau
        self.log_tau = math.log(tau)
        self.refractory = np.where(self.z == 1, 1, 0)

    def sweep(self) -> None:
        n_minus_1 = self.model.n - 1
        fan_out = self.model.fan_out
        for nodes, biases, local_rows, col_indices, edge_weights, sparse_macs in self._blocks:
            m = len(nodes)
            self.counters.updates += m
            refr_vals = self.refractory[nodes]
            in_refr = refr_vals > 1
            if np.any(in_refr):
                self.refractory[nodes[in_refr]] -= 1
            if np.all(in_refr):
                continue

            ready_mask = ~in_refr
            if np.all(ready_mask):
                ready_nodes = nodes
                u = self._block_potentials(m, biases, local_rows, col_indices, edge_weights)
                n_ready = m
                self.counters.sparse_multiply_adds += sparse_macs
            else:
                ready_nodes = nodes[ready_mask]
                n_ready = len(ready_nodes)
                # Compute potentials for the colour class, accounting work only for non-refractory neurons.
                u_all = self._block_potentials(m, biases, local_rows, col_indices, edge_weights)
                u = u_all[ready_mask]
                self.counters.sparse_multiply_adds += int(fan_out[ready_nodes].sum())

            self.counters.dense_multiply_adds += n_ready * n_minus_1
            p_spike = _sigmoid_array(self.beta * u - self.log_tau)
            fired = self._draw_array(n_ready) < p_spike
            n_fired = int(np.count_nonzero(fired))
            self.counters.spikes += n_fired

            new_val = fired.astype(np.float64)
            self.refractory[ready_nodes] = np.where(fired, self.tau, 0)
            old_val = self.z[ready_nodes]
            changed = new_val != old_val
            n_changed = int(np.count_nonzero(changed))
            if n_changed:
                self.counters.state_changes += n_changed
                self.counters.synaptic_events += int(fan_out[ready_nodes[changed]].sum())
                self.z[ready_nodes] = new_val
