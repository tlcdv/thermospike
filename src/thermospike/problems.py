"""Example problems written as dense and sparse Boltzmann machines."""

from typing import Iterable, List, Optional, Sequence, Tuple

import numpy as np

from .model import BoltzmannMachine


def random_machine(n: int, scale: float = 1.0, seed: Optional[int] = None) -> BoltzmannMachine:
    """Dense random weights and biases, drawn from a normal distribution with this scale."""
    rng = np.random.default_rng(seed)
    upper = np.triu(rng.normal(0.0, scale, (n, n)), k=1)
    return BoltzmannMachine(upper + upper.T, rng.normal(0.0, scale, n))


def ising_chain(couplings: Sequence[float], biases: Sequence[float]) -> BoltzmannMachine:
    """1D open Ising chain with adjacent couplings ``(i, i + 1)`` and per-neuron biases."""
    b = np.asarray(biases, dtype=float)
    c = np.asarray(couplings, dtype=float)
    if len(b) < 2 or len(c) != len(b) - 1:
        raise ValueError("a chain of n >= 2 neurons needs n - 1 couplings")
    edges = [(i, i + 1, float(c[i])) for i in range(len(c))]
    return BoltzmannMachine.from_edges(len(b), edges, b)


def random_chain(n: int, scale: float = 1.0, seed: Optional[int] = None) -> BoltzmannMachine:
    """Random 1D open Ising chain of n neurons, exactly solvable in O(n) time."""
    if n < 2:
        raise ValueError("n must be at least 2")
    rng = np.random.default_rng(seed)
    return ising_chain(rng.normal(0.0, scale, n - 1), rng.normal(0.0, scale, n))


def grid_machine(rows: int, cols: int, scale: float = 1.0, seed: Optional[int] = None) -> BoltzmannMachine:
    """Sparse 2D open grid (rows x cols, max degree 4, 2-colourable) with normal weights and biases."""
    if rows < 1 or cols < 1:
        raise ValueError("rows and cols must be at least 1")
    rng = np.random.default_rng(seed)
    n = rows * cols
    edges: List[Tuple[int, int, float]] = []
    for r in range(rows):
        for c in range(cols):
            u = r * cols + c
            if c + 1 < cols:
                edges.append((u, u + 1, float(rng.normal(0.0, scale))))
            if r + 1 < rows:
                edges.append((u, u + cols, float(rng.normal(0.0, scale))))
    return BoltzmannMachine.from_edges(n, edges, rng.normal(0.0, scale, n))


def sparse_random_machine(
    n: int,
    degree: float = 4.0,
    scale: float = 1.0,
    seed: Optional[int] = None,
) -> BoltzmannMachine:
    """Sparse Erdos-Renyi random Boltzmann machine with expected degree ``degree``."""
    if n < 2:
        raise ValueError("n must be at least 2")
    p = min(1.0, max(0.0, float(degree) / (n - 1)))
    rng = np.random.default_rng(seed)
    edges: List[Tuple[int, int, float]] = []
    for i in range(n):
        for j in range(i + 1, n):
            if rng.random() < p:
                edges.append((i, j, float(rng.normal(0.0, scale))))
    return BoltzmannMachine.from_edges(n, edges, rng.normal(0.0, scale, n))


def and_gate(strength: float = 3.0) -> BoltzmannMachine:
    """Neurons (A, B, C) with low energy only where C = A AND B.

    The energy is strength * (3C + AB - 2AC - 2BC). It is 0 on the four rows of
    the truth table and at least `strength` on every other state. Clamp A and B
    to compute C, or clamp C to 1 to run the gate backwards and find A = B = 1.
    """
    s = strength
    weights = [[0.0, -s, 2 * s],
               [-s, 0.0, 2 * s],
               [2 * s, 2 * s, 0.0]]
    return BoltzmannMachine(weights, [0.0, 0.0, -3 * s])


def max_cut(n: int, edges: Iterable[Tuple[int, int]]) -> BoltzmannMachine:
    """Lowest energy states are the largest cuts of the graph. Energy = minus the cut size."""
    adjacency = np.zeros((n, n))
    for i, j in edges:
        adjacency[i, j] = adjacency[j, i] = 1.0
    return BoltzmannMachine(-2 * adjacency, adjacency.sum(axis=1))


def cut_size(edges: Iterable[Tuple[int, int]], z: np.ndarray) -> int:
    return sum(int(z[i] != z[j]) for i, j in edges)
