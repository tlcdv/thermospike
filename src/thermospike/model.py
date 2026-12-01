"""Boltzmann machines over binary neurons, with dense and sparse storage.

A state z has one entry per neuron, 1 for active (spiking) and 0 for silent.
The energy is E(z) = -1/2 z.W.z - b.z and the target distribution is
p(z) proportional to exp(-beta * E(z)).
"""

from collections import deque
from typing import Iterable, List, Optional, Sequence, Tuple

import numpy as np


class BoltzmannMachine:
    """Symmetric weights with a zero diagonal, and one bias per neuron.

    Stored internally in compressed sparse row (CSR) form so sparse networks
    scale without dense O(n^2) memory or work. Construct from a dense matrix
    with ``BoltzmannMachine(weights, biases)`` or from an edge list with
    ``BoltzmannMachine.from_edges(n, edges, biases)``.
    """

    def __init__(self, weights: Sequence[Sequence[float]], biases: Sequence[float]):
        w = np.asarray(weights, dtype=float)
        b = np.asarray(biases, dtype=float)
        if w.ndim != 2 or w.shape[0] != w.shape[1]:
            raise ValueError("weights must be a square matrix")
        if b.shape != (w.shape[0],):
            raise ValueError("biases must have one entry per neuron")
        if not np.allclose(w, w.T):
            raise ValueError("weights must be symmetric")
        if np.any(np.diag(w) != 0):
            raise ValueError("weights must have a zero diagonal")

        rows, cols = np.nonzero(w)
        data = w[rows, cols].astype(float, copy=False)
        self._init_sparse(w.shape[0], rows, cols, data, b, dense_weights=w)

    def _init_sparse(
        self,
        n: int,
        rows: np.ndarray,
        cols: np.ndarray,
        data: np.ndarray,
        biases: np.ndarray,
        dense_weights: Optional[np.ndarray] = None,
    ) -> None:
        self._n = int(n)
        self.biases = np.asarray(biases, dtype=float)
        self._dense_weights = dense_weights

        if len(rows) > 0:
            order = np.lexsort((cols, rows))
            rows = rows[order].astype(np.int64, copy=False)
            cols = cols[order].astype(np.int64, copy=False)
            data = data[order].astype(np.float64, copy=False)
        else:
            rows = np.empty(0, dtype=np.int64)
            cols = np.empty(0, dtype=np.int64)
            data = np.empty(0, dtype=np.float64)

        counts = np.bincount(rows, minlength=self._n)
        self._indptr = np.empty(self._n + 1, dtype=np.int64)
        self._indptr[0] = 0
        np.cumsum(counts, out=self._indptr[1:])
        self._row_idx = rows
        self._indices = cols
        self._data = data

        # Undirected upper-triangular edges for fast O(E) energy evaluation.
        upper = rows < cols
        self._edge_src = rows[upper]
        self._edge_dst = cols[upper]
        self._edge_w = data[upper]

        # Number of synapses that leave each neuron. An event driven chip pays
        # this many synaptic updates each time the neuron changes state.
        self.fan_out = counts.astype(np.int64, copy=False)

    @classmethod
    def from_edges(
        cls,
        n: int,
        edges: Iterable[Tuple[int, int, float]],
        biases: Sequence[float],
    ) -> "BoltzmannMachine":
        """Build a sparse machine from undirected weighted edges ``(i, j, weight)``."""
        if n < 0:
            raise ValueError("n must be non-negative")
        b = np.asarray(biases, dtype=float)
        if b.shape != (n,):
            raise ValueError("biases must have one entry per neuron")

        seen = set()
        rows_list: List[int] = []
        cols_list: List[int] = []
        data_list: List[float] = []
        for i, j, weight in edges:
            ii, jj = int(i), int(j)
            if not (0 <= ii < n and 0 <= jj < n):
                raise ValueError(f"edge ({ii}, {jj}) out of range for {n} neurons")
            if ii == jj:
                raise ValueError(f"self-loop on neuron {ii} is not allowed")
            key = (ii, jj) if ii < jj else (jj, ii)
            if key in seen:
                raise ValueError(f"duplicate undirected edge {key}")
            seen.add(key)
            w = float(weight)
            if w != 0.0:
                rows_list.extend((ii, jj))
                cols_list.extend((jj, ii))
                data_list.extend((w, w))

        obj = cls.__new__(cls)
        obj._init_sparse(
            n,
            np.asarray(rows_list, dtype=np.int64),
            np.asarray(cols_list, dtype=np.int64),
            np.asarray(data_list, dtype=np.float64),
            b,
            dense_weights=None,
        )
        return obj

    @property
    def n(self) -> int:
        return self._n

    @property
    def n_edges(self) -> int:
        """Number of undirected nonzero couplings."""
        return len(self._edge_w)

    @property
    def weights(self) -> np.ndarray:
        """Dense (n, n) symmetric weight matrix, materialized on demand for sparse machines."""
        if self._dense_weights is None:
            w = np.zeros((self._n, self._n), dtype=float)
            if len(self._data) > 0:
                w[self._row_idx, self._indices] = self._data
            self._dense_weights = w
        return self._dense_weights

    def neighbors(self, k: int) -> Tuple[np.ndarray, np.ndarray]:
        """Indices and weights of the nonzero neighbours of neuron k."""
        start, end = int(self._indptr[k]), int(self._indptr[k + 1])
        return self._indices[start:end], self._data[start:end]

    def energy(self, z: np.ndarray) -> float:
        z = np.asarray(z, dtype=float)
        if len(self._edge_w) == 0:
            return float(-(self.biases @ z))
        pair_sum = float(np.dot(z[self._edge_src] * z[self._edge_dst], self._edge_w))
        return float(-pair_sum - self.biases @ z)

    def energies(self, samples: np.ndarray) -> np.ndarray:
        """Energy of every state row in a 2D array of shape (n_samples, n)."""
        s = np.asarray(samples, dtype=float)
        linear = -(s @ self.biases)
        if len(self._edge_w) == 0:
            return linear
        pair = (s[:, self._edge_src] * s[:, self._edge_dst]) @ self._edge_w
        return linear - pair

    def potential(self, z: np.ndarray, k: int) -> float:
        """Membrane potential of neuron k, which is minus the energy change of switching it on."""
        start, end = int(self._indptr[k]), int(self._indptr[k + 1])
        if start == end:
            return float(self.biases[k])
        return float(self.biases[k] + np.dot(self._data[start:end], z[self._indices[start:end]]))

    def potentials(self, z: np.ndarray, nodes: Optional[Sequence[int]] = None) -> np.ndarray:
        """Membrane potentials of all neurons (or a subset ``nodes``) in one vectorised pass."""
        z = np.asarray(z, dtype=float)
        if len(self._data) == 0:
            out = self.biases.copy()
        else:
            out = self.biases + np.bincount(
                self._row_idx, weights=self._data * z[self._indices], minlength=self._n
            )
        if nodes is None:
            return out
        return out[np.asarray(nodes, dtype=np.int64)]


def graph_coloring(model: BoltzmannMachine) -> List[np.ndarray]:
    """Partition neurons into independent sets so no two neurons of the same colour share an edge.

    Bipartite graphs (chains, 2D grids, trees, RBMs) are 2-coloured exactly by BFS.
    Non-bipartite graphs fall back to DSATUR greedy colouring.
    """
    n = model.n
    if n == 0:
        return []

    adj = [model.neighbors(k)[0].tolist() for k in range(n)]

    # Fast exact 2-colouring attempt via BFS.
    color = [-1] * n
    bipartite = True
    for start in range(n):
        if color[start] != -1:
            continue
        color[start] = 0
        queue = deque([start])
        while queue and bipartite:
            u = queue.popleft()
            next_c = 1 - color[u]
            for v in adj[u]:
                if color[v] == -1:
                    color[v] = next_c
                    queue.append(v)
                elif color[v] == color[u]:
                    bipartite = False
                    break

    if bipartite:
        groups: List[List[int]] = [[], []]
        for node, c in enumerate(color):
            groups[c].append(node)
        return [np.asarray(g, dtype=np.int64) for g in groups if g]

    # DSATUR greedy colouring for general graphs with odd cycles.
    color = [-1] * n
    degrees = [len(adj[k]) for k in range(n)]
    neighbor_colors: List[set] = [set() for _ in range(n)]
    uncolored = set(range(n))

    while uncolored:
        u = max(uncolored, key=lambda v: (len(neighbor_colors[v]), degrees[v], -v))
        used = neighbor_colors[u]
        c = 0
        while c in used:
            c += 1
        color[u] = c
        uncolored.remove(u)
        for v in adj[u]:
            if color[v] == -1:
                neighbor_colors[v].add(c)

    n_colors = max(color) + 1
    classes: List[List[int]] = [[] for _ in range(n_colors)]
    for node, c in enumerate(color):
        classes[c].append(node)
    return [np.asarray(g, dtype=np.int64) for g in classes if g]
