"""Exact distributions by enumeration (up to 20 neurons) and transfer matrix (1D chains of any length)."""

from typing import Any, Dict, Optional

import numpy as np

from .model import BoltzmannMachine

MAX_EXACT_NEURONS = 20


def all_states(n: int) -> np.ndarray:
    """Every binary state of n neurons. Row i is the state with index i."""
    if n > MAX_EXACT_NEURONS:
        raise ValueError(f"enumeration is limited to {MAX_EXACT_NEURONS} neurons")
    index = np.arange(2 ** n)
    return ((index[:, None] >> np.arange(n)) & 1).astype(np.int8)


def state_index(states: np.ndarray) -> np.ndarray:
    """Index of each state row, with neuron k as bit k."""
    states = np.atleast_2d(states)
    return (states.astype(np.int64) << np.arange(states.shape[1])).sum(axis=1)


def exact_distribution(model: BoltzmannMachine, beta: float = 1.0,
                       clamp: Optional[Dict[int, int]] = None) -> np.ndarray:
    """Probability of every state. States that break a clamp get probability 0."""
    states = all_states(model.n)
    energies = model.energies(states)
    logits = -beta * energies
    for k, value in (clamp or {}).items():
        logits[states[:, k] != value] = -np.inf
    logits -= logits.max()
    weights = np.exp(logits)
    return weights / weights.sum()


def _logsumexp2(a: float, b: float) -> float:
    if a == -np.inf:
        return b
    if b == -np.inf:
        return a
    hi = a if a >= b else b
    lo = b if a >= b else a
    return float(hi + np.log1p(np.exp(lo - hi)))


def exact_chain_marginals(
    model: BoltzmannMachine,
    beta: float = 1.0,
    clamp: Optional[Dict[int, int]] = None,
) -> Dict[str, Any]:
    """Exact marginals, adjacent pair correlations and mean energy of a 1D open chain in O(n) time.

    Uses the 2x2 log-space transfer matrix forward-backward algorithm, so it scales
    far beyond the 20-neuron enumeration limit. Raises ValueError if ``model`` has
    any coupling other than between adjacent indices ``(i, i + 1)``.
    """
    n = model.n
    if n < 2:
        raise ValueError("a 1D chain needs at least 2 neurons")

    couplings = np.zeros(n - 1, dtype=np.float64)
    for k in range(n):
        nbrs, w = model.neighbors(k)
        for j, weight in zip(nbrs, w):
            jj = int(j)
            if abs(jj - k) != 1:
                raise ValueError(f"non-chain edge ({k}, {jj}) found; exact_chain_marginals requires a 1D open chain")
            if jj == k + 1:
                couplings[k] = float(weight)

    clamp_map = dict(clamp or {})
    phi = np.zeros((n, 2), dtype=np.float64)
    for i in range(n):
        phi[i, 0] = 0.0
        phi[i, 1] = beta * float(model.biases[i])
        if i in clamp_map:
            fixed = int(clamp_map[i])
            phi[i, 1 - fixed] = -np.inf

    # Forward messages: alpha[i, s] = log sum_{z_0..z_{i-1}} exp(-beta E_{0..i})
    alpha = np.full((n, 2), -np.inf, dtype=np.float64)
    alpha[0] = phi[0]
    for i in range(n - 1):
        j_beta = beta * couplings[i]
        for t in (0, 1):
            if phi[i + 1, t] == -np.inf:
                continue
            v0 = alpha[i, 0]
            v1 = alpha[i, 1] + (j_beta if t == 1 else 0.0)
            alpha[i + 1, t] = phi[i + 1, t] + _logsumexp2(v0, v1)

    log_z = _logsumexp2(alpha[n - 1, 0], alpha[n - 1, 1])

    # Backward messages: gamma[i, s] = log sum_{z_{i+1}..z_{n-1}} exp(-beta E_{i..n-1 without phi_i})
    gamma = np.zeros((n, 2), dtype=np.float64)
    for i in range(n - 2, -1, -1):
        j_beta = beta * couplings[i]
        for s in (0, 1):
            v0 = phi[i + 1, 0] + gamma[i + 1, 0]
            v1 = (j_beta if s == 1 else 0.0) + phi[i + 1, 1] + gamma[i + 1, 1]
            gamma[i, s] = _logsumexp2(v0, v1)

    marginals = np.zeros(n, dtype=np.float64)
    for i in range(n):
        log_p1 = alpha[i, 1] + gamma[i, 1] - log_z
        marginals[i] = 0.0 if log_p1 == -np.inf else float(np.exp(log_p1))

    pairs = np.zeros(n - 1, dtype=np.float64)
    for i in range(n - 1):
        log_p11 = alpha[i, 1] + beta * couplings[i] + phi[i + 1, 1] + gamma[i + 1, 1] - log_z
        pairs[i] = 0.0 if log_p11 == -np.inf else float(np.exp(log_p11))

    mean_energy = float(-np.dot(couplings, pairs) - np.dot(model.biases, marginals))
    return {
        "marginals": marginals,
        "pair_correlations": pairs,
        "mean_energy": mean_energy,
        "log_z": log_z,
    }


def empirical_distribution(samples: np.ndarray) -> np.ndarray:
    """Fraction of samples in every state."""
    counts = np.bincount(state_index(samples), minlength=2 ** samples.shape[1])
    return counts / counts.sum()


def kl_divergence(p: np.ndarray, q: np.ndarray) -> float:
    """KL(p || q) in nats. Use p for the samples and q for the exact distribution."""
    support = p > 0
    if np.any(q[support] == 0):
        return float("inf")
    return float(np.sum(p[support] * np.log(p[support] / q[support])))
