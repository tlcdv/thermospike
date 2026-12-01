"""Tests for thermospike v0.2: sparse machines, graph colouring, chromatic samplers, and exact checks above 20 neurons."""

import numpy as np
import pytest

from thermospike import (
    BoltzmannMachine,
    ChromaticPBitSampler,
    ChromaticSpikingSampler,
    LFSRNoise,
    NumpyNoise,
    PBitSampler,
    SpikingSampler,
    effective_sample_size,
    empirical_distribution,
    exact_chain_marginals,
    exact_distribution,
    graph_coloring,
    grid_machine,
    ising_chain,
    kl_divergence,
    random_chain,
    random_machine,
    sparse_random_machine,
)

KL_LIMIT = 0.01


# ------------------------------------------------------------------ sparse BoltzmannMachine


def test_from_edges_matches_dense_energy_potentials_and_fan_out():
    edges = [(0, 1, 1.5), (1, 2, -0.7), (2, 3, 0.4), (0, 3, -1.2)]
    biases = [0.2, -0.5, 0.8, -0.1]
    sparse_m = BoltzmannMachine.from_edges(4, edges, biases)
    dense_w = np.zeros((4, 4))
    for i, j, w in edges:
        dense_w[i, j] = dense_w[j, i] = w
    dense_m = BoltzmannMachine(dense_w, biases)

    assert sparse_m.n == 4
    assert sparse_m.n_edges == 4
    assert np.array_equal(sparse_m.fan_out, dense_m.fan_out)
    assert np.allclose(sparse_m.weights, dense_m.weights)

    rng = np.random.default_rng(0)
    samples = rng.integers(0, 2, size=(50, 4))
    for z in samples:
        assert sparse_m.energy(z) == pytest.approx(dense_m.energy(z))
        for k in range(4):
            assert sparse_m.potential(z, k) == pytest.approx(dense_m.potential(z, k))
        assert np.allclose(sparse_m.potentials(z), [dense_m.potential(z, k) for k in range(4)])
    assert np.allclose(sparse_m.energies(samples), [dense_m.energy(z) for z in samples])


def test_from_edges_rejects_self_loops_duplicates_and_bad_indices():
    with pytest.raises(ValueError):
        BoltzmannMachine.from_edges(3, [(1, 1, 0.5)], [0, 0, 0])
    with pytest.raises(ValueError):
        BoltzmannMachine.from_edges(3, [(0, 1, 0.5), (1, 0, 0.5)], [0, 0, 0])
    with pytest.raises(ValueError):
        BoltzmannMachine.from_edges(3, [(0, 3, 0.5)], [0, 0, 0])


# ------------------------------------------------------------------ graph colouring


def test_graph_coloring_two_colors_bipartite_grid_and_chain():
    for model in (random_chain(25, seed=0), grid_machine(5, 6, seed=1)):
        colors = graph_coloring(model)
        assert len(colors) == 2
        covered = np.sort(np.concatenate(colors))
        assert np.array_equal(covered, np.arange(model.n))
        for group in colors:
            group_set = set(int(i) for i in group)
            for node in group:
                nbrs, _ = model.neighbors(int(node))
                assert group_set.isdisjoint(int(j) for j in nbrs)


def test_graph_coloring_handles_non_bipartite_sparse_and_dense():
    for model in (sparse_random_machine(24, degree=4.0, seed=2), random_machine(6, seed=3)):
        colors = graph_coloring(model)
        covered = np.sort(np.concatenate(colors))
        assert np.array_equal(covered, np.arange(model.n))
        for group in colors:
            group_set = set(int(i) for i in group)
            for node in group:
                nbrs, _ = model.neighbors(int(node))
                assert group_set.isdisjoint(int(j) for j in nbrs)


def test_chromatic_sampler_rejects_invalid_coloring():
    model = ising_chain([1.0, 1.0], [0.0, 0.0, 0.0])
    # Nodes 0 and 1 share an edge, so putting them in the same colour must raise ValueError.
    with pytest.raises(ValueError):
        ChromaticPBitSampler(model, NumpyNoise(seed=0), colors=[[0, 1], [2]])


# ------------------------------------------------------------------ vectorised noise


def test_noise_uniform_array_matches_scalar_and_counts_bits():
    a_lfsr = LFSRNoise(seed=42, bits_per_draw=16)
    b_lfsr = LFSRNoise(seed=42, bits_per_draw=16)
    scalar = np.array([a_lfsr.uniform() for _ in range(37)])
    vec = b_lfsr.uniform_array(37)
    assert np.array_equal(scalar, vec)
    assert a_lfsr.bits_used == b_lfsr.bits_used == 37 * 16

    np_noise = NumpyNoise(seed=7, bits_per_draw=32)
    arr = np_noise.uniform_array(100)
    assert arr.shape == (100,) and np.all((arr >= 0.0) & (arr < 1.0))
    assert np_noise.bits_used == 100 * 32


# ------------------------------------------------------------------ chromatic samplers against exact enumeration


@pytest.mark.parametrize("noise_factory", [lambda: NumpyNoise(seed=1), lambda: LFSRNoise(seed=99)], ids=["numpy", "lfsr"])
def test_chromatic_pbit_matches_exact_distribution_on_grid_and_sparse(noise_factory):
    for model in (grid_machine(2, 3, seed=4), sparse_random_machine(6, degree=3.0, seed=5)):
        samples = ChromaticPBitSampler(model, noise_factory()).sample(40000)
        kl = kl_divergence(empirical_distribution(samples), exact_distribution(model))
        assert kl < KL_LIMIT


@pytest.mark.parametrize("tau", [1, 2, 4])
def test_chromatic_spiking_matches_exact_distribution(tau):
    model = grid_machine(2, 3, seed=4)
    samples = ChromaticSpikingSampler(model, NumpyNoise(seed=2), tau=tau).sample(40000)
    kl = kl_divergence(empirical_distribution(samples), exact_distribution(model))
    assert kl < KL_LIMIT


def test_chromatic_spiking_tau_one_matches_chromatic_pbit():
    model = grid_machine(3, 3, seed=7)
    pbit = ChromaticPBitSampler(model, NumpyNoise(seed=11)).sample(1000, burn_in=0)
    spiking = ChromaticSpikingSampler(model, NumpyNoise(seed=11), tau=1).sample(1000, burn_in=0)
    assert np.array_equal(pbit, spiking)


def test_sparse_multiply_adds_counts_only_nonzero_edges():
    model = grid_machine(3, 3, seed=0)  # 9 neurons, 12 undirected edges -> sum(fan_out) = 24
    sampler = ChromaticPBitSampler(model, NumpyNoise(seed=0))
    sampler.sample(100, burn_in=0)
    assert sampler.counters.updates == 900
    assert sampler.counters.sparse_multiply_adds == 100 * int(model.fan_out.sum())
    assert sampler.counters.dense_multiply_adds == 100 * 9 * 8
    assert sampler.counters.sparse_multiply_adds < sampler.counters.dense_multiply_adds


def test_chromatic_respects_clamp():
    model = grid_machine(2, 3, seed=9)
    clamp = {0: 1, 5: 0}
    samples = ChromaticPBitSampler(model, NumpyNoise(seed=5), clamp=clamp).sample(40000)
    assert np.all(samples[:, 0] == 1) and np.all(samples[:, 5] == 0)
    kl = kl_divergence(empirical_distribution(samples), exact_distribution(model, clamp=clamp))
    assert kl < KL_LIMIT


# ------------------------------------------------------------------ exact verification above 20 neurons


def test_exact_chain_marginals_matches_enumeration_at_n8_with_and_without_clamp():
    model = random_chain(8, scale=0.9, seed=12)
    for clamp in (None, {0: 1, 7: 0}, {3: 1}):
        p = exact_distribution(model, beta=1.2, clamp=clamp)
        from thermospike import all_states
        states = all_states(8)
        enum_marginals = p @ states
        enum_pairs = np.array([np.sum(p * states[:, i] * states[:, i + 1]) for i in range(7)])
        enum_energy = float(np.sum(p * model.energies(states)))

        exact = exact_chain_marginals(model, beta=1.2, clamp=clamp)
        assert np.allclose(exact["marginals"], enum_marginals, atol=1e-12)
        assert np.allclose(exact["pair_correlations"], enum_pairs, atol=1e-12)
        assert exact["mean_energy"] == pytest.approx(enum_energy, abs=1e-12)


def test_exact_chain_marginals_rejects_non_chain():
    with pytest.raises(ValueError):
        exact_chain_marginals(grid_machine(3, 3, seed=0))


@pytest.mark.parametrize(
    "sampler_factory",
    [
        lambda m: ChromaticPBitSampler(m, NumpyNoise(seed=10)),
        lambda m: ChromaticPBitSampler(m, LFSRNoise(seed=101, bits_per_draw=16)),
        lambda m: ChromaticSpikingSampler(m, NumpyNoise(seed=12), tau=2),
        lambda m: ChromaticSpikingSampler(m, NumpyNoise(seed=14), tau=4),
    ],
    ids=["chromatic-pbit-numpy", "chromatic-pbit-lfsr16", "chromatic-spiking-tau2", "chromatic-spiking-tau4"],
)
def test_samplers_match_exact_chain_above_20_neurons(sampler_factory):
    # 32 neurons -> 2^32 = 4.29e9 states (beyond brute-force enumeration).
    model = random_chain(32, scale=0.8, seed=21)
    exact = exact_chain_marginals(model)
    samples = sampler_factory(model).sample(30000, burn_in=200)

    emp_marginals = samples.mean(axis=0)
    emp_pairs = (samples[:, :-1] * samples[:, 1:]).mean(axis=0)
    emp_energy = float(model.energies(samples).mean())

    assert np.max(np.abs(emp_marginals - exact["marginals"])) < 0.025
    assert np.max(np.abs(emp_pairs - exact["pair_correlations"])) < 0.025
    assert abs(emp_energy - exact["mean_energy"]) < 0.15
    assert effective_sample_size(samples, model) > 500
