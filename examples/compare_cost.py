"""Compare sample quality and event cost for p-bit and spiking samplers across multiple machines and seeds.

Every sampler runs the same number of sweeps on each machine. Consecutive samples
are correlated, so every cost is reported per effective sample (worst case over
neurons and energy). Event counts are not joules.

Examples:
    python examples/compare_cost.py --topology dense --neurons 8 --machines 5 --sweeps 40000 --seeds 0 1 2
    python examples/compare_cost.py --topology chain --neurons 32 --machines 5 --sweeps 20000 --seeds 0 1 2 --chromatic
    python examples/compare_cost.py --topology grid --rows 6 --cols 6 --machines 5 --sweeps 20000 --seeds 0 1 2 --chromatic
"""

import argparse
import math

import numpy as np

from thermospike import (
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
    kl_divergence,
    random_chain,
    random_machine,
    sparse_random_machine,
)

BURN_IN = 200


def build_model(args, model_seed):
    if args.topology == "dense":
        return random_machine(args.neurons, scale=args.scale, seed=model_seed)
    if args.topology == "chain":
        return random_chain(args.neurons, scale=args.scale, seed=model_seed)
    if args.topology == "grid":
        rows = args.rows if args.rows is not None else int(round(math.sqrt(args.neurons)))
        cols = args.cols if args.cols is not None else max(1, args.neurons // rows)
        return grid_machine(rows, cols, scale=args.scale, seed=model_seed)
    if args.topology == "sparse":
        return sparse_random_machine(args.neurons, degree=args.degree, scale=args.scale, seed=model_seed)
    raise ValueError(f"unknown topology: {args.topology}")


def run_one(kind, tau, model, exact_ref, topology, seed, sweeps, chromatic):
    noise = LFSRNoise(seed=seed + 1) if kind == "lfsr" else NumpyNoise(seed=seed)
    if chromatic:
        sampler = (
            ChromaticPBitSampler(model, noise)
            if tau is None
            else ChromaticSpikingSampler(model, noise, tau=tau)
        )
    else:
        sampler = PBitSampler(model, noise) if tau is None else SpikingSampler(model, noise, tau=tau)

    samples = sampler.sample(sweeps, burn_in=BURN_IN)
    if topology == "dense" and exact_ref is not None:
        quality = kl_divergence(empirical_distribution(samples), exact_ref)
    elif topology == "chain" and exact_ref is not None:
        quality = float(np.max(np.abs(samples.mean(axis=0) - exact_ref["marginals"])))
    else:
        quality = float("nan")

    ess = effective_sample_size(samples, model)
    c = sampler.counters
    kept = sweeps / (sweeps + BURN_IN)
    return (
        quality,
        ess,
        c.random_bits * kept / ess,
        c.synaptic_events * kept / ess,
        c.sparse_multiply_adds * kept / ess,
        c.dense_multiply_adds * kept / ess,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--topology", choices=("dense", "chain", "grid", "sparse"), default="dense")
    parser.add_argument("--neurons", type=int, default=8)
    parser.add_argument("--rows", type=int, default=None, help="grid rows (for --topology grid)")
    parser.add_argument("--cols", type=int, default=None, help="grid cols (for --topology grid)")
    parser.add_argument("--degree", type=float, default=4.0, help="expected degree (for --topology sparse)")
    parser.add_argument("--sweeps", type=int, default=40000)
    parser.add_argument("--machines", type=int, default=5, help="number of random machines (model seeds 0..M-1)")
    parser.add_argument("--model-seeds", type=int, nargs="+", default=None, help="explicit model seeds")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--scale", type=float, default=1.0, help="standard deviation of weights and biases")
    parser.add_argument("--chromatic", action="store_true", help="use vectorised chromatic samplers")
    args = parser.parse_args()

    model_seeds = args.model_seeds if args.model_seeds is not None else list(range(args.machines))
    models = [build_model(args, ms) for ms in model_seeds]
    n_neurons = models[0].n
    mean_edges = float(np.mean([m.n_edges for m in models]))
    mean_colors = float(np.mean([len(graph_coloring(m)) for m in models]))

    exact_refs = []
    for m in models:
        if args.topology == "dense" and m.n <= 12:
            exact_refs.append(exact_distribution(m))
        elif args.topology == "chain":
            exact_refs.append(exact_chain_marginals(m))
        else:
            exact_refs.append(None)

    configs = [("p-bit, numpy", "numpy", None), ("p-bit, lfsr16", "lfsr", None)]
    configs += [(f"spiking tau={t}, numpy", "numpy", t) for t in (2, 4, 8)]

    q_label = "KL mean" if (args.topology == "dense" and n_neurons <= 12) else (
        "max|dm|" if args.topology == "chain" else "quality"
    )
    print(
        f"topology={args.topology} neurons={n_neurons} mean_edges={mean_edges:.1f} "
        f"mean_colors={mean_colors:.1f} chromatic={args.chromatic} "
        f"machines={len(model_seeds)} seeds={args.seeds} sweeps={args.sweeps} scale={args.scale}"
    )
    print(
        f"{'sampler':24s} {q_label:>9s} {'ESS mean':>9s} {'ESS sd':>7s} "
        f"{'bits/ESS':>9s} {'syn/ESS':>9s} {'sMAC/ESS':>9s} {'dMAC/ESS':>9s}"
    )

    per_machine = {}
    for name, kind, tau in configs:
        all_rows = []
        machine_means = []
        for m, ref in zip(models, exact_refs):
            seed_rows = np.array(
                [run_one(kind, tau, m, ref, args.topology, s, args.sweeps, args.chromatic) for s in args.seeds]
            )
            all_rows.append(seed_rows)
            machine_means.append(seed_rows.mean(axis=0))
        flat = np.vstack(all_rows)
        per_machine[name] = np.array(machine_means)
        q, ess, bits, syn, smac, dmac = flat.mean(axis=0)
        q_str = f"{q:9.5f}" if not math.isnan(q) else f"{'n/a':>9s}"
        print(
            f"{name:24s} {q_str} {ess:9.0f} {flat[:, 1].std():7.0f} "
            f"{bits:9.1f} {syn:9.2f} {smac:9.1f} {dmac:9.1f}"
        )

    # Machine-level directional check against p-bit, numpy baseline.
    base = per_machine["p-bit, numpy"]
    print("\nPer-machine wins/losses vs 'p-bit, numpy' (machine means over seeds):")
    for name in ("p-bit, lfsr16", "spiking tau=2, numpy", "spiking tau=4, numpy", "spiking tau=8, numpy"):
        cur = per_machine[name]
        cheaper_bits = int(np.sum(cur[:, 2] < base[:, 2]))
        cheaper_syn = int(np.sum(cur[:, 3] < base[:, 3]))
        cheaper_smac = int(np.sum(cur[:, 4] < base[:, 4]))
        ratio_bits = float(np.mean(cur[:, 2] / base[:, 2]))
        ratio_syn = float(np.mean(cur[:, 3] / base[:, 3]))
        ratio_smac = float(np.mean(cur[:, 4] / base[:, 4]))
        m_cnt = len(models)
        print(
            f"  {name:22s}: cheaper on bits={cheaper_bits}/{m_cnt} ({ratio_bits:.2f}x), "
            f"syn={cheaper_syn}/{m_cnt} ({ratio_syn:.2f}x), sMAC={cheaper_smac}/{m_cnt} ({ratio_smac:.2f}x)"
        )


if __name__ == "__main__":
    main()
