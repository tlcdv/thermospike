"""Gate B of docs/devices/preregistration.md.

For each ambient temperature, run the full pulse train of ``pulse_train.py``
in ngspice (one transient, separate from the single pulse runs used for the
fit) and read the conductance after every pulse. The fitted device layer
predicts the same conductances by composing its pulse maps.

Usage:
    python spice/gate_b.py --out docs/devices/results/gate_b.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
sys.path.insert(0, HERE)

import pulse_train as P  # noqa: E402
import run_ngspice  # noqa: E402
from jart_tud_netlist import cell_netlist  # noqa: E402
from thermospike.devices import OperatingConditions  # noqa: E402
from thermospike.devices.fitted import DATA, PulseMapDevice, load_maps  # noqa: E402

# Gate B tests fit 3, the layer fitted from the simplified netlist.
SIMPLIFIED_MAPS = load_maps(os.path.join(os.path.dirname(DATA), "hfox_pulse_maps_simplified.json"))

MEDIAN_TOL, MAX_TOL = 0.05, 0.15


def ngspice_train(temperature):
    pts, reads, t_end = P.train()
    src = P.pwl_source(pts)
    for divisions in (200, 1000):
        out = run_ngspice.run(
            lambda **k: cell_netlist(src, t_end, n0=P.N0, n_min=4e-3, n_max=22.0, t0=temperature,
                                     max_step=P.SET_W / divisions, **k)
        )
        n = out["n"]
        if np.all(np.isfinite(n)) and n.min() > 4e-3 * 0.99 and n.max() < 22.0 * 1.01:
            break
    else:
        raise RuntimeError(f"ngspice train left the physical range at {temperature} K")
    # Read current at the end of each read window (nearest saved time point at or before it).
    idx = np.searchsorted(out["t"], np.array(reads), side="right") - 1
    g = out["i"][idx] / P.READ_V
    return temperature, g.tolist(), out["n"][idx].tolist(), divisions, int(len(out["t"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--reuse", help="earlier gate B json: reuse its ngspice traces instead of running ngspice again")
    args = ap.parse_args()
    t0 = time.time()
    if args.reuse:
        with open(args.reuse) as f:
            old = json.load(f)["temperatures"]
        runs = [(r["temperature_k"], r["g_ngspice_s"], None, r["ngspice_step_divisions"], r["ngspice_points"]) for r in old]
    else:
        with ProcessPoolExecutor(max_workers=len(P.TEMPERATURES)) as pool:
            runs = list(pool.map(ngspice_train, P.TEMPERATURES))
    rows = []
    for temperature, g_sp, n_sp, divisions, npts in runs:
        dev = PulseMapDevice(1, OperatingConditions(temperature_k=temperature), maps=SIMPLIFIED_MAPS)
        state = np.array([P.N0])
        g_fit = []
        for k in range(P.N_SET + P.N_RESET):
            state = dev.potentiate(state, 1) if k < P.N_SET else dev.depress(state, 1)
            g_fit.append(float(dev.conductance(state)[0]))
        g_sp = np.array(g_sp)
        rel = np.abs(np.array(g_fit) - g_sp) / np.abs(g_sp)
        row = dict(
            temperature_k=temperature,
            pulses=len(g_sp),
            median_rel_error=float(np.median(rel)),
            max_rel_error=float(rel.max()),
            worst_pulse=int(rel.argmax()) + 1,
            g_min_s=float(g_sp.min()),
            g_max_s=float(g_sp.max()),
            ngspice_step_divisions=divisions,
            ngspice_points=npts,
            g_ngspice_s=g_sp.tolist(),
            g_fitted_s=g_fit,
        )
        row["pass"] = row["median_rel_error"] <= MEDIAN_TOL and row["max_rel_error"] <= MAX_TOL
        rows.append(row)
        print(temperature, "K median %.4f max %.4f at pulse %d" % (row["median_rel_error"], row["max_rel_error"], row["worst_pulse"]),
              "PASS" if row["pass"] else "FAILED", flush=True)
    summary = dict(gate_b_pass=all(r["pass"] for r in rows), median_tolerance=MEDIAN_TOL,
                   max_tolerance=MAX_TOL, seconds=round(time.time() - t0, 1), temperatures=rows)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(summary, f, indent=1)
    print("B", "PASS" if summary["gate_b_pass"] else "FAILED", summary["seconds"], "s")


if __name__ == "__main__":
    main()
