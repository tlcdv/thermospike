"""Diagnostic, not a gate: the fast layer at 250 K (blended from 233 and 273 K) against the original.

No table was measured at 250 K, so the fast layer blends its neighbours per sub
step. This runs the gate B2 pulse train of the original model at 250 K with the
gate B2 reference solver settings and reports the relative error of the read
conductance after each pulse. No tolerance was fixed for it and nothing passes
or fails here.

Usage:
    python spice/blend_250k.py --osdi /path/jart_v1b_var.osdi --out docs/devices/results/blend_250k.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
sys.path.insert(0, HERE)

import pulse_train as P  # noqa: E402
from gate_original import B2_OPTIONS, train_job  # noqa: E402
from thermospike.devices import OperatingConditions  # noqa: E402
from thermospike.devices.fitted import PulseMapDevice  # noqa: E402

T_BLEND = 250.0


def run(osdi: str, out: str) -> dict:
    t_start = time.time()
    _, g_orig, ok, npts = train_job((osdi, T_BLEND))
    dev = PulseMapDevice(1, OperatingConditions(temperature_k=T_BLEND))
    state = np.array([P.N0])
    g_fit = []
    for k in range(P.N_SET + P.N_RESET):
        state = dev.potentiate(state, 1) if k < P.N_SET else dev.depress(state, 1)
        g_fit.append(float(dev.conductance(state)[0]))
    g_orig = np.array(g_orig)
    rel = np.abs(np.array(g_fit) - g_orig) / np.abs(g_orig)
    result = dict(
        label="diagnostic, not a gate: no tolerance was fixed for 250 K",
        temperature_k=T_BLEND, blended_from_k=[233.0, 273.0], reference_options=B2_OPTIONS,
        in_range=ok, original_points=npts,
        median_rel_error=float(np.median(rel)), max_rel_error=float(rel.max()), worst_pulse=int(rel.argmax()) + 1,
        g_original_s=g_orig.tolist(), g_fitted_s=g_fit, seconds=round(time.time() - t_start, 1),
    )
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "w") as f:
        json.dump(result, f, indent=1)
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--osdi", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    r = run(args.osdi, args.out)
    print("250 K diagnostic: median %.4f max %.4f pulse %d in_range %s" % (
        r["median_rel_error"], r["max_rel_error"], r["worst_pulse"], r["in_range"]))


if __name__ == "__main__":
    main()
