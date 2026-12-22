"""Edge staircase convergence: does a 16 step staircase represent the 1 ns edges well enough?

Nominal device at 273 and 293 K. For each count of voltage steps per edge, the
fast layer tables are built exactly as in ``fit_device_layer.build`` and the
gate B2 pulse protocol (40 SET, 60 RESET) is run through ``PulseMapDevice``.
No ngspice transient and no reference is involved: the staircases are only
compared with each other.

Acceptance rule (fixed in the plan before this script ran): 16 levels are
accepted if at both temperatures the switching pulses (the pulse of the largest
one pulse change of log read conductance, in the SET train and in the RESET
train) are the same for 16, 32 and 64 levels, and the read conductance with 16
levels differs from the one with 64 by at most 1.5% at every pulse and by at most
0.5% in the median. Otherwise the smallest N in {32, 64} that meets the same
test against 2N is taken (128 levels are computed only if needed).

Usage:
    python spice/edge_convergence.py --osdi /path/jart_v1b_var.osdi --out docs/devices/results/edge_convergence.json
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

import fit_device_layer as F  # noqa: E402
import pulse_train as P  # noqa: E402
from thermospike.devices import OperatingConditions  # noqa: E402
from thermospike.devices.fitted import PulseMapDevice  # noqa: E402

TEMPS = (273.0, 293.0)
MAX_REL, MEDIAN_REL = 0.015, 0.005


def maps_for(t0, osdi, levels):
    """Fast layer maps of the nominal device at one temperature, edges with ``levels`` steps."""
    table = F.build((t0, 45e-9, 0.4, osdi), levels)
    return {
        "model": f"edge convergence check, {levels} step edges",
        "n_min": F.N_MIN,
        "n_max": F.N_MAX,
        "pulses": {
            "set": {"amplitude_v": P.SET_V, "width_s": P.SET_W},
            "reset": {"amplitude_v": P.RESET_V, "width_s": P.RESET_W},
            "read": {"amplitude_v": P.READ_V, "width_s": P.READ_W},
        },
        "log_n_grid": {"start": F.X_LO, "stop": F.X_HI, "points": len(range(0, F.POINTS, F.STORE_EVERY))},
        "nominal": {"r_filament_m": 45e-9, "l_disc_nm": 0.4, "by_temperature": {str(t0): table}},
        "corners_293k": [],
    }


def chain(maps, t0):
    """Read conductance after each pulse of the gate B2 protocol, and the two switching pulses."""
    dev = PulseMapDevice(1, OperatingConditions(temperature_k=t0), maps=maps)
    state = np.array([P.N0])
    g = [float(dev.conductance(state)[0])]
    for k in range(P.N_SET + P.N_RESET):
        state = dev.potentiate(state, 1) if k < P.N_SET else dev.depress(state, 1)
        g.append(float(dev.conductance(state)[0]))
    jumps = np.abs(np.diff(np.log(g)))  # jumps[k] is the change on pulse k + 1
    set_pulse = int(np.argmax(jumps[: P.N_SET])) + 1
    reset_pulse = int(np.argmax(jumps[P.N_SET:])) + P.N_SET + 1
    return g[1:], set_pulse, reset_pulse


def rel(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return np.abs(a - b) / np.abs(b)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--osdi", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    t_start = time.time()
    runs = {}  # (t0, levels) -> result

    def run(t0, levels):
        if (t0, levels) not in runs:
            maps = maps_for(t0, args.osdi, levels)
            g, sp, rp = chain(maps, t0)
            tab = maps["nominal"]["by_temperature"][str(t0)]
            runs[(t0, levels)] = dict(
                temperature_k=t0, levels=levels, g_read_s=g, set_switch_pulse=sp, reset_switch_pulse=rp,
                edge_repaired_points={k: tab[k]["edge_repaired_points"] for k in ("set", "reset")},
                edge_levels_skipped_v={k: tab[k]["edge_levels_skipped_v"] for k in ("set", "reset")},
            )
            print(f"{t0} K, {levels} levels: SET pulse {sp}, RESET pulse {rp}, "
                  f"{round(time.time() - t_start, 1)} s", flush=True)
        return runs[(t0, levels)]

    def compare(t0, n, m):
        a, b = run(t0, n), run(t0, m)
        e = rel(a["g_read_s"], b["g_read_s"])
        return dict(temperature_k=t0, levels=n, against=m, max_rel=float(e.max()),
                    median_rel=float(np.median(e)), pulse_of_max=int(e.argmax()) + 1,
                    same_switch_pulses=(a["set_switch_pulse"], a["reset_switch_pulse"])
                    == (b["set_switch_pulse"], b["reset_switch_pulse"]))

    def accept(n, against, also_same=()):
        rows = []
        ok = True
        for t0 in TEMPS:
            c = compare(t0, n, against)
            same = c["same_switch_pulses"] and all(compare(t0, n, m)["same_switch_pulses"] for m in also_same)
            c["switch_pulses_equal_across"] = [n, *also_same, against]
            c["pass"] = bool(same and c["max_rel"] <= MAX_REL and c["median_rel"] <= MEDIAN_REL)
            ok &= c["pass"]
            rows.append(c)
        return ok, rows

    tests = []
    ok, rows = accept(16, 64, also_same=(32,))
    tests.append(dict(levels=16, rows=rows, pass_=ok))
    chosen = 16 if ok else None
    for n in (32, 64):
        if chosen is not None:
            break
        ok, rows = accept(n, 2 * n)
        tests.append(dict(levels=n, rows=rows, pass_=ok))
        if ok:
            chosen = n
    for t in tests:
        t["pass"] = t.pop("pass_")
    pairs = [compare(t0, n, m) for t0 in TEMPS for n, m in ((16, 32), (32, 64), (16, 64))]
    summary = dict(
        rule=dict(max_rel=MAX_REL, median_rel=MEDIAN_REL,
                  switching_pulse="pulse of the largest one pulse change of log read conductance, SET and RESET trains"),
        chosen_levels=chosen,
        tests=tests,
        pairs=pairs,
        runs=[runs[k] for k in sorted(runs)],
        seconds=round(time.time() - t_start, 1),
    )
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(summary, f, indent=1)
    for p in pairs:
        print("pair", p["temperature_k"], p["levels"], "vs", p["against"], "max %.4f median %.5f pulse %d same %s" % (
            p["max_rel"], p["median_rel"], p["pulse_of_max"], p["same_switch_pulses"]))
    for t in tests:
        print("test", t["levels"], "PASS" if t["pass"] else "FAILED")
    print("chosen levels", chosen, "seconds", summary["seconds"])
    if chosen is None:
        sys.exit("no level count up to 64 met the rule against twice as many levels")


if __name__ == "__main__":
    main()
