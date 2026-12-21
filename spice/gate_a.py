"""Gates A1 and A2 of docs/devices/preregistration.md.

A1: ngspice netlist versus the NumPy implementation of the same equations.
A2: ngspice netlist versus the published Cadence traces of the original JART
VCM v1b var model (the authors of the simplified model distribute them as
``Sim_Results_Cadence_JART_Original.csv``; pass its path with ``--reference``.
The file is not part of this repository).

Usage:
    python spice/gate_a.py --reference /path/to/Sim_Results_Cadence_JART_Original.csv \
        --out docs/devices/results/gate_a.json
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

from jart_tud_netlist import cell_netlist  # noqa: E402
import run_ngspice  # noqa: E402
from thermospike.devices.jart_tud import JartTudVcm  # noqa: E402

SWEEP = "Vin a 0 PWL(0 0 1.3 -1.3 2.6 0 3.9 1.3 5.2 0)"
T_END = 5.2
N0, NMIN, NMAX = 0.010, 4e-3, 22.0
RADII = (40.5e-9, 45e-9, 49.5e-9)
LENGTHS = (0.36, 0.40, 0.44)
FLOOR = 1e-9  # currents below 1 nA are excluded, as preregistered
A1_TOL, A2_TOL = 0.02, 0.1


def triangle(t: float) -> float:
    if t <= 1.3:
        return -t
    if t <= 2.6:
        return -(2.6 - t)
    if t <= 3.9:
        return t - 2.6
    return 5.2 - t


def log_err(i_a: np.ndarray, i_b: np.ndarray) -> np.ndarray:
    ok = (np.abs(i_a) >= FLOOR) & (np.abs(i_b) >= FLOOR)
    return np.abs(np.log10(np.abs(i_a[ok])) - np.log10(np.abs(i_b[ok])))


def crossing_voltage(t, v, n, level, rising):
    """Applied voltage when the state first crosses ``level`` (rising: SET, falling: RESET)."""
    if rising:
        idx = np.where((n[:-1] < level) & (n[1:] >= level))[0]
    else:
        idx = np.where((n[:-1] > level) & (n[1:] <= level))[0]
    return float(v[idx[0] + 1]) if idx.size else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reference", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    import csv

    ref = {}
    with open(args.reference) as f:
        for row in csv.DictReader(f):
            key = (round(float(row["ld"]), 4), round(float(row["rd"]) * 1e9, 2))
            ref.setdefault(key, []).append((float(row["time"]), float(row["Vm"]), float(row["Im"]), float(row["Nd"])))

    rows = []
    for l_disc in LENGTHS:
        for r in RADII:
            t0 = time.time()
            sp = run_ngspice.run(
                lambda **k: cell_netlist(SWEEP, T_END, r_filament=r, l_disc=l_disc, n0=N0, n_min=NMIN, n_max=NMAX, **k)
            )
            t_sp = time.time() - t0
            i_sp_dev = sp["i"]  # the sense source carries the device current from node a to ground
            dev = JartTudVcm(r, l_disc, n_min=NMIN, n_max=NMAX)
            t_np, _, n_np, _ = dev.integrate(triangle, T_END, N0, max_rel_change=2e-3, max_dt=1e-3, record=True)
            # A1: compare at the ngspice time points; NumPy state interpolated in log space.
            n_np_at = np.exp(np.interp(sp["t"], t_np, np.log(n_np)))
            i_np_at = dev.current(sp["v"], n_np_at)
            # The ngspice current is evaluated from its own state, so compare the device currents directly.
            e1 = log_err(i_sp_dev, i_np_at)
            # A2: compare at the reference time points.
            rr = np.array(ref[(round(l_disc, 4), round(r * 1e9, 2))])
            n_sp_at = np.exp(np.interp(rr[:, 0], sp["t"], np.log(np.maximum(sp["n"], 1e-30))))
            i_sp_ref = dev.current(rr[:, 1], n_sp_at)
            e2 = log_err(i_sp_ref, rr[:, 2])
            row = dict(
                r_filament_nm=round(r * 1e9, 2),
                l_disc_nm=l_disc,
                ngspice_points=int(len(sp["t"])),
                ngspice_seconds=round(t_sp, 2),
                a1_points=int(e1.size),
                a1_median_decades=float(np.median(e1)),
                a1_p95_decades=float(np.percentile(e1, 95)),
                a2_points=int(e2.size),
                a2_median_decades=float(np.median(e2)),
                a2_p95_decades=float(np.percentile(e2, 95)),
                n_final_ngspice=float(sp["n"][-1]),
                n_max_ngspice=float(sp["n"].max()),
                n_final_numpy=float(n_np[-1]),
            )
            # Not gated: the switching voltages (state crossing 1e26 m^-3).
            row["set_v_reference"] = crossing_voltage(rr[:, 0], rr[:, 1], rr[:, 3], 1.0, True)
            row["set_v_ngspice"] = crossing_voltage(sp["t"], sp["v"], sp["n"], 1.0, True)
            row["reset_v_reference"] = crossing_voltage(rr[:, 0], rr[:, 1], rr[:, 3], 1.0, False)
            row["reset_v_ngspice"] = crossing_voltage(sp["t"], sp["v"], sp["n"], 1.0, False)
            row["a1_pass"] = row["a1_median_decades"] <= A1_TOL
            row["a2_pass"] = row["a2_median_decades"] <= A2_TOL
            rows.append(row)
            print(json.dumps(row), flush=True)
    summary = dict(
        gate_a1_pass=all(r["a1_pass"] for r in rows),
        gate_a2_pass=all(r["a2_pass"] for r in rows),
        a1_tolerance_decades=A1_TOL,
        a2_tolerance_decades=A2_TOL,
        current_floor_a=FLOOR,
        corners=rows,
    )
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(summary, f, indent=2)
    print("A1", "PASS" if summary["gate_a1_pass"] else "FAILED", "A2", "PASS" if summary["gate_a2_pass"] else "FAILED")


if __name__ == "__main__":
    main()
