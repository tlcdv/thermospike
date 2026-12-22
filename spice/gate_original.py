"""Gates A0, A3, A4 and B2 of docs/devices/preregistration.md (addendum).

A0: original JART VCM v1b var in ngspice against the published Cadence traces.
A3: simplified model (ngspice netlist) against the original, nine corners, 293 K.
A4: the same for the nominal device at 233, 273, 310 and 358 K.
B2: fitted device layer against full pulse trains of the original model.

Usage:
    python spice/gate_original.py --osdi /path/jart_v1b_var.osdi \
        --reference /path/Sim_Results_Cadence_JART_Original.csv \
        --out docs/devices/results/gate_original.json
"""

from __future__ import annotations

import argparse
import csv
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
from gate_a import FLOOR, LENGTHS, N0, NMAX, NMIN, RADII, SWEEP, T_END, crossing_voltage, log_err  # noqa: E402
from jart_original_netlist import run_original  # noqa: E402
from jart_tud_netlist import cell_netlist  # noqa: E402
from thermospike.devices import JartTudVcm, OperatingConditions  # noqa: E402
from thermospike.devices.fitted import PulseMapDevice  # noqa: E402

A_TOL = 0.1
B_MEDIAN, B_MAX = 0.05, 0.15
OTHER_T = (233.0, 273.0, 310.0, 358.0)


def compare(orig, r, l, t0):
    """Simplified ngspice run, evaluated at the original's time points (as in gate A2)."""
    sp = run_ngspice.run(
        lambda **k: cell_netlist(SWEEP, T_END, r_filament=r, l_disc=l, n0=N0, n_min=NMIN, n_max=NMAX, t0=t0, **k)
    )
    dev = JartTudVcm(r, l, n_min=NMIN, n_max=NMAX)
    n_at = np.exp(np.interp(orig["t"], sp["t"], np.log(np.maximum(sp["n"], 1e-30))))
    i_simpl = dev.current(orig["v"], n_at)
    e = log_err(i_simpl, orig["i"])
    return e, sp


def sweep_job(job):
    osdi, r, l, t0 = job
    orig = run_original(source=SWEEP, t_stop=T_END, osdi=osdi, r_filament=r, l_disc=l,
                        n0=N0, n_min=NMIN, n_max=NMAX, t0=t0, max_step=1e-3)
    e, sp = compare(orig, r, l, t0)
    return dict(
        r_filament_nm=round(r * 1e9, 2), l_disc_nm=l, temperature_k=t0,
        original_points=int(len(orig["t"])),
        simplified_vs_original_median=float(np.median(e)),
        simplified_vs_original_p95=float(np.percentile(e, 95)),
        set_v_original=crossing_voltage(orig["t"], orig["v"], orig["n"], 1.0, True),
        set_v_simplified=crossing_voltage(sp["t"], sp["v"], sp["n"], 1.0, True),
        reset_v_original=crossing_voltage(orig["t"], orig["v"], orig["n"], 1.0, False),
        reset_v_simplified=crossing_voltage(sp["t"], sp["v"], sp["n"], 1.0, False),
        n_final_original=float(orig["n"][-1]), n_final_simplified=float(sp["n"][-1]),
    ), orig


# Gate B2 reference: tighter solver settings. With reltol 1e-5 the 273 K train was not
# converged (see the 2026-12-21 night addendum of the preregistration).
B2_OPTIONS = "method=gear reltol=1e-9 abstol=1e-15 vntol=1e-14 maxord=2"


def train_job(job):
    osdi, t0 = job
    pts, reads, t_end = P.train()
    src = P.pwl_source(pts)
    orig = run_original(source=src, t_stop=t_end, osdi=osdi, n0=P.N0, n_min=4e-3, n_max=22.0,
                        t0=t0, max_step=P.SET_W / 200, options=B2_OPTIONS)
    idx = np.searchsorted(orig["t"], np.array(reads), side="right") - 1
    g = orig["i"][idx] / P.READ_V
    ok = bool(np.all(np.isfinite(orig["n"])) and orig["n"].min() > 4e-3 * 0.99 and orig["n"].max() < 22.0 * 1.01)
    return t0, g.tolist(), ok, int(len(orig["t"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--osdi", required=True)
    ap.add_argument("--reference", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    t_start = time.time()

    ref = {}
    with open(args.reference) as f:
        for row in csv.DictReader(f):
            key = (round(float(row["ld"]), 4), round(float(row["rd"]) * 1e9, 2))
            ref.setdefault(key, []).append((float(row["time"]), float(row["Vm"]), float(row["Im"])))

    corner_jobs = [(args.osdi, r, l, 293.0) for l in LENGTHS for r in RADII]
    temp_jobs = [(args.osdi, 45e-9, 0.4, t) for t in OTHER_T]
    with ProcessPoolExecutor(max_workers=os.cpu_count()) as pool:
        corner_res = list(pool.map(sweep_job, corner_jobs))
        temp_res = list(pool.map(sweep_job, temp_jobs))
        trains = list(pool.map(train_job, [(args.osdi, t) for t in P.TEMPERATURES]))

    a0, a3 = [], []
    for (row, orig), (_, r, l, _) in zip(corner_res, corner_jobs):
        rr = np.array(ref[(round(l, 4), round(r * 1e9, 2))])
        # A0: original (ngspice) at the reference time points, state interpolated in log space.
        n_at = np.exp(np.interp(rr[:, 0], orig["t"], np.log(np.maximum(orig["n"], 1e-30))))
        # The original's current is not an explicit function of the state, so take its own
        # current at the reference times (interpolated in log magnitude, sign kept).
        i_at = np.sign(np.interp(rr[:, 0], orig["t"], orig["i"])) * np.exp(
            np.interp(rr[:, 0], orig["t"], np.log(np.maximum(np.abs(orig["i"]), 1e-30))))
        e0 = log_err(i_at, rr[:, 2])
        row_a0 = dict(r_filament_nm=row["r_filament_nm"], l_disc_nm=row["l_disc_nm"],
                      median=float(np.median(e0)), p95=float(np.percentile(e0, 95)),
                      n_final_original=row["n_final_original"])
        row_a0["pass"] = row_a0["median"] <= A_TOL
        a0.append(row_a0)
        row["pass"] = row["simplified_vs_original_median"] <= A_TOL
        a3.append(row)
    a4 = []
    for row, _ in temp_res:
        row["pass"] = row["simplified_vs_original_median"] <= A_TOL
        a4.append(row)

    b2 = []
    for t0, g_orig, ok, npts in trains:
        dev = PulseMapDevice(1, OperatingConditions(temperature_k=t0))
        state = np.array([P.N0])
        g_fit = []
        for k in range(P.N_SET + P.N_RESET):
            state = dev.potentiate(state, 1) if k < P.N_SET else dev.depress(state, 1)
            g_fit.append(float(dev.conductance(state)[0]))
        g_orig = np.array(g_orig)
        rel = np.abs(np.array(g_fit) - g_orig) / np.abs(g_orig)
        row = dict(temperature_k=t0, in_range=ok, original_points=npts,
                   median_rel_error=float(np.median(rel)), max_rel_error=float(rel.max()),
                   worst_pulse=int(rel.argmax()) + 1,
                   g_original_s=g_orig.tolist(), g_fitted_s=g_fit)
        row["pass"] = ok and row["median_rel_error"] <= B_MEDIAN and row["max_rel_error"] <= B_MAX
        b2.append(row)

    summary = dict(
        gate_a0_pass=all(r["pass"] for r in a0), gate_a3_pass=all(r["pass"] for r in a3),
        gate_a4_pass=all(r["pass"] for r in a4), gate_b2_pass=all(r["pass"] for r in b2),
        tolerances=dict(a_decades=A_TOL, b_median=B_MEDIAN, b_max=B_MAX, current_floor_a=FLOOR),
        b2_reference_options=B2_OPTIONS,
        a0=a0, a3=a3, a4=a4, b2=b2, seconds=round(time.time() - t_start, 1),
    )
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(summary, f, indent=1)
    for name in ("a0", "a3", "a4", "b2"):
        print(name.upper(), "PASS" if summary[f"gate_{name}_pass"] else "FAILED")
    for r in a0:
        print("A0", r["r_filament_nm"], r["l_disc_nm"], "median %.4f p95 %.3f" % (r["median"], r["p95"]))
    for r in a3 + a4:
        print("A3/A4", r["r_filament_nm"], r["l_disc_nm"], r["temperature_k"], "median %.4f p95 %.3f SET %.3f/%.3f RESET %.3f/%.3f" % (
            r["simplified_vs_original_median"], r["simplified_vs_original_p95"], r["set_v_original"], r["set_v_simplified"],
            r["reset_v_original"], r["reset_v_simplified"]))
    for r in b2:
        print("B2", r["temperature_k"], "median %.4f max %.4f pulse %d in_range %s" % (r["median_rel_error"], r["max_rel_error"], r["worst_pulse"], r["in_range"]))
    print("seconds", summary["seconds"])


if __name__ == "__main__":
    main()
