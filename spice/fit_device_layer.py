"""Fit the fast device layer from ngspice: the switching rate at each pulse voltage.

During a rectangular pulse the cell obeys one autonomous equation dn/dt = f(n)
(the voltage is constant). So the state after a pulse of width W is
``tau^-1(tau(n) + W)`` with ``tau(n) = integral dn / f(n)``, and pulses compose
exactly. This script measures f on a fine log grid of states with ngspice
(a DC sweep of the behavioural netlist, one run per pulse voltage, temperature
and device corner) and stores the integral tau.

Edges (1 ns) and read windows are left out of the fit. Gate B checks the
result against full ngspice transients that include them.

Fit history: two earlier fits tabulated the state after one pulse on a grid
of starting states (61 points, then about 500 after refinement). Both failed
gate B, because one pulse moves the state by under 1% before switching and the
interpolation error moved the switching pulse. Their gate B results are kept in
docs/devices/results/gate_b_attempt1.json and gate_b_attempt2.json.

Usage:
    python spice/fit_device_layer.py --out src/thermospike/devices/data/hfox_pulse_maps.json
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
sys.path.insert(0, HERE)

import pulse_train as P  # noqa: E402
from jart_tud_netlist import FUNCS, _params_block  # noqa: E402

N_MIN, N_MAX = 4e-3, 22.0
POINTS = 4001  # integration grid
STORE_EVERY = 5  # stored grid: every 5th point (801 points)
# Stay a little inside the bounds, where the rate goes to zero and tau diverges.
X_LO, X_HI = float(np.log(N_MIN * (1 + 1e-5))), float(np.log(N_MAX * (1 - 1e-5)))
CORNER_RADII = (40.5e-9, 45e-9, 49.5e-9)
CORNER_LENGTHS = (0.36, 0.40, 0.44)


def rate_sweep(job):
    """ngspice DC sweep of dn/dt at a fixed cell voltage over log states."""
    amplitude, t0, r, l = job
    step = float((X_HI - X_LO) / (POINTS - 1))
    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, "rate.txt")
        net = "\n".join([
            "* rate sweep",
            _params_block(r, l, N_MIN, N_MAX, t0),
            FUNCS,
            f"Vin a 0 DC {amplitude!r}",
            "Vx x 0 DC 0",
            "Bnd nd 0 V={exp(v(x))}",
            "Brt rt 0 V={rate(v(a),v(nd))}",
            ".control",
            "set wr_singlescale",
            "set wr_vecnames",
            "option numdgt=12",
            f"dc Vx {X_LO!r} {X_HI + step / 2!r} {step!r}",
            f"wrdata {out} v(rt)",
            "quit",
            ".endc",
            ".end",
            "",
        ])
        cir = os.path.join(tmp, "rate.cir")
        with open(cir, "w") as f:
            f.write(net)
        proc = subprocess.run(["ngspice", "-b", cir], capture_output=True, text=True, timeout=600)
        if not os.path.exists(out):
            raise RuntimeError(proc.stdout[-2000:] + proc.stderr[-2000:])
        data = np.genfromtxt(out, names=True)
    x = np.asarray(data["vx"] if "vx" in data.dtype.names else data[data.dtype.names[0]])
    f = np.asarray(data["vrt"])
    return x[:POINTS], f[:POINTS]


def rate_sweep_original(job, return_current=False):
    """Rate of the original JART VCM v1b var at fixed states (fixN mode, one DC point each).

    With ``return_current`` it returns the cell current instead (used at the read voltage).
    """
    amplitude, t0, r, l, osdi = job
    xs = np.linspace(X_LO, X_HI, POINTS)
    lines = [
        "* rate sweep, original model",
        f".model jart jart_vcm_1b_var rnew={r!r} rdet=45e-9 lnew={l!r} ldet=0.4 "
        f"Ndiscmax={N_MAX!r} Ndiscmin={N_MIN!r} Ninit=0.01 T0={t0!r} fixN=0.01",
        f"Vin a 0 DC {amplitude!r}",
        "N1 a s jart",
        "Vsense s 0 0",
        ".control",
        f"pre_osdi {osdi}",
        "option numdgt=15",
    ]
    for x in xs:
        lines += [f"altermod jart fixN={float(np.exp(x))!r}", "op", "print v(n1#ion) i(vsense)", "destroy all"]
    lines += ["quit", ".endc", ".end", ""]
    with tempfile.TemporaryDirectory() as tmp:
        cir = os.path.join(tmp, "rate.cir")
        with open(cir, "w") as f:
            f.write("\n".join(lines))
        proc = subprocess.run(["ngspice", "-b", cir], capture_output=True, text=True, timeout=300)
    vals = [float(line.split("=")[1]) for line in proc.stdout.splitlines() if line.strip().startswith("v(n1#ion)")]
    curr = [float(line.split("=")[1]) for line in proc.stdout.splitlines() if line.strip().startswith("i(vsense)")]
    if len(vals) != POINTS or len(curr) != POINTS:
        raise RuntimeError(f"expected {POINTS} operating points, got {len(vals)}:\n" + proc.stdout[-2000:])
    # dn/dt = -V(ion) / (A * lvar * q * zvo) / 1e26, Equation 1 of the original.
    area = np.pi * r * r
    k = 1.0 / (area * l * 1e-9 * 1.602176634e-19 * 2) / 1e26
    if return_current:
        return xs, np.array(curr)
    return xs, -k * np.array(vals)


def repair(x, f, sign, window=9):
    """Replace isolated failed operating points by interpolation in log rate.

    A point fails when its rate has the wrong sign, or when it differs from the
    median of its neighbours by more than a factor of 10 (a DC solve that
    converged to a different solution). Returns the repaired rate and the count.
    """
    g = sign * f
    lg = np.log(np.where(g > 0, g, np.nan))
    pad = window // 2
    padded = np.pad(lg, pad, mode="edge")
    med = np.array([np.nanmedian(padded[i:i + window]) for i in range(lg.size)])
    bad = ~np.isfinite(lg) | (np.abs(lg - med) > np.log(10.0))
    if bad.all():
        raise RuntimeError("no valid operating point")
    lg_fixed = lg.copy()
    lg_fixed[bad] = np.interp(x[bad], x[~bad], lg[~bad])
    return sign * np.exp(lg_fixed), int(bad.sum())


def tau_table(x, f, sign):
    """tau(x) = integral of n / f(n) dx, trapezoid on the log grid. ``sign`` is +1 for SET, -1 for RESET."""
    n = np.exp(x)
    rate = sign * f
    if np.any(rate <= 0):
        bad = int(np.sum(rate <= 0))
        raise RuntimeError(f"{bad} grid points with no motion in the pulse direction")
    integrand = n / rate
    tau = np.concatenate([[0.0], np.cumsum(0.5 * (integrand[1:] + integrand[:-1]) * np.diff(x))])
    return tau if sign > 0 else tau[-1] - tau  # tau grows in the direction of motion


def build(job):
    t0, r, l, osdi = job
    out = {}
    for name, amplitude, sign in (("set", P.SET_V, +1), ("reset", P.RESET_V, -1)):
        x, f = rate_sweep_original((amplitude, t0, r, l, osdi)) if osdi else rate_sweep((amplitude, t0, r, l))
        f, repaired = repair(x, f, sign) if osdi else (f, 0)
        tau = tau_table(x, f, sign)[::STORE_EVERY]
        out[name] = {"tau_s": [float(f"{v:.9e}") for v in tau], "repaired_points": repaired}
    if osdi:
        # Read conductance of the original at the read voltage: its electronic current
        # depends on temperature, which the simplified formula does not capture.
        x, i_read = rate_sweep_original((P.READ_V, t0, r, l, osdi), return_current=True)
        g = i_read / P.READ_V
        g, repaired = repair(x, g, +1)
        out["read_g_s"] = [float(f"{v:.9e}") for v in g[::STORE_EVERY]]
        out["read_repaired_points"] = repaired
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--osdi", help="compiled original JART VCM v1b var; fit from it instead of the simplified netlist")
    args = ap.parse_args()
    t0 = time.time()
    result = {
        "model": ("original JART VCM v1b var (OSDI), ngspice DC operating points with the state held"
                  if args.osdi else
                  "simplified JART VCM (Ntinas et al. 2023), ngspice behavioural netlist, DC rate sweeps"),
        "n_min": N_MIN,
        "n_max": N_MAX,
        "pulses": {
            "set": {"amplitude_v": P.SET_V, "width_s": P.SET_W},
            "reset": {"amplitude_v": P.RESET_V, "width_s": P.RESET_W},
            "read": {"amplitude_v": P.READ_V, "width_s": P.READ_W},
        },
        "log_n_grid": {"start": X_LO, "stop": X_HI, "points": len(range(0, POINTS, STORE_EVERY))},
        "nominal": {"r_filament_m": 45e-9, "l_disc_nm": 0.4, "by_temperature": {}},
        "corners_293k": [],
    }
    corners = [(r, l) for r in CORNER_RADII for l in CORNER_LENGTHS]
    jobs = [(t, 45e-9, 0.4, args.osdi) for t in P.TEMPERATURES] + [(293.0, r, l, args.osdi) for r, l in corners]
    res = []
    for job in jobs:  # one after another: parallel ngspice runs of the original stalled
        res.append(build(job))
        print("built", job[:3], round(time.time() - t0, 1), "s", flush=True)
    for t, m in zip(P.TEMPERATURES, res[: len(P.TEMPERATURES)]):
        result["nominal"]["by_temperature"][str(t)] = m
    for (r, l), m in zip(corners, res[len(P.TEMPERATURES):]):
        result["corners_293k"].append({"r_filament_m": r, "l_disc_nm": l, **m})
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(result, f)
    print("done", round(time.time() - t0, 1), "s")


if __name__ == "__main__":
    main()
