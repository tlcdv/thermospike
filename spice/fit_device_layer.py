"""Fit the fast device layer from ngspice: the switching rate at each pulse voltage.

During a rectangular pulse the cell obeys one autonomous equation dn/dt = f(n)
(the voltage is constant). So the state after a pulse of width W is
``tau^-1(tau(n) + W)`` with ``tau(n) = integral dn / f(n)``. This script
measures f on a fine log grid of states with ngspice, one sweep per pulse
voltage, temperature and device corner.

Without --osdi (fit 3) f comes from DC sweeps of the simplified behavioural
netlist, and the script stores tau (trapezoid rule) as ``tau_s``.

With --osdi (fit 6 and later) f comes from operating points of the original
model with the state held, and the script stores ``log_dtdx``, the logarithm of
dt per unit log state, on every fifth grid point; the fast layer integrates it
exactly with the logarithm linear inside each cell. It also stores the change of
log state over one rise and one fall edge. Each edge is a staircase of
EDGE_LEVELS equal voltage steps at the midpoint voltages (``--edge-levels``
changes the count), chained on the full grid. The read window and the gaps at
0 V are left out of the layer. Failed operating points (see ``repair``) are
interpolated and counted per table.
Before writing, ``check_tables`` asserts that every stored change goes in the
direction of the pulse and that the plateau map keeps the order of states.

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
import warnings

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
sys.path.insert(0, HERE)

import pulse_train as P  # noqa: E402
from jart_tud_netlist import FUNCS, _params_block  # noqa: E402
from thermospike.devices.fitted import TimeTable  # noqa: E402

N_MIN, N_MAX = 4e-3, 22.0
POINTS = 4001  # integration grid
STORE_EVERY = 5  # stored grid: every 5th point (801 points)
EDGE_LEVELS = 32  # voltage steps per edge (16 failed the convergence check, see the 2026-12-22 addendum)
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


BATCH = 500  # states per ngspice run of the original
SPLIT = 100  # states per run after a batch timed out twice
RUN_TIMEOUT_S = 60


def _operating_points(amplitude, t0, r, l, osdi, xs):
    """V(ion) and cell current of the original at the log states ``xs`` (one ngspice run)."""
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
        proc = subprocess.run(["ngspice", "-b", cir], capture_output=True, text=True, timeout=RUN_TIMEOUT_S)
    vals = [float(line.split("=")[1]) for line in proc.stdout.splitlines() if line.strip().startswith("v(n1#ion)")]
    curr = [float(line.split("=")[1]) for line in proc.stdout.splitlines() if line.strip().startswith("i(vsense)")]
    if len(vals) != len(xs) or len(curr) != len(xs):
        raise RuntimeError(f"expected {len(xs)} operating points, got {len(vals)}:\n" + proc.stdout[-2000:])
    return np.array(vals), np.array(curr)


def _points_with_retry(amplitude, t0, r, l, osdi, xs):
    """One batch; on a timeout retry once, then split into blocks of SPLIT states, then raise."""
    for _ in range(2):
        try:
            return _operating_points(amplitude, t0, r, l, osdi, xs)
        except subprocess.TimeoutExpired:
            print(f"timeout at {amplitude} V, {t0} K, log n {xs[0]:.4f} to {xs[-1]:.4f}", flush=True)
    parts = []
    for k in range(0, len(xs), SPLIT):
        block = xs[k:k + SPLIT]
        try:
            parts.append(_operating_points(amplitude, t0, r, l, osdi, block))
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError(f"ngspice timed out at {amplitude} V, {t0} K, r {r}, l {l}, "
                               f"log n {block[0]:.4f} to {block[-1]:.4f}") from exc
    return np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])


def rate_sweep_original(job, return_current=False):
    """Rate of the original JART VCM v1b var at fixed states (fixN mode, one DC point each).

    The states run in batches of BATCH, one ngspice run each, one after another.
    With ``return_current`` it returns the cell current instead (used at the read voltage).
    """
    amplitude, t0, r, l, osdi = job
    xs = np.linspace(X_LO, X_HI, POINTS)
    vals, curr = [], []
    for k in range(0, POINTS, BATCH):
        v, c = _points_with_retry(amplitude, t0, r, l, osdi, xs[k:k + BATCH])
        vals.append(v)
        curr.append(c)
    vals, curr = np.concatenate(vals), np.concatenate(curr)
    # dn/dt = -V(ion) / (A * lvar * q * zvo) / 1e26, Equation 1 of the original.
    area = np.pi * r * r
    k = 1.0 / (area * l * 1e-9 * 1.602176634e-19 * 2) / 1e26
    if return_current:
        return xs, curr
    return xs, -k * vals


class NoValidPoint(RuntimeError):
    """No operating point of a sweep moves the state in the pulse direction."""


JUMP = float(np.log(1e10))  # nats between neighbouring grid points that mark a run of failed points
MAX_FLAGGED = 0.05  # largest flagged fraction of a sweep before the fit stops


def repair(x, f, sign, window=9, jump=JUMP):
    """Replace failed operating points by interpolation in log rate.

    At RESET voltages some operating points return a rate many decades below
    their neighbours, often for several neighbouring states at once. The cause is
    not established. An independent review run on 2026-12-22 found none of these
    points when the operating points used tight DC options (``.options
    reltol=1e-9 abstol=1e-18 vntol=1e-20 gmin=1e-15``), while this script runs
    with ngspice default tolerances (reltol 1e-3, vntol 1e-6 V) and V(ion), which
    carries the rate, is about 1e-15 V. So the points are most likely a DC
    solution accepted too early under loose tolerances, not a second physical
    branch. Those numbers come from the review and are not yet reproduced by a
    committed script. This function is a guard: it cannot see the smaller errors
    that default tolerances also leave, and the next fit should use tight
    operating point options instead.

    On the full grid the true log rate never steps by more than a few nats between
    neighbours, while a run of failed points starts with a drop of more than
    ``jump`` and ends with a rise of more than ``jump``. Rule, in this order:

    1. A point whose rate is zero or has the wrong sign is invalid.
    2. Over the valid points in order, a step below ``-jump`` opens a run. The
       run closes at the first later step above ``+jump`` that lands no more
       than ``jump`` below the last valid point before the run; every point in between
       is flagged. (A run can hold points on two low levels, so a rise from the
       deeper to the shallower one must not close it.) A run that opens and
       never closes, or a rise of more than ``jump`` with no run open, raises
       RuntimeError with its location.
    3. Of the remaining valid points, one that differs from the median of its
       ``window`` neighbours by more than a factor of 10 is flagged (an isolated
       solve that converged elsewhere).
    4. Invalid and flagged points are interpolated in log rate.

    Raises ``NoValidPoint`` if no point is valid, and RuntimeError if more than
    ``MAX_FLAGGED`` of the sweep needed repair or a step above ``jump / 2`` is
    left. Returns (repaired rate, repaired point count, longest run of
    consecutive repaired points).
    """
    x = np.asarray(x, float)
    g = sign * np.asarray(f, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        lf = np.log(np.where(g > 0, g, np.nan))
    valid = np.isfinite(lf)
    if not valid.any():
        raise NoValidPoint("no valid operating point")
    bad = ~valid
    idx = np.flatnonzero(valid)
    steps = np.diff(lf[idx])
    open_at, ref = None, None
    for j, st in enumerate(steps):
        if open_at is None:
            if st < -jump:
                open_at, ref = j + 1, lf[idx[j]]
            elif st > jump:
                raise RuntimeError(f"rise of {st:.1f} nats with no failed run open, at grid point {idx[j + 1]} "
                                   f"(log n {x[idx[j + 1]]:.5f})")
        elif st > jump and lf[idx[j + 1]] >= ref - jump:
            bad[idx[open_at:j + 1]] = True
            open_at = None
    if open_at is not None:
        raise RuntimeError(f"failed run opens at grid point {idx[open_at]} (log n {x[idx[open_at]]:.5f}) "
                           "and never closes")
    keep = np.where(bad, np.nan, lf)
    pad = window // 2
    padded = np.pad(keep, pad, mode="edge")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all NaN windows give NaN
        med = np.array([np.nanmedian(padded[i:i + window]) for i in range(lf.size)])
    bad |= ~bad & np.isfinite(med) & (np.abs(lf - med) > np.log(10.0))
    if bad.mean() > MAX_FLAGGED:
        raise RuntimeError(f"{int(bad.sum())} of {bad.size} points need repair (more than {MAX_FLAGGED:.0%})")
    fixed = lf.copy()
    if bad.any():
        fixed[bad] = np.interp(x[bad], x[~bad], lf[~bad])
    worst = float(np.max(np.abs(np.diff(fixed)))) if fixed.size > 1 else 0.0
    if worst > jump / 2:
        k = int(np.argmax(np.abs(np.diff(fixed))))
        raise RuntimeError(f"step of {worst:.1f} nats left after repair at grid point {k} (log n {x[k]:.5f})")
    longest, run = 0, 0
    for b in bad:
        run = run + 1 if b else 0
        longest = max(longest, run)
    return sign * np.exp(fixed), int(bad.sum()), int(longest)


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


def edge_changes(t0, r, l, osdi, amplitude, sign, levels=EDGE_LEVELS):
    """Change of log state over one rise and one fall edge, on the full grid.

    Each edge is a staircase of ``levels`` equal voltage steps at the midpoint
    voltages, each lasting ``P.EDGE / levels``. Returns (x grid, rise change, fall
    change, voltages of levels with no point moving in the pulse direction,
    repaired point count per level with None for a skipped level).
    """
    tables, skipped, repaired = [], [], []
    for k in range(levels):
        v = amplitude * (k + 0.5) / levels
        x, f = rate_sweep_original((v, t0, r, l, osdi))
        try:
            f, count, _ = repair(x, f, sign)
        except NoValidPoint:
            skipped.append(float(v))  # no motion in the pulse direction at this voltage
            repaired.append(None)
            continue
        repaired.append(count)
        tables.append(TimeTable(x, np.log(np.exp(x) / (sign * f)), sign))
    dt = P.EDGE / levels

    def chain(order):
        y, d = x.copy(), np.zeros_like(x)
        for tab in order:
            d += tab.change(y, dt)
            y = tab.advance(y, dt)
        return d

    return x, chain(tables), chain(tables[::-1]), skipped, repaired


SIGN_NOISE = 1e-12  # rounding noise allowed on a change against the direction of motion


def check_tables(out, width):
    """Fit time checks on the stored tables: every change goes the right way, the plateau keeps order."""
    lg = np.linspace(X_LO, X_HI, POINTS)[::STORE_EVERY]
    for name, sign in (("set", +1), ("reset", -1)):
        m = out[name]
        tab = TimeTable(lg, np.asarray(m["log_dtdx"]), sign)
        plateau = tab.change(lg, width[name])
        for what, d in (("plateau", plateau), ("rise", np.asarray(m["rise_dx"])), ("fall", np.asarray(m["fall_dx"]))):
            wrong = sign * d < -SIGN_NOISE
            if wrong.any():
                k = int(np.argmax(wrong))
                raise RuntimeError(f"{name} {what} change against the direction of motion at {int(wrong.sum())} "
                                   f"points, first at log n {lg[k]:.5f}: {d[k]:.3e}")
        moved = tab.advance(lg, width[name])
        if np.any(np.diff(moved) < -SIGN_NOISE):
            raise RuntimeError(f"{name} plateau map does not keep the order of states")


def build(job, levels=EDGE_LEVELS):
    t0, r, l, osdi = job
    out = {}
    for name, amplitude, sign in (("set", P.SET_V, +1), ("reset", P.RESET_V, -1)):
        x, f = rate_sweep_original((amplitude, t0, r, l, osdi)) if osdi else rate_sweep((amplitude, t0, r, l))
        if osdi:
            f, repaired, longest = repair(x, f, sign)
            log_dtdx = np.log(np.exp(x) / (sign * f))
            _, rise, fall, skipped, edge_repaired = edge_changes(t0, r, l, osdi, amplitude, sign, levels)
            out[name] = {
                "log_dtdx": [float(f"{v:.9e}") for v in log_dtdx[::STORE_EVERY]],
                "rise_dx": [float(f"{v:.9e}") for v in rise[::STORE_EVERY]],
                "fall_dx": [float(f"{v:.9e}") for v in fall[::STORE_EVERY]],
                "repaired_points": repaired,
                "repaired_longest_run": longest,
                "edge_repaired_points": edge_repaired,
                "edge_levels_skipped_v": skipped,
            }
        else:
            tau = tau_table(x, f, sign)[::STORE_EVERY]
            out[name] = {"tau_s": [float(f"{v:.9e}") for v in tau], "repaired_points": 0}
    if osdi:
        check_tables(out, {"set": P.SET_W, "reset": P.RESET_W})
        # Read conductance of the original at the read voltage: its electronic current
        # depends on temperature, which the simplified formula does not capture.
        x, i_read = rate_sweep_original((P.READ_V, t0, r, l, osdi), return_current=True)
        g = i_read / P.READ_V
        g, repaired, longest = repair(x, g, +1)
        out["read_g_s"] = [float(f"{v:.9e}") for v in g[::STORE_EVERY]]
        out["read_repaired_points"] = repaired
        out["read_repaired_longest_run"] = longest
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--osdi", help="compiled original JART VCM v1b var; fit from it instead of the simplified netlist")
    ap.add_argument("--edge-levels", type=int, default=EDGE_LEVELS, help="voltage steps per edge (with --osdi)")
    args = ap.parse_args()
    t0 = time.time()
    result = {
        "model": ("original JART VCM v1b var (OSDI), ngspice DC operating points with the state held; "
                  f"exact time integral, edges as {args.edge_levels} step staircases"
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
    if args.osdi:
        result["edge_levels"] = args.edge_levels
    corners = [(r, l) for r in CORNER_RADII for l in CORNER_LENGTHS]
    jobs = [(t, 45e-9, 0.4, args.osdi) for t in P.TEMPERATURES] + [(293.0, r, l, args.osdi) for r, l in corners]
    res = []
    for job in jobs:  # one after another: parallel ngspice runs of the original stalled
        res.append(build(job, args.edge_levels))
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
