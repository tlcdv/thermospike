"""Fast device layer fitted from circuit simulation.

During a rectangular pulse the cell obeys one autonomous equation dn/dt = f(n),
so the state after a pulse of width W is ``tau^-1(tau(n) + W)`` with
``tau(n) = integral dn / f(n)``. ``spice/fit_device_layer.py`` measures f with
ngspice on a fine log grid of states, at each pulse voltage, at several ambient
temperatures and at the corners of device to device variability. This module
interpolates the result, so a network can program thousands of synapses without
solving the ODE. Gate B in ``docs/devices`` checks the layer against full
ngspice transients.

Two table formats exist. Fit 6 and later store ``log_dtdx``, the logarithm of
dt per unit log state on the grid, and integrate it exactly with the logarithm
linear inside each cell (``TimeTable``); they also store the change of log state
over one rise and one fall edge (``rise_dx``, ``fall_dx``). With edges, every
pulse is three sub steps in order: rise, plateau, fall. Older fits store
``tau_s`` (trapezoid rule, linear interpolation) and no edges; near switching
that rule moves the state slightly too little per pulse, and the error grows
over a train. Those tables are evaluated with the legacy formula, unchanged.

What each argument of the common interface does in this model:

* switching curve: the SET and RESET pulse voltages and their edges, measured;
* temperature: tables at 233, 273, 293, 310 and 358 K; between two of them the
  blend is linear and per sub step: the rise, the plateau and the fall each add
  the weighted sum of the two neighbouring tables' changes of log state at the
  current state (without edges, the whole train is one sub step); no
  extrapolation;
* device to device variability: tables at nine corners of filament radius and
  disc length at 293 K; each device draws a corner at random;
* read noise and conductance drift: not in the underlying model. Both are
  explicit assumptions with default zero, for stress tests only;
* radiation dose: accepted and ignored. TiN/HfO2/TiN cells showed no
  degradation up to 5 Grad(Si) under 1 MeV protons (He and Geer, MRS Proc. 1430,
  2012, doi:10.1557/opl.2012.1101). That is one study on single cells; heavy
  ions, thermal cycling and full arrays with their CMOS are untested.
"""

from __future__ import annotations

import json
import os
from typing import Optional

import numpy as np

from .base import OperatingConditions
from .jart_tud import JartTudVcm

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "hfox_pulse_maps.json")


def load_maps(path: str = DATA) -> dict:
    with open(path) as f:
        return json.load(f)


class TimeTable:
    """Exact time to move through log state, with log(dt/dx) linear inside each grid cell.

    ``log_dtdx`` is log(n / |dn/dt|) on the increasing log state grid ``lg``.
    ``direction`` is +1 when the pulse raises the state (SET) and -1 when it lowers
    it (RESET).

    The table is always integrated forward, in the direction of motion: a RESET table
    is stored on the mirrored grid (``-lg`` reversed) and ``change`` maps the state
    there and back. There is no cumulative time from one end of the grid. A start in
    cell ``i`` first takes the time left to the end of that cell, computed directly;
    whole cells are then skipped with a sparse table of cell time sums (entry ``k``
    holds the time through ``2**k`` consecutive cells, all positive, so no
    cancellation); the last partial cell is solved from its left edge. Rounding
    errors therefore stay relative to ``dt``, however slow the rest of the grid is.
    """

    def __init__(self, lg: np.ndarray, log_dtdx: np.ndarray, direction: int):
        lg = np.asarray(lg, float)
        a = np.asarray(log_dtdx, float)
        if lg.ndim != 1 or lg.shape != a.shape or lg.size < 2 or np.any(np.diff(lg) <= 0):
            raise ValueError("need an increasing grid and one log(dt/dx) value per grid point")
        self.direction = 1 if direction > 0 else -1
        if self.direction < 0:
            lg, a = -lg[::-1], a[::-1]
        self.lg = lg  # forward grid: the motion goes towards larger values
        self.a = a
        dx = np.diff(lg)
        self.b = np.diff(a) / dx
        with np.errstate(over="ignore"):
            self.g0 = np.exp(a[:-1])  # dt/dx at the left edge of each cell
        self.ncell = dx.size
        seg = self._seg(self.g0, self.b, dx)
        levels = [seg]
        k = 1
        while 2 ** k <= self.ncell:
            prev, half = levels[-1], 2 ** (k - 1)
            levels.append(prev[: self.ncell - 2 ** k + 1] + prev[half: half + self.ncell - 2 ** k + 1])
            k += 1
        self.sums = levels  # sums[k][i]: time from the left edge of cell i through 2**k cells

    @staticmethod
    def _seg(g0, b, d):
        """Time to cross a log state distance ``d`` from a point where dt/dx is ``g0``."""
        bd = b * d
        small = np.abs(bd) < 1e-9
        with np.errstate(over="ignore", invalid="ignore"):
            full = g0 * np.expm1(np.where(small, 0.0, bd)) / np.where(small, 1.0, b)
        return np.where(small, g0 * d * (1 + 0.5 * bd), full)

    @staticmethod
    def _inside(g, b, t):
        """Log state distance covered in time ``t`` from a point where dt/dx is ``g``."""
        z = b * t / g
        small = np.abs(z) < 1e-12
        with np.errstate(divide="ignore", invalid="ignore"):
            full = np.log1p(np.where(small, 0.0, z)) / np.where(small, 1.0, b)
        return np.where(small, (t / g) * (1 - 0.5 * z), full)

    def _fwd(self, x: np.ndarray, dt: np.ndarray):
        """Forward motion on the forward grid: (new state, change), each computed directly."""
        lg, nc = self.lg, self.ncell
        x = np.clip(x, lg[0], lg[-1])
        i = np.clip(np.searchsorted(lg, x, side="right") - 1, 0, nc - 1)
        b = self.b[i]
        with np.errstate(over="ignore"):
            g = np.exp(self.a[i] + b * (x - lg[i]))
        r0 = self._seg(g, b, lg[i + 1] - x)
        within = dt <= r0
        # Inside the start cell.
        d_in = np.minimum(self._inside(g, b, np.where(within, dt, 0.0)), lg[i + 1] - x)
        y_in = np.minimum(x + d_in, lg[i + 1])
        # Past the start cell: skip whole cells, then solve the last one from its left edge.
        rem = np.where(within, 0.0, dt - r0)
        cur = i + 1
        for k in range(len(self.sums) - 1, -1, -1):
            step = 2 ** k
            ok = cur + step <= nc
            s = self.sums[k][np.where(ok, cur, 0)]
            take = ok & (s <= rem) & ~within
            rem = np.where(take, rem - s, rem)
            cur = np.where(take, cur + step, cur)
        at_end = cur >= nc
        c = np.minimum(cur, nc - 1)
        tail = np.minimum(self._inside(self.g0[c], self.b[c], rem), lg[c + 1] - lg[c])
        y_out = np.where(at_end, lg[-1], np.minimum(lg[c] + tail, lg[c + 1]))
        d_out = np.where(at_end, lg[-1] - x, (lg[c] - x) + tail)
        y = np.maximum(np.where(within, y_in, y_out), x)
        d = np.maximum(np.where(within, d_in, d_out), 0.0)
        return y, d

    def _prepare(self, x, dt):
        x = np.asarray(x, float)
        dt = np.broadcast_to(np.asarray(dt, float), x.shape)
        if np.any(dt < 0):
            raise ValueError("time must be non negative")
        return x, dt

    def change(self, x, dt) -> np.ndarray:
        """Change of log state after time ``dt`` at the table's voltage, from log state ``x``.

        Computed without forming ``x + change``, so a change far below the spacing of
        float64 numbers near ``x`` keeps its relative precision. Never against the
        direction of motion; stops at the end of the grid. Use this, not
        ``advance(x, dt) - x``, when the change itself is needed.
        """
        x, dt = self._prepare(x, dt)
        if self.direction > 0:
            return self._fwd(x, dt)[1]
        return -self._fwd(-x, dt)[1]

    def advance(self, x, dt) -> np.ndarray:
        """Log state after time ``dt`` from log state ``x`` (clipped to the grid)."""
        x, dt = self._prepare(x, dt)
        if self.direction > 0:
            return self._fwd(x, dt)[0]
        return -self._fwd(-x, dt)[0]


class PulseMapDevice:
    """A population of HfOx cells programmed by identical SET and RESET pulses.

    Parameters
    ----------
    size:
        Number of devices.
    conditions:
        Ambient temperature and dose. Temperature must lie inside the measured
        range (233 to 358 K).
    variability:
        If true, each device draws one of the nine measured corners of filament
        radius and disc length. The corners were measured at 293 K only, so
        variability with a temperature other than 293 K is refused.
    read_noise_rel:
        Standard deviation of multiplicative Gaussian read noise. Assumption,
        not from the device model. Default 0.
    drift_per_decade:
        Relative conductance loss per decade of time since programming.
        Assumption, not from the device model. Default 0.
    seed:
        Seed of the generator that draws corners and read noise.
    """

    def __init__(
        self,
        size: int,
        conditions: Optional[OperatingConditions] = None,
        variability: bool = False,
        read_noise_rel: float = 0.0,
        drift_per_decade: float = 0.0,
        seed: Optional[int] = None,
        maps: Optional[dict] = None,
    ):
        self.maps = maps or load_maps()
        self.conditions = conditions or OperatingConditions()
        self.size = int(size)
        self.read_noise_rel = float(read_noise_rel)
        self.drift_per_decade = float(drift_per_decade)
        self.rng = np.random.default_rng(seed)
        self.n_min = float(self.maps["n_min"])
        self.n_max = float(self.maps["n_max"])
        self.read_v = float(self.maps["pulses"]["read"]["amplitude_v"])

        temps = sorted(float(t) for t in self.maps["nominal"]["by_temperature"])
        T = self.conditions.temperature_k
        if not temps[0] <= T <= temps[-1]:
            raise ValueError(f"temperature {T} K outside the measured range {temps[0]} to {temps[-1]} K")
        if variability and abs(T - 293.0) > 1e-9:
            raise ValueError("device variability was measured at 293 K only")

        # A table group is a list of (weight, time table, rise change, fall change) to blend.
        if variability:
            corners = self.maps["corners_293k"]
            pick = self.rng.integers(len(corners), size=self.size)
            self.corner = pick
            self._tables = {
                name: [[(1.0, *self._prep(c[name], name))] for c in corners] for name in ("set", "reset")
            }
            self._group = pick
            self._read = [[(1.0, np.log(np.asarray(c["read_g_s"])))] if "read_g_s" in c else None for c in corners]
            radius = np.array([corners[k]["r_filament_m"] for k in pick])
            length = np.array([corners[k]["l_disc_nm"] for k in pick])
        else:
            self.corner = None
            hi = min(t for t in temps if t >= T)
            lo = max(t for t in temps if t <= T)
            w = 0.0 if hi == lo else (T - lo) / (hi - lo)
            byt = self.maps["nominal"]["by_temperature"]
            key = {t: next(k for k in byt if float(k) == t) for t in (lo, hi)}
            self._tables = {
                name: [[(1 - w, *self._prep(byt[key[lo]][name], name)), (w, *self._prep(byt[key[hi]][name], name))]]
                for name in ("set", "reset")
            }
            self._group = np.zeros(self.size, dtype=int)
            if "read_g_s" in byt[key[lo]]:
                self._read = [[(1 - w, np.log(np.asarray(byt[key[lo]]["read_g_s"]))),
                               (w, np.log(np.asarray(byt[key[hi]]["read_g_s"])))]]
            else:
                self._read = [None]
            radius = np.full(self.size, self.maps["nominal"]["r_filament_m"])
            length = np.full(self.size, self.maps["nominal"]["l_disc_nm"])
        self.cells = JartTudVcm(radius, length, n_min=self.n_min, n_max=self.n_max, conditions=self.conditions)

    def _prep(self, m: dict, name: str):
        """One table: (exact time table or legacy (grid, tau), rise change, fall change)."""
        g = self.maps["log_n_grid"]
        lg = np.linspace(g["start"], g["stop"], g["points"])
        if "log_dtdx" in m:
            table = TimeTable(lg, np.asarray(m["log_dtdx"], float), +1 if name == "set" else -1)
            rise = np.asarray(m["rise_dx"], float) if "rise_dx" in m else None
            fall = np.asarray(m["fall_dx"], float) if "fall_dx" in m else None
            return table, rise, fall
        return (lg, np.asarray(m["tau_s"], float)), None, None

    def _legacy_change(self, table, x, dt):
        lg, tau = table
        order = np.argsort(tau)  # tau grows along the direction of motion
        return np.interp(np.interp(x, lg, tau) + dt, tau[order], lg[order]) - x

    def _step(self, name: str, x: np.ndarray, group: np.ndarray, count: np.ndarray) -> np.ndarray:
        """``count`` pulses on the log states ``x`` of devices in table groups ``group``."""
        width = float(self.maps["pulses"][name]["width_s"])
        g = self.maps["log_n_grid"]
        lg = np.linspace(g["start"], g["stop"], g["points"])
        lo, hi = np.log(self.n_min), np.log(self.n_max)
        out = np.empty_like(x)
        for gidx in np.unique(group):
            sel = group == gidx
            xs = x[sel].copy()
            cnt = count[sel]
            parts = [p for p in self._tables[name][gidx] if p[0]]
            edges = all(p[2] is not None and p[3] is not None for p in parts)
            if not edges:
                # No edges: pulses compose, so all of them go in one step.
                inc = np.zeros(xs.size)
                for w, table, _, _ in parts:
                    if isinstance(table, TimeTable):
                        inc += w * table.change(xs, cnt * width)
                    else:
                        inc += w * self._legacy_change(table, xs, cnt * width)
                out[sel] = np.clip(xs + inc, lo, hi)
                continue
            # With edges: rise, plateau, fall, pulse by pulse. Each sub step adds the
            # weighted sum of the neighbouring tables' changes at the current state.
            for k in range(int(cnt.max())):
                act = cnt > k
                y = xs[act]
                y = y + sum(w * np.interp(y, lg, rise) for w, _, rise, _ in parts)
                y = y + sum(w * table.change(y, width) for w, table, _, _ in parts)
                y = y + sum(w * np.interp(y, lg, fall) for w, _, _, fall in parts)
                xs[act] = np.clip(y, lo, hi)
            out[sel] = xs
        return out

    def _apply(self, name: str, state, pulses) -> np.ndarray:
        state = np.asarray(state, float).copy()
        pulses = np.broadcast_to(np.asarray(pulses, int), state.shape)
        if np.any(pulses < 0):
            raise ValueError("pulse counts must be non negative")
        act = pulses > 0
        if act.any():
            x = np.log(np.clip(state[act], self.n_min, self.n_max))
            state[act] = np.exp(self._step(name, x, self._group[act], pulses[act]))
        return state

    def potentiate(self, state, pulses=1) -> np.ndarray:
        """State after ``pulses`` SET pulses (raises the conductance)."""
        return self._apply("set", state, pulses)

    def depress(self, state, pulses=1) -> np.ndarray:
        """State after ``pulses`` RESET pulses (lowers the conductance)."""
        return self._apply("reset", state, pulses)

    def conductance(self, state, age_s: float = 0.0) -> np.ndarray:
        """Read conductance [S] at the read voltage, with the optional assumed noise and drift."""
        state = np.asarray(state, float)
        if all(r is not None for r in self._read):
            # Read conductance measured on the original model (temperature dependent).
            g_grid = self.maps["log_n_grid"]
            lg = np.linspace(g_grid["start"], g_grid["stop"], g_grid["points"])
            x = np.log(np.clip(state, self.n_min, self.n_max))
            group = np.broadcast_to(self._group, x.shape) if x.shape == self._group.shape else np.zeros(x.shape, int)
            logg = np.zeros(x.shape)
            for gidx in np.unique(group):
                sel = group == gidx
                for w, table in self._read[gidx]:
                    if w:
                        logg[sel] += w * np.interp(x[sel], lg, table)
            g = np.exp(logg)
        else:
            g = np.asarray(self.cells.conductance(state, self.read_v), float)
        if self.drift_per_decade and age_s > 1.0:
            g = g * max(0.0, 1.0 - self.drift_per_decade * np.log10(age_s))
        if self.read_noise_rel:
            g = g * (1.0 + self.read_noise_rel * self.rng.standard_normal(g.shape))
        return g
