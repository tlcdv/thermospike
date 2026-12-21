"""Fast device layer fitted from circuit simulation.

During a rectangular pulse the cell obeys one autonomous equation dn/dt = f(n),
so the state after a pulse of width W is ``tau^-1(tau(n) + W)`` with
``tau(n) = integral dn / f(n)``, and any number of pulses composes exactly.
``spice/fit_device_layer.py`` measures f with ngspice on a fine log grid of
states, at each pulse voltage, at several ambient temperatures and at the
corners of device to device variability, and stores tau. This module
interpolates tau, so a network can program thousands of synapses without
solving the ODE. Edges and read windows are left out; gate B in
``docs/devices`` checks the layer against full ngspice transients.

What each argument of the common interface does in this model:

* switching curve: tau for the SET and RESET pulse voltages, measured;
* temperature: tau at 233, 273, 293, 310 and 358 K; between two of them the
  change in log state is blended linearly; no extrapolation;
* device to device variability: tau at nine corners of filament radius and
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

        # A table is a list of (weight, log grid, change of log state per pulse) to blend.
        if variability:
            corners = self.maps["corners_293k"]
            pick = self.rng.integers(len(corners), size=self.size)
            self.corner = pick
            self._tables = {
                name: [[(1.0, *self._prep(c[name]))] for c in corners] for name in ("set", "reset")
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
                name: [[(1 - w, *self._prep(byt[key[lo]][name])), (w, *self._prep(byt[key[hi]][name]))]]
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

    def _prep(self, m: dict):
        g = self.maps["log_n_grid"]
        lg = np.linspace(g["start"], g["stop"], g["points"])
        return lg, np.asarray(m["tau_s"], float)

    def _step(self, name: str, x: np.ndarray, group: np.ndarray, count: np.ndarray) -> np.ndarray:
        """``count`` pulses on the log states ``x`` of devices in table groups ``group``."""
        width = float(self.maps["pulses"][name]["width_s"])
        out = np.empty_like(x)
        for gidx in np.unique(group):
            sel = group == gidx
            xs = np.clip(x[sel], None, None)
            inc = np.zeros(int(sel.sum()))
            for w, lg, tau in self._tables[name][gidx]:
                if not w:
                    continue
                # tau grows along the direction of motion (up for SET, down for RESET).
                order = np.argsort(tau)
                t_now = np.interp(xs, lg, tau)
                t_end = t_now + count[sel] * width
                x_end = np.interp(t_end, tau[order], lg[order])
                inc += w * (x_end - xs)
            out[sel] = xs + inc
        return np.clip(out, np.log(self.n_min), np.log(self.n_max))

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
