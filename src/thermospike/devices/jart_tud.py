"""Simplified JART VCM model of a filamentary HfOx memristive cell.

Oxygen vacancies move under the applied field and set the vacancy
concentration ``n`` of a thin disc next to the active electrode (the state).
Electrons carry the read current. This is the "ions write, electrons read"
device family.

The equations and fitted coefficients follow the simplified JART VCM model of
V. Ntinas, D. Patel, Y. Wang, I. Messaris, V. Rana, S. Menzel, A. Ascoli and
R. Tetzlaff, "A Simplified Variability-Aware VCM Memristor Model for Efficient
Circuit Simulation", SMACD 2023, doi:10.1109/SMACD58065.2023.10192107. That
model approximates the current of the JART VCM v1b var model (C. Bengel et
al., IEEE TCAS-I 67(12), 4618-4630, 2020, doi:10.1109/TCSI.2020.3018502) with
an explicit formula and keeps its ionic state equation. The code here is an
independent implementation of the published equations. Cite both papers when
you use it.

Units: voltages in V, currents in A, the state ``n`` in 10^26 m^-3, the
filament radius in m, the disc length in nm, temperatures in K.

Known limits, stated so nobody reads more into the model than it holds:

* Cycle to cycle variability of the original v1b var model is not modelled.
  Device to device variability is modelled through the filament radius and the
  disc length, inside the ranges the authors fitted (radius 40.5 to 49.5 nm,
  disc length 0.36 to 0.44 nm).
* Read noise is not modelled.
* Ambient temperature enters only through the Arrhenius term of the ionic
  hopping (``T = T0 + Joule heating``). The fitted electronic current formula
  was fitted at 293 K and does not change with temperature.
* Radiation dose has no effect (see ``OperatingConditions``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Optional, Union

import numpy as np

from .base import OperatingConditions

ArrayLike = Union[float, np.ndarray]

# Physical constants as used by the published model.
Q = 1.602e-19  # elementary charge [C]
KB = 1.3807e-23  # Boltzmann constant [J/K]
ZVO = 2  # oxygen vacancy charge number


@dataclass(frozen=True)
class JartTudParameters:
    """Physical parameters of the cell, with the published nominal values."""

    nplug: float = 20.0  # vacancy concentration in the plug [1e26 m^-3]
    a: float = 0.25e-9  # ion hopping distance [m]
    ny0: float = 2e13  # attempt frequency [Hz]
    dwa: float = 1.35  # activation energy [eV]
    rth0: float = 15.72e6  # thermal resistance of the oxide [K/W]
    rdet: float = 45e-9  # nominal filament radius [m]
    lcell: float = 3.0  # length of disc plus plug [nm]
    ldet: float = 0.4  # nominal disc length [nm]
    rtheff_scaling: float = 0.27  # thermal resistance scaling for RESET
    r_series_tiox: float = 650.0  # series resistance of the TiOx layer [Ohm]
    r0: float = 719.2437  # line resistance at zero current [Ohm]
    rth_line: float = 90471.47  # thermal resistance of the lines
    alpha_line: float = 3.92e-3  # temperature coefficient of the lines [1/K]
    un: float = 4e-6  # electron mobility [m^2/Vs]
    nd_min_ref: float = 4e-3  # normalisation constant of the current formula
    delta_r: float = 0.1  # relative spread that defines d_r
    delta_l: float = 0.1  # relative spread that defines d_l


# Coefficients of the explicit current formula (Ntinas et al. 2023).
POS = dict(
    p5_1=1.3769e-03, p5_2=8.1819e-02, Dp5_1_r=2.3087e-04, Dp5_1_l=1.3293e-07,
    p6_0=1.9687e-01, p6_1=-2.1833e-02, Dp6_0_r=2.6129e-02,
    p7_0=-9.7606e01, p7_1=7.8250e00, p7_2=9.9296e01, p7_3=7.1092e-02,
    Dp7_0_r=-7.4338e-01, Dp7_0_r2=1.1713e-01, Dp7_2_r=6.9547e-01,
    Dp7_2_r2=-1.3724e-01, Dp7_2_l_r=-9.0456e-03, Dp7_2_l_r2=-1.2221e-03,
    Dp7_0_l=2.4377e00, Dp7_2_l=-2.3728e00,
    p8_0=1.1713e-01, p8_1=8.1370e-02, Dp8_0_l=-3.8320e-03,
    p10_0=9.7733e-01, p10_1=3.5214e-02, p10_2=1.2856e-02, Dp10_0_l=5.9623e-05,
    p11_0=9.4207e-01, p11_1=3.8953e-02, p11_2=2.3436e-02, Dp11_0_l=-6.7239e-04,
)
NEG = dict(
    p1_0=1.1830e00, p1_1=-2.7034e-03, p1_2=-4.5379e-06, p1_3=9.9115e-01,
    p1_4=4.4093e-01, Dp1_0_r=-6.2246e-02, Dp1_1_r=-1.8077e-04,
    Dp1_2_r=1.7313e-04, Dp1_3_r=5.7155e-03, Dp1_4_r=-9.7198e-04,
    Dp1_0_l=1.1419e-01, Dp1_1_l=-2.0831e-04, Dp1_2_l=-8.9677e-05,
    Dp1_3_l=-2.3237e-02, Dp1_4_l=-1.8507e-03,
    p2_0=-2.5955e03,
    p3_0=6.8845e00, p3_1=-5.8995e-01, Dp3_0_r=1.2536e-01, Dp3_1_r=6.5498e-02,
    Dp3_0_l=2.5983e-01, Dp3_1_l=8.5666e-02,
    p4_0=2.5890e03, p4_1=-2.9537e00, p4_2=-5.4031e-01, Dp4_1_r=8.2522e-02,
    Dp4_1_l=-7.2255e-02,
    p5_1=6.4705e-04, p5_2=5.1529e-05, Dp5_1_r=1.5169e-05, Dp5_2_r=6.7042e-07,
    Dp5_2_r2=1.0756e-06, Dp5_1_l=1.3260e-06,
    p7_0=1.1708e-01, Dp7_0_r=4.8662e-04, Dp7_0_l=3.7351e-03,
    p9_0=3.9052e00, p9_1=9.6130e00, p9_2=-4.5637e-01, p9_3=1.4310e00,
    Dp9_0_r=-5.4723e-01, Dp9_3_r=3.6000e-01, Dp9_0_l=3.6802e-02,
    p10_0=4.6925e-01, p10_1=3.4731e00, p10_2=-1.1871e00, p10_3=5.6947e-01,
    Dp10_1_r=1.1444e-02,
    p11_0=1.0667e01, p11_1=1.2812e-01, p11_2=7.4414e-01, p11_3=4.2381e-01,
    Dp11_0_r=3.6290e-01,
)


def _variability_coefficients(d_r: np.ndarray, d_l: np.ndarray) -> dict:
    """Coefficients of the current formula after the d_r, d_l corrections."""
    P, N = POS, NEG
    c = {}
    c["p5_0p"] = P["p5_1"] + P["Dp5_1_r"] * d_r + P["Dp5_1_l"] * d_l
    c["p5_1p"] = c["p5_0p"]
    c["p6_0p"] = P["p6_0"] + P["Dp6_0_r"] * d_r
    c["p7_0p"] = P["p7_0"] + P["Dp7_0_r"] * d_r + P["Dp7_0_r2"] * d_r**2 + P["Dp7_0_l"] * d_l
    dp72l = P["Dp7_2_l"] + P["Dp7_2_l_r"] * d_r + P["Dp7_2_l_r2"] * d_r**2
    c["p7_2p"] = P["p7_2"] + P["Dp7_2_r"] * d_r + P["Dp7_2_r2"] * d_r**2 + dp72l * d_l
    c["p8_0p"] = P["p8_0"] + P["Dp8_0_l"] * d_l
    c["p10_0p"] = P["p10_0"] + P["Dp10_0_l"] * d_l
    c["p11_0p"] = P["p11_0"] + P["Dp11_0_l"] * d_l
    for k in range(5):
        c[f"p1_{k}n"] = N[f"p1_{k}"] + N[f"Dp1_{k}_r"] * d_r + N[f"Dp1_{k}_l"] * d_l
    c["p3_0n"] = N["p3_0"] + N["Dp3_0_r"] * d_r + N["Dp3_0_l"] * d_l
    c["p3_1n"] = N["p3_1"] + N["Dp3_1_r"] * d_r + N["Dp3_1_l"] * d_l
    c["p4_1n"] = N["p4_1"] + N["Dp4_1_r"] * d_r + N["Dp4_1_l"] * d_l
    c["p5_1n"] = N["p5_1"] + N["Dp5_1_r"] * d_r + N["Dp5_1_l"] * d_l
    c["p5_2n"] = N["p5_2"] + N["Dp5_2_r"] * d_r + N["Dp5_2_r2"] * d_r**2
    c["p7_0n"] = N["p7_0"] + N["Dp7_0_r"] * d_r + N["Dp7_0_l"] * d_l
    c["p9_0n"] = N["p9_0"] + N["Dp9_0_r"] * d_r + N["Dp9_0_l"] * d_l
    c["p9_3n"] = N["p9_3"] + N["Dp9_3_r"] * d_r
    c["p10_1n"] = N["p10_1"] + N["Dp10_1_r"] * d_r
    c["p11_0n"] = N["p11_0"] + N["Dp11_0_r"] * d_r
    return c


def _current(v: np.ndarray, n: np.ndarray, c: dict, nd_min_ref: float) -> np.ndarray:
    """Explicit current formula I(v, n); works elementwise on broadcast arrays."""
    P, N = POS, NEG
    x = np.log(np.maximum(n, 1e-30) / nd_min_ref)
    # V > 0 branch (RESET polarity): only the generalised logistic part.
    p5 = c["p5_0p"] - c["p5_1p"] * np.exp(-P["p5_2"] * v)
    p6 = c["p6_0p"] + P["p6_1"] * v
    p7 = c["p7_0p"] + P["p7_1"] * v + c["p7_2p"] * np.exp(-P["p7_3"] * v)
    p8 = c["p8_0p"] + P["p8_1"] * v
    p10 = c["p10_0p"] + P["p10_1"] * v + P["p10_2"] * v**2
    p11 = c["p11_0p"] + P["p11_1"] * v + P["p11_2"] * v**2
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        i_pos = p5 / (p6 + p7 * (p8 * np.exp(x)) ** (-p10)) ** (1.0 / p11)
        # V <= 0 branch (SET polarity): exponential-linear part plus logistic part.
        q1 = c["p1_0n"] * (c["p1_1n"] * v + c["p1_2n"] * v**2) / (1 + c["p1_3n"] * v + c["p1_4n"] * v**2)
        q3 = c["p3_0n"] + c["p3_1n"] * v
        q4 = N["p4_0"] - c["p4_1n"] * np.exp(-N["p4_2"] * v)
        q5 = c["p5_1n"] * v + c["p5_2n"] * v**2
        q9 = c["p9_0n"] + (N["p9_1"] - c["p9_0n"]) / (1 + np.exp((v - N["p9_2"]) / c["p9_3n"]))
        q10 = N["p10_0"] + (c["p10_1n"] - N["p10_0"]) / (1 + np.exp((v - N["p10_2"]) / N["p10_3"]))
        q11 = 1.0 / (c["p11_0n"] + (N["p11_1"] - c["p11_0n"]) / (1 + np.exp((v - N["p11_2"]) / N["p11_3"])))
        i_neg = q1 * (N["p2_0"] * (np.exp((x - q3) / q4) - 1) + (x - q3))
        i_neg = i_neg + q5 / (1 + c["p7_0n"] * np.exp(x - q9) ** (-q10)) ** (1.0 / q11)
    return np.where(v > 0, i_pos, i_neg)


class JartTudVcm:
    """A population of HfOx VCM cells (vectorised over devices).

    Parameters
    ----------
    r_filament:
        Filament radius per device [m]. Scalar or array.
    l_disc:
        Disc length per device [nm]. Scalar or array.
    n_min, n_max:
        Bounds of the state [1e26 m^-3].
    conditions:
        Ambient temperature and radiation dose.
    """

    def __init__(
        self,
        r_filament: ArrayLike = 45e-9,
        l_disc: ArrayLike = 0.4,
        n_min: float = 4e-3,
        n_max: float = 22.0,
        conditions: Optional[OperatingConditions] = None,
        params: Optional[JartTudParameters] = None,
    ):
        self.params = params or JartTudParameters()
        self.conditions = conditions or OperatingConditions()
        r, l = np.broadcast_arrays(np.asarray(r_filament, float), np.asarray(l_disc, float))
        self.r_filament = np.array(r, dtype=float)
        self.l_disc = np.array(l, dtype=float)
        if np.any(self.r_filament < 40.5e-9 * (1 - 1e-9)) or np.any(self.r_filament > 49.5e-9 * (1 + 1e-9)):
            raise ValueError("filament radius outside the fitted range 40.5 to 49.5 nm")
        if np.any(self.l_disc < 0.36 * (1 - 1e-9)) or np.any(self.l_disc > 0.44 * (1 + 1e-9)):
            raise ValueError("disc length outside the fitted range 0.36 to 0.44 nm")
        if not 0 < n_min < n_max:
            raise ValueError("need 0 < n_min < n_max")
        self.n_min = float(n_min)
        self.n_max = float(n_max)
        p = self.params
        self.d_r = (self.r_filament - p.rdet) / (p.delta_r * p.rdet)
        self.d_l = (self.l_disc - p.ldet) / (p.delta_l * p.ldet)
        self._c = _variability_coefficients(self.d_r, self.d_l)

    @property
    def shape(self):
        return self.r_filament.shape

    def current(self, v: ArrayLike, n: ArrayLike) -> np.ndarray:
        """Device current [A] at voltage ``v`` across the cell and state ``n``."""
        return _current(np.asarray(v, float), np.asarray(n, float), self._c, self.params.nd_min_ref)

    def conductance(self, n: ArrayLike, v_read: float = -0.2) -> np.ndarray:
        """Chord conductance I/V [S] at a small read voltage."""
        if v_read == 0:
            raise ValueError("read voltage must be nonzero")
        return self.current(v_read, n) / v_read

    def dn_dt(self, v: ArrayLike, n: ArrayLike) -> np.ndarray:
        """Rate of change of the state [1e26 m^-3 per s] (ionic state equation)."""
        p = self.params
        v = np.asarray(v, float)
        n = np.asarray(n, float)
        i = self.current(v, n)
        area = math.pi * self.r_filament**2
        r_series = p.r_series_tiox + p.r0 * (1 + p.r0 * p.alpha_line * i**2 * p.rth_line)
        v_series = i * r_series
        r_disc = self.l_disc * 1e-9 / (np.maximum(n, 1e-30) * 1e26 * ZVO * Q * p.un * area)
        v_disc = i * r_disc
        cvo = (p.nplug + n) / 2 * 1e26
        neg = v <= 0
        e_ion = np.where(neg, v_disc / (self.l_disc * 1e-9), (v - v_series) / (p.lcell * 1e-9))
        rth = p.rth0 * (p.rdet / self.r_filament) ** 2
        rtheff = np.where(neg, rth, rth * p.rtheff_scaling)
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            flim = np.where(neg, 1 - (n / self.n_max) ** 10, 1 - (self.n_min / n) ** 10)
            gamma = np.clip(ZVO * e_ion * p.a / (math.pi * p.dwa), -1.0, 1.0)
            root = np.sqrt(1 - gamma**2)
            asg = gamma * np.arcsin(gamma)
            dwa_min = p.dwa * Q * (root - gamma * math.pi / 2 + asg)
            dwa_max = p.dwa * Q * (root + gamma * math.pi / 2 + asg)
            temp = i * (v - v_series) * rtheff + self.conditions.temperature_k
            i_ion = ZVO * Q * cvo * p.a * p.ny0 * area * (
                np.exp(-dwa_min / (KB * temp)) - np.exp(-dwa_max / (KB * temp))
            ) * flim
            rate = -i_ion / (area * self.l_disc * 1e-9 * Q * ZVO) / 1e26
        blocked = ((n < self.n_min) & (v > 0)) | ((n > self.n_max) & (v < 0))
        rate = np.where(blocked | (v == 0), 0.0, rate)
        return np.nan_to_num(rate, nan=0.0, posinf=0.0, neginf=0.0)

    def integrate(
        self,
        voltage: Callable[[float], float],
        t_end: float,
        n0: ArrayLike,
        max_rel_change: float = 2e-3,
        max_dt: Optional[float] = None,
        record: bool = False,
    ):
        """Integrate the state under a voltage waveform ``voltage(t)`` from 0 to ``t_end``.

        Explicit midpoint steps with a step size that keeps the relative change
        of the state per step under ``max_rel_change`` on every device. Returns
        the final state, or ``(t, v, n, i)`` arrays if ``record`` is true.
        """
        n = np.broadcast_to(np.asarray(n0, float), self.shape).copy()
        n = np.clip(n, self.n_min, self.n_max)
        t = 0.0
        max_dt = max_dt if max_dt is not None else t_end / 200.0
        ts, vs, ns, is_ = [], [], [], []
        if record:
            v0 = voltage(0.0)
            ts.append(0.0); vs.append(v0); ns.append(n.copy()); is_.append(self.current(v0, n))
        while t < t_end * (1 - 1e-12):
            v = voltage(t)
            rate = self.dn_dt(v, n)
            with np.errstate(divide="ignore"):
                limit = np.where(rate != 0, max_rel_change * n / np.abs(rate), np.inf)
            dt = float(min(max_dt, t_end - t, np.min(limit)))
            dt = max(dt, 1e-18)
            v_mid = voltage(t + dt / 2)
            n_mid = np.clip(n + rate * dt / 2, self.n_min, self.n_max)
            rate_mid = self.dn_dt(v_mid, n_mid)
            n_new = n + rate_mid * dt
            # A half step that already reached a bound means the full step ends on it.
            n_new = np.where((n_mid >= self.n_max) & (rate > 0), self.n_max, n_new)
            n_new = np.where((n_mid <= self.n_min) & (rate < 0), self.n_min, n_new)
            n = np.clip(n_new, self.n_min, self.n_max)
            t += dt
            if record:
                v_now = voltage(t)
                ts.append(t); vs.append(v_now); ns.append(n.copy()); is_.append(self.current(v_now, n))
        if record:
            return np.array(ts), np.array(vs), np.array(ns), np.array(is_)
        return n

    def apply_pulse(self, n: ArrayLike, amplitude: float, width: float, **kw) -> np.ndarray:
        """Apply one rectangular voltage pulse and return the new state."""
        return self.integrate(lambda _t: amplitude, width, n, **kw)
