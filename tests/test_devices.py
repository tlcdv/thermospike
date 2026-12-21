import shutil
import sys
import os

import numpy as np
import pytest

from thermospike.devices import JartTudVcm, OperatingConditions
from thermospike.devices.fitted import DATA, PulseMapDevice, load_maps

SIMPLIFIED_MAPS = os.path.join(os.path.dirname(DATA), "hfox_pulse_maps_simplified.json")


def test_conditions_validate():
    with pytest.raises(ValueError):
        OperatingConditions(temperature_k=0)
    with pytest.raises(ValueError):
        OperatingConditions(dose_gy=-1)


def test_fitted_ranges_are_enforced():
    with pytest.raises(ValueError):
        JartTudVcm(r_filament=30e-9)
    with pytest.raises(ValueError):
        JartTudVcm(l_disc=0.5)


def test_conductance_rises_with_vacancy_concentration():
    d = JartTudVcm()
    n = np.geomspace(0.004, 22, 30)
    g = d.conductance(n, -0.2)
    assert np.all(g > 0)
    assert np.all(np.diff(g) > 0)
    # Low and high resistance states differ by more than a factor of 10.
    assert g[-1] / g[0] > 10


def test_current_sign_follows_voltage():
    d = JartTudVcm()
    assert d.current(0.3, 1.0) > 0
    assert d.current(-0.3, 1.0) < 0


def test_state_equation_directions_and_bounds():
    d = JartTudVcm(n_min=4e-3, n_max=22)
    assert d.dn_dt(-0.6, 1.0) > 0  # SET polarity raises the state
    assert d.dn_dt(1.0, 1.0) < 0  # RESET polarity lowers it
    assert d.dn_dt(0.0, 1.0) == 0  # nothing moves without bias
    assert d.dn_dt(-0.6, 22.0) == 0  # held at the upper bound
    assert d.dn_dt(1.0, 4e-3) == 0  # held at the lower bound


def test_heat_speeds_up_switching():
    cold = JartTudVcm(conditions=OperatingConditions(temperature_k=273))
    hot = JartTudVcm(conditions=OperatingConditions(temperature_k=330))
    assert hot.dn_dt(-0.5, 0.05) > cold.dn_dt(-0.5, 0.05) > 0


def test_vectorised_population_matches_single_devices():
    radii = np.array([40.5e-9, 45e-9, 49.5e-9])
    pop = JartTudVcm(radii, 0.4)
    singles = [JartTudVcm(r, 0.4) for r in radii]
    n = np.array([0.01, 1.0, 10.0])
    np.testing.assert_allclose(pop.current(-0.3, n), [s.current(-0.3, x) for s, x in zip(singles, n)])
    np.testing.assert_allclose(pop.dn_dt(-0.6, n), [s.dn_dt(-0.6, x) for s, x in zip(singles, n)])


def test_set_then_reset_sweep_switches_both_ways():
    d = JartTudVcm(n_min=4e-3, n_max=22)

    def tri(t):
        if t <= 1.3:
            return -t
        if t <= 2.6:
            return -(2.6 - t)
        if t <= 3.9:
            return t - 2.6
        return 5.2 - t

    t, v, n, i = d.integrate(tri, 5.2, 0.010, max_dt=1e-3, record=True)
    assert n.max() == pytest.approx(22.0, rel=1e-6)
    assert n[-1] < 0.01
    # SET happens on the negative branch before -1 V, RESET on the positive branch.
    k_set = np.argmax(n > 1.0)
    assert -1.0 < v[k_set] < -0.4
    k_reset = k_set + np.argmax(n[k_set:] < 1.0)
    assert 0.6 < v[k_reset] < 1.2


def test_pulse_maps_load_and_move_the_right_way():
    dev = PulseMapDevice(4)
    s = np.full(4, 0.01)
    up = dev.potentiate(s, 3)
    assert np.all(up >= s)
    down = dev.depress(np.full(4, 22.0), 3)
    assert np.all(down <= 22.0)
    g = dev.conductance(np.array([0.01, 22.0, 0.01, 22.0]))
    assert g[1] > 10 * g[0]


def test_default_maps_come_from_the_original_model():
    assert load_maps()["model"].startswith("original JART VCM v1b var")
    assert "read_g_s" in load_maps()["nominal"]["by_temperature"]["293.0"]


def test_simplified_maps_follow_the_simplified_ode_before_switching():
    # The maps fitted from the simplified netlist, against direct integration of the same model.
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "spice"))
    import pulse_train as P

    dev = PulseMapDevice(1, maps=load_maps(SIMPLIFIED_MAPS))
    ode = JartTudVcm(n_min=dev.n_min, n_max=dev.n_max)
    pts = P.pulse_with_read(P.SET_V, P.SET_W)
    tt = [0.0] + [p[0] for p in pts]
    vv = [0.0] + [p[1] for p in pts]
    n_map = np.array([P.N0])
    n_ode = P.N0
    for _ in range(5):
        n_map = dev.potentiate(n_map, 1)
        n_ode = float(ode.integrate(lambda t: float(np.interp(t, tt, vv)), pts[-1][0], n_ode, max_dt=P.SET_W / 200))
    assert n_map[0] == pytest.approx(n_ode, rel=5e-3)


def test_pulse_map_guards():
    with pytest.raises(ValueError):
        PulseMapDevice(2, OperatingConditions(temperature_k=400))
    with pytest.raises(ValueError):
        PulseMapDevice(2, OperatingConditions(temperature_k=310), variability=True)
    dev = PulseMapDevice(50, variability=True, seed=0)
    assert len(set(dev.corner.tolist())) > 1
    with pytest.raises(ValueError):
        dev.potentiate(np.full(50, 0.01), -1)


def test_dose_has_no_effect_in_hfox_model():
    a = PulseMapDevice(1, OperatingConditions(temperature_k=293, dose_gy=0))
    b = PulseMapDevice(1, OperatingConditions(temperature_k=293, dose_gy=1e7))
    s = np.array([0.01])
    assert a.potentiate(s, 5)[0] == b.potentiate(s, 5)[0]


@pytest.mark.skipif(shutil.which("ngspice") is None, reason="ngspice not installed")
def test_ngspice_netlist_matches_numpy_current():
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "spice"))
    import run_ngspice
    from jart_tud_netlist import cell_netlist

    out = run_ngspice.run(lambda **k: cell_netlist("Vin a 0 PWL(0 0 0.2 -0.2)", 0.2, n0=0.5, max_step=1e-3, **k))
    d = JartTudVcm()
    i_np = d.current(out["v"][-1], out["n"][-1])
    assert out["i"][-1] == pytest.approx(i_np, rel=1e-4)
