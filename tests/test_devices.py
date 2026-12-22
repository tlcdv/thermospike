import shutil
import sys
import os

import numpy as np
import pytest

from thermospike.devices import JartTudVcm, OperatingConditions
from thermospike.devices.fitted import DATA, PulseMapDevice, TimeTable, load_maps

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
    maps = load_maps()
    assert maps["model"].startswith("original JART VCM v1b var")
    m = maps["nominal"]["by_temperature"]["293.0"]
    assert "read_g_s" in m
    assert {"log_dtdx", "rise_dx", "fall_dx"} <= set(m["set"]) and {"log_dtdx", "rise_dx", "fall_dx"} <= set(m["reset"])
    assert all({"log_dtdx", "rise_dx"} <= set(c["set"]) for c in maps["corners_293k"])


def test_time_table_is_exact_for_an_exponential_rate():
    # dx/dt = c exp(k x) has log(dt/dx) linear in x, so the table must match the closed form.
    c, k = 3e6, 4.0
    lg = np.linspace(-5.0, 3.0, 41)
    table = TimeTable(lg, -np.log(c) - k * lg, +1)
    x0, dt = -4.3, 2e-8
    exact = -np.log(np.exp(-k * x0) - k * c * dt) / k
    assert table.advance(np.array([x0]), dt)[0] == pytest.approx(exact, abs=1e-12)
    back = TimeTable(lg, -np.log(c) - k * lg, -1)
    assert back.advance(np.array([exact]), dt)[0] == pytest.approx(x0, abs=1e-12)


def test_counted_pulses_equal_single_pulses_with_edges():
    dev = PulseMapDevice(2)
    many = dev.potentiate(np.full(2, 0.01), [12, 0])
    single = PulseMapDevice(1)
    one = np.array([0.01])
    for _ in range(12):
        one = single.potentiate(one, 1)
    assert many[0] == pytest.approx(one[0], rel=1e-12)
    assert many[1] == 0.01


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


# ---------------------------------------------------------------------------
# Exact time table: precision, direction and order (fit 6 and later)
# ---------------------------------------------------------------------------

SPICE = os.path.join(os.path.dirname(__file__), "..", "spice")


def _grid(maps):
    g = maps["log_n_grid"]
    return np.linspace(g["start"], g["stop"], g["points"])


def _all_tables(maps):
    """(label, table dict) for every nominal temperature and every corner."""
    out = [(f"{t} K", m) for t, m in maps["nominal"]["by_temperature"].items()]
    out += [(f"corner {i}", c) for i, c in enumerate(maps["corners_293k"])]
    return out


def _mp_time(mp, lg, a, x0, dx):
    """Time to move from x0 by dx (either sign) with log(dt/dx) linear in each cell, in mpmath.

    Closed form per cell, written independently of TimeTable: the grid and the
    stored values are the only shared input. The working precision is raised so
    that x0 + dx keeps 40 significant digits of dx.
    """
    x0, dx = float(x0), float(dx)
    extra = 0 if dx == 0 else max(0, int(np.ceil(np.log10(max(abs(x0), 1.0) / abs(dx)))))
    with mp.workdps(40 + extra):
        start = mp.mpf(x0)
        stop = start + mp.mpf(dx)
        lo, hi = (start, stop) if dx >= 0 else (stop, start)
        i0 = max(int(np.searchsorted(lg, float(lo), side="right")) - 1, 0)
        i1 = min(int(np.searchsorted(lg, float(hi), side="left")), lg.size - 1)
        total = mp.mpf(0)
        for i in range(i0, max(i1, i0 + 1)):
            l_i, r_i = mp.mpf(lg[i]), mp.mpf(lg[i + 1])
            u, v = max(lo, l_i), min(hi, r_i)
            if v <= u:
                continue
            ai = mp.mpf(a[i])
            b = (mp.mpf(a[i + 1]) - ai) / (r_i - l_i)
            if b == 0:
                total += mp.exp(ai) * (v - u)
            else:
                total += mp.exp(ai + b * (u - l_i)) * mp.expm1(b * (v - u)) / b
        return +total


def test_time_table_matches_an_independent_integral_at_40_digits():
    mp = pytest.importorskip("mpmath").mp
    mp.dps = 40
    maps = load_maps()
    lg = _grid(maps)
    byt = maps["nominal"]["by_temperature"]
    starts = np.linspace(lg[0] + 0.0137, lg[-1] - 0.0171, 20)
    for temp, name, sign in (("233.0", "reset", -1), ("293.0", "set", +1)):
        a = np.asarray(byt[temp][name]["log_dtdx"], float)
        tab = TimeTable(lg, a, sign)
        end = lg[-1] if sign > 0 else lg[0]
        for dt in (1e-12, 1e-9, 1e-6, 1e-3):
            d = tab.change(starts, dt)
            assert np.all(sign * d >= 0)
            for x0, dx in zip(starts, d):
                if tab.advance(np.array([x0]), dt)[0] == end:
                    # Reached the end of the grid before dt ran out.
                    assert _mp_time(mp, lg, a, x0, end - x0) <= dt * (1 + 1e-9)
                    continue
                t = _mp_time(mp, lg, a, x0, dx)
                assert abs(t - dt) <= 1e-9 * dt, (temp, name, dt, x0, float(t))


def test_time_table_matches_a_stiff_ode_solver():
    scipy_integrate = pytest.importorskip("scipy.integrate")
    maps = load_maps()
    lg = _grid(maps)
    byt = maps["nominal"]["by_temperature"]
    for temp, name, sign in (("233.0", "reset", -1), ("293.0", "set", +1)):
        a = np.asarray(byt[temp][name]["log_dtdx"], float)
        tab = TimeTable(lg, a, sign)
        for x0 in (-4.0, -1.5, 0.7, 2.2):
            for dt in (1e-9, 1e-7):
                y = tab.advance(np.array([x0]), dt)[0]
                if y in (lg[0], lg[-1]):
                    continue
                sol = scipy_integrate.solve_ivp(lambda t, x: sign * np.exp(-np.interp(x, lg, a)), (0.0, dt), [x0],
                                                method="Radau", rtol=1e-11, atol=1e-14)
                assert sol.success
                assert abs(sol.y[0, -1] - y) <= 1e-7, (temp, name, x0, dt, sol.y[0, -1], y)


def test_time_table_precision_with_a_very_slow_cell():
    # One cell takes 1e78 s; the others take 5e-11 s. A cumulative time from one end
    # of the grid cannot resolve 1e-12 s next to 1e78 s.
    mp = pytest.importorskip("mpmath").mp
    mp.dps = 40
    lg = np.linspace(0.0, 2.0, 41)
    a = np.full(lg.size, np.log(1e-9))
    a[5] = a[6] = np.log(1e78 / 0.05)
    dt = 1e-12
    for sign in (+1, -1):
        tab = TimeTable(lg, a, sign)
        for x0 in (0.1, 0.27, 1.0, 1.9):
            d = tab.change(np.array([x0]), dt)[0]
            assert sign * d > 0, (sign, x0, d)
            t = _mp_time(mp, lg, a, x0, d)
            assert abs(t - dt) <= 1e-9 * dt, (sign, x0, float(t))
            d1 = tab.change(np.array([x0]), dt)[0]
            d2 = tab.change(tab.advance(np.array([x0]), dt), dt)[0]
            both = tab.change(np.array([x0]), 2 * dt)[0]
            assert abs(d1 + d2 - both) <= 1e-9 * abs(both), (sign, x0)


def test_stored_233k_reset_never_raises_the_state():
    # Case of the first review: the cumulative time version took these states up to 1.973.
    maps = load_maps()
    lg = _grid(maps)
    tab = TimeTable(lg, maps["nominal"]["by_temperature"]["233.0"]["reset"]["log_dtdx"], -1)
    x = np.log([0.06, 0.2, 0.5, 1.0, 1.9])
    assert np.all(tab.change(x, 1e-12) <= 0)
    assert np.all(tab.advance(x, 1e-12) <= x)
    dev = PulseMapDevice(5, OperatingConditions(temperature_k=233))
    n = np.exp(x)
    assert np.all(dev.depress(n, 1) <= n)


def test_time_table_direction_order_and_composition_on_stored_tables():
    maps = load_maps()
    lg = _grid(maps)
    xs = np.linspace(lg[0], lg[-1], 4001)
    for label, m in _all_tables(maps):
        for name, sign in (("set", +1), ("reset", -1)):
            tab = TimeTable(lg, m[name]["log_dtdx"], sign)
            for dt in (1e-12, 1e-9, 1e-7, 1e-6, 1e-3):
                d = tab.change(xs, dt)
                y = tab.advance(xs, dt)
                assert np.all(sign * d >= 0), (label, name, dt)
                assert np.all(sign * (y - xs) >= 0), (label, name, dt)
                assert np.all(np.diff(y) >= 0), (label, name, dt)  # order preserving
                # Two steps against one. A float64 state cannot hold a change below its
                # spacing, so the comparison allows 1e-15 absolute besides 1e-9 relative.
                d1 = tab.change(xs, 0.3 * dt)
                d2 = tab.change(tab.advance(xs, 0.3 * dt), 0.7 * dt)
                assert np.all(np.abs(d1 + d2 - d) <= 1e-9 * np.abs(d) + 1e-15), (label, name, dt)


def test_every_stored_table_moves_the_right_way():
    sys.path.insert(0, SPICE)
    from fit_device_layer import SIGN_NOISE

    maps = load_maps()
    lg = _grid(maps)
    width = {k: maps["pulses"][k]["width_s"] for k in ("set", "reset")}
    for label, m in _all_tables(maps):
        for name, sign in (("set", +1), ("reset", -1)):
            tab = TimeTable(lg, m[name]["log_dtdx"], sign)
            plateau = tab.change(lg, width[name])
            assert np.all(sign * plateau >= 0), (label, name)
            assert np.all(np.diff(tab.advance(lg, width[name])) >= 0), (label, name)
            for edge in ("rise_dx", "fall_dx"):
                e = np.asarray(m[name][edge], float)
                assert np.all(sign * e >= -SIGN_NOISE), (label, name, edge, e[sign * e < -SIGN_NOISE][:3])


def test_one_full_pulse_keeps_order_and_direction_for_every_table():
    maps = load_maps()
    xs = np.linspace(np.log(maps["n_min"]), np.log(maps["n_max"]), 3001)
    for label, m in _all_tables(maps):
        one = dict(maps, nominal=dict(maps["nominal"], by_temperature={"293.0": m}), corners_293k=[])
        dev = PulseMapDevice(xs.size, maps=one)
        n = np.exp(xs)
        up, down = dev.potentiate(n, 1), dev.depress(n, 1)
        assert np.all(up >= n) and np.all(down <= n), label
        assert np.all(np.diff(up) >= 0) and np.all(np.diff(down) >= 0), label


def test_variability_never_moves_against_the_pulse():
    dev = PulseMapDevice(900, variability=True, seed=0)
    assert set(dev.corner.tolist()) == set(range(9))
    s = np.geomspace(0.02, 21.0, 900)
    for n in (1, 5):
        assert np.all(dev.depress(s, n) <= s)
        assert np.all(dev.potentiate(s, n) >= s)
    top = dev.depress(np.full(900, 21.0), 1)
    assert np.all(top[dev.corner == 6] <= 21.0)


def test_blended_temperature_lies_between_its_neighbours():
    sys.path.insert(0, SPICE)
    import pulse_train as P

    states = {}
    for t in (233.0, 250.0, 273.0):
        dev = PulseMapDevice(1, OperatingConditions(temperature_k=t))
        s = np.array([P.N0])
        trace = []
        for k in range(P.N_SET + P.N_RESET):
            s = dev.potentiate(s, 1) if k < P.N_SET else dev.depress(s, 1)
            trace.append(s[0])
        states[t] = np.array(trace)
    lo = np.minimum(states[233.0], states[273.0])
    hi = np.maximum(states[233.0], states[273.0])
    assert np.all(states[250.0] >= lo) and np.all(states[250.0] <= hi)


@pytest.mark.skipif(not os.environ.get("THERMOSPIKE_OSDI"), reason="set THERMOSPIKE_OSDI to the compiled original model")
def test_blend_250k_against_the_original_diagnostic(tmp_path):
    # Diagnostic, not a gate: checks only that it ran. It writes to tmp_path; only running
    # spice/blend_250k.py by hand writes docs/devices/results/blend_250k.json.
    sys.path.insert(0, SPICE)
    import blend_250k

    out = str(tmp_path / "blend_250k.json")
    r = blend_250k.run(os.environ["THERMOSPIKE_OSDI"], out)
    assert r["in_range"]
    print("250 K diagnostic: median %.4f max %.4f pulse %d" % (r["median_rel_error"], r["max_rel_error"], r["worst_pulse"]))


# ---------------------------------------------------------------------------
# Legacy tables (fit 3, tau_s): bit for bit
# ---------------------------------------------------------------------------

# Generated by running the device layer of commit e113a46 (checked out as a git worktree)
# on hfox_pulse_maps_simplified.json; inputs in test_legacy_maps_match_commit_e113a46.
LEGACY_GOLDEN = {
    '293.0_set_1': [
        0.005000048414584175, 0.010849304398960584, 14.876219139208573,
        14.95226867226249, 14.95382857477278, 14.954010389560237,
        14.954132351370733, 14.954330687085166, 14.95619193895419,
        14.99635269785443, 15.773640953116733, 21.501239441389092,
    ],
    '293.0_reset_1': [
        0.004999999514584296, 0.010674210273144713, 0.021499479438384834,
        0.023460730180289272, 0.023466790139808458, 0.02346699210537618,
        0.023467123097704972, 0.023467919584206232, 0.023485372367502023,
        0.024034589223360776, 8.74347199484837, 20.55116757069326,
    ],
    '293.0_set_4': [
        0.00500019366114949, 0.011665469834455319, 20.8555597058332,
        20.868387097061895, 20.86865724432343, 20.868688729792026,
        20.868709850134554, 20.868744195958996, 20.869066489775566,
        20.87601217167437, 21.01989174981167, 21.767355047546474,
    ],
    '293.0_reset_4': [
        0.004999998058337464, 0.010672695154365442, 0.019753760735941515,
        0.020333154980294806, 0.020334473697550606, 0.02033451764320163,
        0.020334546145647118, 0.02033471944951412, 0.020338515815799724,
        0.02044546212113624, 0.0240267944555176, 19.16855688264824,
    ],
    '250.0_set_1': [
        0.005000002972068952, 0.010699325713471583, 12.966776019170831,
        13.202848257114319, 13.203616829968954, 13.203616829968949,
        13.203770549930015, 13.203770549930008, 13.204539176473757,
        13.262724206108432, 14.234815474202124, 21.326188441195974,
    ],
    '250.0_reset_1': [
        0.0049999999804243985, 0.010674670130188232, 0.02246366956613702,
        0.02751602218241111, 0.02752008235529234, 0.02752013438627424,
        0.02752013438627424, 0.0275205456222577, 0.02753049839993232,
        0.02892455398077897, 9.370889505640436, 20.818911913198868,
    ],
    '250.0_set_4': [
        0.005000011888286404, 0.010780230289454677, 18.73352087628091,
        18.8083214326812, 18.80851114979004, 18.808511149790064,
        18.808549093446732, 18.808549093446732, 18.80873881285198,
        18.825967125631873, 19.144108591912236, 21.73002514683872,
    ],
    '250.0_reset_4': [
        0.004999999921697593, 0.010674534440300885, 0.021809518697289,
        0.02422856896292415, 0.024229386507053023, 0.02422939698325038,
        0.02422939698325039, 0.02422947978317451, 0.024231483424900013,
        0.024461732505951517, 7.222817921101721, 20.265438526234924,
    ],
    'corners': [
        7, 0, 1,
        2, 1, 7,
        7, 5, 0,
        0, 2, 3,
    ],
    'var_set_2': [
        0.005000116007304212, 21.83184442573135, 21.863188755242064,
        21.85453922394315, 21.863921991160886, 7.452274290501651,
        7.452324360298636, 17.89638372806871, 21.879091875915112,
        21.879138963460854, 21.855145571683614, 21.76461570953983,
    ],
    'var_reset_2': [
        0.004999999064912979, 0.01067093644259043, 0.02040994585982529,
        0.023893609621812903, 0.02124121539979135, 0.022624473058517336,
        0.02262478496506586, 0.024597558874481035, 0.018715263419851955,
        0.018722309552384027, 0.023988296634437627, 19.991328160893588,
    ],
}


def _legacy_inline(maps, temperature, state, pulses, name):
    """The legacy formula of commit e113a46 for the nominal device, written out again."""
    g = maps["log_n_grid"]
    lg = np.linspace(g["start"], g["stop"], g["points"])
    byt = maps["nominal"]["by_temperature"]
    temps = sorted(float(t) for t in byt)
    hi = min(t for t in temps if t >= temperature)
    lo = max(t for t in temps if t <= temperature)
    w = 0.0 if hi == lo else (temperature - lo) / (hi - lo)
    key = {t: next(k for k in byt if float(k) == t) for t in (lo, hi)}
    width = float(maps["pulses"][name]["width_s"])
    x = np.log(np.clip(state, maps["n_min"], maps["n_max"]))
    inc = np.zeros(x.size)
    for weight, t in ((1 - w, lo), (w, hi)):
        if not weight:
            continue
        tau = np.asarray(byt[key[t]][name]["tau_s"], float)
        order = np.argsort(tau)
        x_end = np.interp(np.interp(x, lg, tau) + pulses * width, tau[order], lg[order])
        inc += weight * (x_end - x)
    return np.exp(np.clip(x + inc, np.log(maps["n_min"]), np.log(maps["n_max"])))


def test_legacy_maps_match_commit_e113a46():
    maps = load_maps(SIMPLIFIED_MAPS)
    s = np.geomspace(0.005, 21.0, 12)
    for t in (293.0, 250.0):
        dev = PulseMapDevice(12, OperatingConditions(temperature_k=t), maps=maps)
        for n in (1, 4):
            up, down = dev.potentiate(s, n), dev.depress(s, n)
            assert np.array_equal(up, _legacy_inline(maps, t, s, n, "set"))
            assert np.array_equal(down, _legacy_inline(maps, t, s, n, "reset"))
            # Golden values were made on one machine; libm and numpy builds differ by a few
            # ulp across platforms, so the stored values are compared to 1e-12 relative.
            np.testing.assert_allclose(up, LEGACY_GOLDEN[f"{t}_set_{n}"], rtol=1e-12, atol=0)
            np.testing.assert_allclose(down, LEGACY_GOLDEN[f"{t}_reset_{n}"], rtol=1e-12, atol=0)
    dev = PulseMapDevice(12, variability=True, seed=3, maps=maps)
    assert dev.corner.tolist() == LEGACY_GOLDEN["corners"]
    np.testing.assert_allclose(dev.potentiate(s, 2), LEGACY_GOLDEN["var_set_2"], rtol=1e-12, atol=0)
    np.testing.assert_allclose(dev.depress(s, 2), LEGACY_GOLDEN["var_reset_2"], rtol=1e-12, atol=0)


# ---------------------------------------------------------------------------
# repair() of failed operating points
# ---------------------------------------------------------------------------


def _fit_module():
    sys.path.insert(0, SPICE)
    import fit_device_layer

    return fit_device_layer


def test_repair_removes_a_run_of_failed_points_and_an_isolated_outlier():
    F = _fit_module()
    x = np.linspace(-5.0, 3.0, 801)
    true = -np.exp(2.0 * x + 0.3 * np.sin(3 * x))  # RESET: negative rate
    f = true.copy()
    f[300:307] = -1e-70  # a run of seven failed points
    f[600] *= 50.0  # an isolated outlier, factor 50
    fixed, count, longest = F.repair(x, f, -1)
    assert count == 8 and longest == 7
    assert np.allclose(np.log(-fixed), np.log(-true), atol=1e-3)


def test_repair_handles_a_run_on_two_low_levels():
    F = _fit_module()
    x = np.linspace(-5.0, 3.0, 801)
    true = np.exp(x)
    f = true.copy()
    f[400] = 1e-150  # deeper low level
    f[401] = 1e-80  # shallower low level, same run
    fixed, count, longest = F.repair(x, f, +1)
    assert count == 2 and longest == 2
    assert np.allclose(np.log(fixed), np.log(true), atol=1e-4)


def test_repair_fails_loudly():
    F = _fit_module()
    x = np.linspace(-5.0, 3.0, 801)
    f = np.exp(x)
    unclosed = f.copy()
    unclosed[700:] = 1e-70
    with pytest.raises(RuntimeError, match="never closes"):
        F.repair(x, unclosed, +1)
    too_many = f.copy()
    too_many[::10] = -1.0  # 10% invalid points
    with pytest.raises(RuntimeError, match="need repair"):
        F.repair(x, too_many, +1)
    with pytest.raises(F.NoValidPoint):
        F.repair(x, -f, +1)


def test_repair_raises_on_a_rise_with_no_open_run():
    F = _fit_module()
    x = np.linspace(-5.0, 3.0, 801)
    f = np.exp(x)
    f[500:] *= 1e15  # a rise of more than ln(1e10) nats with no drop before it
    with pytest.raises(RuntimeError, match="no failed run open"):
        F.repair(x, f, +1)


def test_check_tables_raises_on_a_change_against_the_pulse():
    F = _fit_module()
    maps = load_maps(DATA)
    out = {name: dict(maps["nominal"]["by_temperature"]["293.0"][name]) for name in ("set", "reset")}
    F.check_tables(out, {"set": F.P.SET_W, "reset": F.P.RESET_W})  # the shipped table passes
    for name, field in (("set", "fall_dx"), ("reset", "rise_dx")):
        bad = {k: dict(v) for k, v in out.items()}
        d = np.asarray(bad[name][field], float).copy()
        sign = 1.0 if name == "set" else -1.0
        d[len(d) // 2] = -sign * 1e-3  # one change against the direction of the pulse
        bad[name][field] = d.tolist()
        with pytest.raises(RuntimeError, match="against the direction of motion"):
            F.check_tables(bad, {"set": F.P.SET_W, "reset": F.P.RESET_W})
