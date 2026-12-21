# Device layer

`thermospike.devices` describes physical programmable conductances: how a cell switches, how fast, at which temperature, and what that means for a network that stores its weights in them. The first device is a filamentary HfOx valence change memory cell (oxygen vacancies move under the field and write the state; electrons carry the read current).

Tolerances for every check below were fixed in `preregistration.md` before any run, in a separate earlier commit.

## Pipeline

| Step | File | What it does |
|---|---|---|
| Model in NumPy | `src/thermospike/devices/jart_tud.py` | Explicit current formula plus ionic state equation, vectorised over devices |
| Model in ngspice | `spice/jart_tud_netlist.py` | The same equations written again as an ngspice behavioural netlist (no Verilog-A compiler needed) |
| Gates A1 and A2 | `spice/gate_a.py` | Sweep at nine device corners; ngspice against NumPy, and ngspice against published traces of the original model |
| Fit | `spice/fit_device_layer.py` | Switching rate dn/dt at each pulse voltage, from ngspice DC sweeps, at five ambient temperatures and nine device corners |
| Fast layer | `src/thermospike/devices/fitted.py` | `PulseMapDevice`: programs thousands of devices from the measured rates without solving the ODE |
| Gate B | `spice/gate_b.py` | Full pulse trains in ngspice against the fast layer |

## Model and its source

Simplified JART VCM model: V. Ntinas, D. Patel, Y. Wang, I. Messaris, V. Rana, S. Menzel, A. Ascoli, R. Tetzlaff, SMACD 2023, doi:10.1109/SMACD58065.2023.10192107. It approximates the current of the JART VCM v1b var model of Forschungszentrum Juelich (C. Bengel et al., IEEE TCAS-I 67(12), 2020, doi:10.1109/TCSI.2020.3018502) with an explicit formula and keeps its ionic state equation. The equations and coefficients come from the authors' public description; the code in this repository is an independent implementation.

The original JART VCM v1b Verilog-A file was not used. It is distributed through Juelich DATA without an explicit licence (the group asks for a citation), and compiling Verilog-A for ngspice needs OpenVAF, which was not installed in the environment that produced these results. With it, the original model can replace the behavioural netlist and gates A1 and A2 run unchanged.

## Results (ngspice 42)

### Gate A1: ngspice and NumPy agree. PASS

Median difference of log10|I| at the nine corners: 7e-8 to 9e-6 decades (tolerance 0.02). File: `results/gate_a.json`.

### Gate A2: the simplified model follows the original JART v1b var. PASS

Median difference of log10|I| against the published Cadence traces of the original model: 0.0026 to 0.0059 decades at the nine corners (tolerance 0.1). The 95th percentile is 1.29 to 1.61 decades (not gated): the reference samples the abrupt switching instants densely, and there a small timing offset gives a large current difference. Switching voltages (state crossing 10^26 m^-3, sweep at 1 V/s), reference against ngspice: SET -0.518 to -0.581 V against -0.519 to -0.590 V (up to 12 mV apart), RESET 0.778 to 1.117 V against 0.775 to 1.113 V (up to 4 mV apart).

### Gate B: the fast layer follows ngspice pulse trains. PASS on the third fit, FAILED on the first two

Protocol (fixed in `spice/pulse_train.py` before the first gate B run): from the high resistance state, 40 SET pulses of -0.8 V for 100 ns, then 60 RESET pulses of +1.3 V for 1 us, each followed by a 100 ns read at -0.2 V. One full ngspice transient per temperature is the reference.

| Fit | Method | Result |
|---|---|---|
| 1 | State after one pulse, measured in ngspice on 61 starting states, interpolated | FAILED at 273, 293, 310 and 358 K (max error up to 41 times the reference) |
| 2 | Same, grid refined to about 500 states near the switching threshold, change of log state interpolated | FAILED at 273 and 293 K (max error 39 and 36 times) |
| 3 | Switching rate dn/dt measured in ngspice on 4001 states at the pulse voltage; pulses composed exactly through tau = integral dn / f(n) | PASS at all five temperatures |

Why the first two failed: before the abrupt SET, one pulse raises the state by under 1%. An interpolation error of a few tenths of a percent per pulse added up over 10 to 30 pulses and moved the switching pulse by one to three pulses, and on that pulse the conductance differs by a factor of about 40. The full ngspice train and the NumPy integration of the same train switch on the same pulse at every temperature (checked separately), so the error was in the fits, not in the reference. Fit 2 reused the ngspice traces of fit 1. Fit 3 was checked against new ngspice runs. The tolerances were not changed.

Fit 3, relative error of the read conductance after each of the 100 pulses (tolerance: median 5%, max 15%):

| Ambient | Median | Max | Pulse of the max |
|---|---|---|---|
| 233 K | 0.01% | 0.01% | 26 |
| 273 K | 2.24% | 3.31% | 40 |
| 293 K | 0.07% | 12.9% | 65 |
| 310 K | 0.06% | 4.96% | 58 |
| 358 K | 0.02% | 13.6% | 47 |

The maxima at 293 and 358 K sit on the RESET pulse where the state drops abruptly, and are close to the 15% limit. Files: `results/gate_b.json` (fit 3), `results/gate_b_attempt1.json`, `results/gate_b_attempt2.json`.

Not tested: temperatures between the five measured ones (the layer blends neighbours), and the nine variability corners against full transients.

## Limits

* The cell switches abruptly in both directions (filamentary runaway) and the model has no compliance current. Analog programming in this model means the slow creep before switching and the tail after it. A transistor or a series resistor that limits the SET current is the usual fix and is not modelled yet.
* Temperature acts only on ionic motion. The fitted electronic current formula was fitted at 293 K and does not change with temperature.
* No read noise, no retention drift, no cycle to cycle variability. `PulseMapDevice` exposes read noise and drift as explicit assumptions with default zero.
* Radiation dose is accepted and ignored. Evidence: TiN/HfO2/TiN cells showed no degradation up to 5 Grad(Si) under 1 MeV protons (He and Geer, MRS Proc. 1430, 2012, doi:10.1557/opl.2012.1101). One study, single cells, protons only.
* ngspice clamps divisors smaller than about 1e-32 in behavioural expressions. The netlist is written so that no intermediate is that small; an earlier version that divided by the elementary charge underestimated ionic motion by a factor of about 1.2e10.
* Near the abrupt switching, a transient with a coarse time step can leave the physical range (seen once at 0.1 ns steps for a 100 ns pulse). Gate B uses 0.5 ns steps and checks that every state stays in range.
* The fast layer leaves out pulse edges (1 ns) and read windows; gate B includes them in the reference.

## Reproduce

```
sudo apt-get install ngspice            # ngspice 42 was used
python spice/gate_a.py --reference Sim_Results_Cadence_JART_Original.csv --out docs/devices/results/gate_a.json
python spice/fit_device_layer.py --out src/thermospike/devices/data/hfox_pulse_maps.json
python spice/gate_b.py --out docs/devices/results/gate_b.json
```

The reference traces for gate A2 are distributed by the authors of the simplified model (GitHub `vntinas/JART-TUD-VCM-memristor-model`) and are not copied here.
