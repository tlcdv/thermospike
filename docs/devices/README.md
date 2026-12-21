# Device layer

`thermospike.devices` describes physical programmable conductances: how a cell switches, how fast, at which temperature, and what that means for a network that stores its weights in them. The first device is a filamentary HfOx valence change memory cell (oxygen vacancies move under the field and write the state; electrons carry the read current).

Tolerances for every check below were fixed in `preregistration.md` before any run, in a separate earlier commit.

## Pipeline

| Step | File | What it does |
|---|---|---|
| Model in NumPy | `src/thermospike/devices/jart_tud.py` | Explicit current formula plus ionic state equation, vectorised over devices |
| Model in ngspice | `spice/jart_tud_netlist.py` | The same equations written again as an ngspice behavioural netlist (no Verilog-A compiler needed) |
| Gates A1 and A2 | `spice/gate_a.py` | Sweep at nine device corners; ngspice against NumPy, and ngspice against published traces of the original model |
| Fit | `spice/fit_device_layer.py` | Switching rate dn/dt at each pulse voltage and read conductance, from ngspice operating points of the original model (or DC sweeps of the simplified netlist), at five ambient temperatures and nine device corners |
| Fast layer | `src/thermospike/devices/fitted.py` | `PulseMapDevice`: programs thousands of devices from the measured rates without solving the ODE |
| Gate B | `spice/gate_b.py` | Full pulse trains in ngspice against the fast layer |

## Model and its source

Simplified JART VCM model: V. Ntinas, D. Patel, Y. Wang, I. Messaris, V. Rana, S. Menzel, A. Ascoli, R. Tetzlaff, SMACD 2023, doi:10.1109/SMACD58065.2023.10192107. It approximates the current of the JART VCM v1b var model of Forschungszentrum Juelich (C. Bengel et al., IEEE TCAS-I 67(12), 2020, doi:10.1109/TCSI.2020.3018502) with an explicit formula and keeps its ionic state equation. The equations and coefficients come from the authors' public description; the code in this repository is an independent implementation.

The original JART VCM v1b var Verilog-A file is now used as the reference too (next section). Juelich DATA releases it under CC0 (doi:10.26165/JUELICH-DATA/FERGKU, read on 2026-12-21); the group asks for a citation.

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

## Against the original JART VCM v1b var model

Setup: `spice/jart_vcm_v1b_var_ngspice.va` is the CC0 original with eight edits listed at its top, none of which changes an equation: ambient temperature as a parameter, cycle to cycle events and hidden state removed (ngspice keeps none), values the original uses before assigning them computed first, the state integral on an internal node instead of idt(), unused nets removed, and a 0/0 at the first Newton step avoided. It is compiled with OpenVAF-Reloaded (GPL-3.0, built from source, LLVM 18) and loaded in ngspice 42. ngspice 42 reads OSDI 0.3 and OpenVAF-Reloaded writes 0.5, so a local six line patch to OpenVAF labels the library 0.3; the 0.5 descriptor starts with the 0.3 layout and the library holds one module. ngspice 48 or newer would load it unpatched. Script: `spice/gate_original.py`, results: `results/gate_original.json`.

| Gate | What | Result |
|---|---|---|
| A0 | original in ngspice against the published Cadence traces of the original | PASS, median 0.0002 to 0.0003 decades at 9 corners |
| A3 | simplified against original, 9 corners, 293 K | FAILED, median 0.64 to 0.85 decades |
| A4 | same, nominal device at 233, 273, 310, 358 K | FAILED at 233, 273, 310 K (0.32 to 0.86); 358 K passes (0.0024) |
| B2 | fitted layer against original pulse trains, 5 temperatures | FAILED at 273, 310, 358 K; 233 and 293 K pass |

A0 shows that the compiled original in ngspice reproduces Cadence, so the reference is sound.

Why A3 and A4 fail: the original asks the solver for 5 ps steps whenever the state moves fast, so 22,106 of its 27,498 time points (nominal device, 293 K) sit inside the two switching instants, where a timing offset of milliseconds gives a large current gap. The preregistered metric takes the median over the reference's own time points, so it measures the switching instants. Resampled on a uniform 1 ms grid (a diagnostic, not a gate), the two models agree to a median of 0.0017 to 0.0019 decades at 233, 293 and 358 K, and SET and RESET voltages agree within 15 mV and 6 mV. The gates stay FAILED as written.

Why B2 fails, and what it means for the fitted layer: under pulse trains the simplified model itself departs from the original. Its read conductance in the high resistance state is 5% to 10% lower (293 K: 1.17e-5 against 1.29e-5 S), and near the abrupt thresholds it switches one or two pulses earlier or later (310 K: SET on pulse 6 against 7; 273 K: the original SETs on pulse 40, the simplified model not at all; 358 K: RESET on pulse 47 against 48). The original computes the electronic current from a Schottky and tunnelling barrier that depends on the local temperature; the simplified formula was fitted at one temperature. The fitted layer of fit 3 follows the simplified model (gate B), so it carries these differences.

### Refit from the original model (fits 4 and 5)

The original's thermal network has no heat capacity, so at a fixed cell voltage its state still obeys one equation dn/dt = f(n) and the tau method of fit 3 applies. `spice/jart_vcm_v1b_var_ngspice.va` has a parameter `fixN` (edit 9, default off) that holds the state, so an ngspice operating point at the pulse voltage gives the original's ionic rate at that state (4001 states per pulse voltage, temperature and corner).

At 1.3 V (RESET) the DC solve sometimes lands on a second, cold solution of the electro thermal loop (rates 50 to 180 decades lower than at the neighbouring states). Between 14 and 40 of the 4001 points per RESET sweep did so; the fit replaces such isolated points by interpolation and counts them in the JSON (`repaired_points`). Gate B2 checks the outcome against transients, which follow their own branch.

| Fit | Source of the switching rate | Source of the read conductance | Gate B2 (original pulse trains) |
|---|---|---|---|
| 3 | simplified netlist | simplified formula | FAILED at 273, 310, 358 K (`results/gate_original_fit3.json`) |
| 4 | original model | simplified formula | FAILED at 273 and 358 K (`results/gate_original_fit4.json`) |
| 5 | original model | original model (read current at -0.2 V, per temperature and corner) | FAILED at 273 K only (`results/gate_original.json`) |

Fit 5, relative error of the read conductance after each of the 100 pulses against the original (tolerance: median 5%, max 15%):

| Ambient | Median | Max | Pulse of the max | Result |
|---|---|---|---|---|
| 233 K | 0.00% | 0.01% | 22 | PASS |
| 273 K | 0.08% | 93.7% | 42 | FAILED |
| 293 K | 0.06% | 11.6% | 65 | PASS |
| 310 K | 0.05% | 7.1% | 58 | PASS |
| 358 K | 0.03% | 0.96% | 48 | PASS |

Why 273 K fails: there the SET lands on the last SET pulse (pulse 40), in the middle of the runaway, and the fitted layer leaves the cell less fully set (read conductance 6.04e-4 against 6.13e-4 S), so its RESET comes two pulses early (pulse 41 against 43). The layer leaves out the 1 ns pulse edges, and during the runaway the state moves on that timescale. Modelling the edges in the fit is the next step; it is not done.

Fit 5 is the default (`hfox_pulse_maps.json`); fit 3 is kept as `hfox_pulse_maps_simplified.json`. Gate B (fit 3 against the simplified model) is unchanged and is no longer the target.

## Limits

* The cell switches abruptly in both directions (filamentary runaway) and the model has no compliance current. Analog programming in this model means the slow creep before switching and the tail after it. A transistor or a series resistor that limits the SET current is the usual fix and is not modelled yet.
* In the simplified model (`JartTudVcm`) temperature acts only on ionic motion; its current formula was fitted at 293 K. The default fitted layer reads conductance from the original model, which includes the temperature dependence of the electronic current.
* No read noise, no retention drift, no cycle to cycle variability. `PulseMapDevice` exposes read noise and drift as explicit assumptions with default zero.
* Radiation dose is accepted and ignored. Evidence: TiN/HfO2/TiN cells showed no degradation up to 5 Grad(Si) under 1 MeV protons (He and Geer, MRS Proc. 1430, 2012, doi:10.1557/opl.2012.1101). One study, single cells, protons only.
* ngspice clamps divisors smaller than about 1e-32 in behavioural expressions. The netlist is written so that no intermediate is that small; an earlier version that divided by the elementary charge underestimated ionic motion by a factor of about 1.2e10.
* Near the abrupt switching, a transient with a coarse time step can leave the physical range (seen once at 0.1 ns steps for a 100 ns pulse). Gate B uses 0.5 ns steps and checks that every state stays in range.
* The fast layer leaves out pulse edges (1 ns) and read windows; gate B includes them in the reference.

## Reproduce

```
sudo apt-get install ngspice            # ngspice 42 was used
python spice/gate_a.py --reference Sim_Results_Cadence_JART_Original.csv --out docs/devices/results/gate_a.json
python spice/fit_device_layer.py --out src/thermospike/devices/data/hfox_pulse_maps_simplified.json   # fit 3
python spice/gate_b.py --out docs/devices/results/gate_b.json
OPENVAF_OSDI_MINOR=3 openvaf-r spice/jart_vcm_v1b_var_ngspice.va -o jart_v1b_var.osdi
python spice/fit_device_layer.py --osdi jart_v1b_var.osdi --out src/thermospike/devices/data/hfox_pulse_maps.json  # fit 5
python spice/gate_original.py --osdi jart_v1b_var.osdi --reference Sim_Results_Cadence_JART_Original.csv --out docs/devices/results/gate_original.json
```

The reference traces for gate A2 are distributed by the authors of the simplified model (GitHub `vntinas/JART-TUD-VCM-memristor-model`) and are not copied here.
