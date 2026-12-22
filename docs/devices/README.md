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
| Gates A0, A3, A4, B2 | `spice/gate_original.py` | The same checks against the original JART VCM v1b var model compiled for ngspice |
| Edge check | `spice/edge_convergence.py` | How many voltage steps the staircase model of a 1 ns edge needs |
| 250 K diagnostic | `spice/blend_250k.py` | The fast layer between two measured temperatures against the original (not a gate) |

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
| B2 | fitted layer against original pulse trains, 5 temperatures | fit 3: FAILED at 273, 310, 358 K; fit 6: PASS at all five (next section) |

A0 shows that the compiled original in ngspice reproduces Cadence, so the reference is sound.

Why A3 and A4 fail: the original asks the solver for 5 ps steps whenever the state moves fast, so 22,106 of its 27,498 time points (nominal device, 293 K) sit inside the two switching instants, where a timing offset of milliseconds gives a large current gap. The preregistered metric takes the median over the reference's own time points, so it measures the switching instants. Resampled on a uniform 1 ms grid (a diagnostic, not a gate), the two models agree to a median of 0.0017 to 0.0019 decades at 233, 293 and 358 K, and SET and RESET voltages agree within 15 mV and 6 mV. The gates stay FAILED as written.

Why B2 fails with fit 3, and what it means for the fitted layer: under pulse trains the simplified model itself departs from the original. Its read conductance in the high resistance state is 5% to 10% lower (293 K: 1.17e-5 against 1.29e-5 S), and near the abrupt thresholds it switches one or two pulses earlier or later (310 K: SET on pulse 6 against 7; 273 K: the original SETs on pulse 40, the simplified model not at all; 358 K: RESET on pulse 47 against 48). The original computes the electronic current from a Schottky and tunnelling barrier that depends on the local temperature; the simplified formula was fitted at one temperature. The fitted layer of fit 3 follows the simplified model (gate B), so it carries these differences.

### Refit from the original model (fits 4, 5 and 6)

The original's thermal network has no heat capacity, so at a fixed cell voltage its state still obeys one equation dn/dt = f(n) and the tau method of fit 3 applies. `spice/jart_vcm_v1b_var_ngspice.va` has a parameter `fixN` (edit 9, default off) that holds the state, so an ngspice operating point at the pulse voltage gives the original's ionic rate at that state (4001 states per pulse voltage, temperature and corner).

At RESET voltages some operating points return a rate far below their neighbours (in the sweeps inspected at 233 and 293 K, 50 to 230 decades lower), sometimes for several neighbouring states in a row. Fits 4, 5 and 6a replaced isolated points with a 9 point median test, which cannot remove a run of 5 or more. Fit 6 pairs the jumps instead (`repair` in `spice/fit_device_layer.py`). A run opens at a step below minus J between neighbouring valid states, with J = ln(1e10) nats, and closes at the first later step above J that lands no more than J below the last valid point before the run. The points in between are interpolated in log rate, and the median test then runs on the rest. A rise above J with no open run raises an error, and so does a run that never closes, more than 5% of a sweep needing repair, or a large step left after repair. In fit 6 the RESET plateau sweeps needed 14 to 40 repaired points out of 4001 (longest run 4), the RESET edge sweeps up to 51 per voltage step, and the SET and read sweeps none. Each table records its counts in the JSON (`repaired_points`, `repaired_longest_run`, `edge_repaired_points`). Gate B2 checks the outcome against full transients of the original model.

What these points are is not established. An earlier version of this page, and the wording of the 2026-12-22 addendum in `preregistration.md` ("cold solution", "cold run"), called them a second, cold solution of the electro thermal loop; that wording is superseded here, since the preregistration text stays as committed; the independent review run on 2026-12-22 showed that this is not supported. With tight DC options in the operating point runs (`.options reltol=1e-9 abstol=1e-18 vntol=1e-20 gmin=1e-15`) no such point appeared in any plateau sweep, nor in any of the 64 RESET edge levels of the worst corner (49.5 nm, 0.36 nm, 293 K) and of the nominal device at 233 K. The fit runs ngspice with its default tolerances (reltol 1e-3, vntol 1e-6 V), while V(ion), which carries the rate, is about 1e-15 V. The points are most likely a DC solution accepted too early under loose tolerances. The same review found that default tolerances also leave smaller errors that the repair cannot see: in the 233, 273 and 293 K RESET plateau sweeps the rate is low by a factor of 1.6 to 2.3 at n 0.007 to 0.03, a kink of the model sits 6 to 11 grid points from its place in the tight solution (the rate is wrong there by up to a factor of 14), and the stored log_dtdx differs from the tight solution by up to 2.75 at 273 K. With only the nominal plateau tables replaced by tight ones, B2 still passes (273 K maximum 1.92% becomes 1.17%). These numbers are findings of the review and are not yet reproduced by a committed script. The repair is a guard, not a physical model, and the next fit should run the operating points with tight options.

| Fit | Source of the switching rate | Source of the read conductance | Edges | Gate B2 (original pulse trains) |
|---|---|---|---|---|
| 3 | simplified netlist | simplified formula | no | FAILED at 273, 310, 358 K (`results/gate_original_fit3.json`) |
| 4 | original model | simplified formula | no | FAILED at 273 and 358 K (`results/gate_original_fit4.json`) |
| 5 | original model | original model (read current at -0.2 V, per temperature and corner) | no | FAILED at 273 K only (`results/gate_original_fit5.json`) |
| 6a | as fit 5, exact time integral | as fit 5 | 16 steps | PASS at all five, withdrawn after review (`results/gate_original_fit6a.json`) |
| 6 | as fit 6a, corrected | as fit 5 | 32 steps | PASS at all five (`results/gate_original.json`) |

Fit 5 failed at 273 K (maximum 93.7% at pulse 42). There the SET lands on the last SET pulse (pulse 40), in the middle of the runaway, and fit 5 left the cell less fully set (read conductance 6.04e-4 against 6.13e-4 S), so its RESET came two pulses early. Two causes were found and fixed in fit 6, as written in the night addendum of `preregistration.md` before the rerun: fit 5 left out the 1 ns pulse edges, during which the state moves on the same timescale as the runaway, and its trapezoid rule for tau moved the state slightly too little per pulse near switching. The same addendum tightened the solver settings of the gate B2 reference transients (`reltol` 1e-9, `vntol` 1e-14), because the old reference was not converged at 273 K.

What fit 6 stores (`hfox_pulse_maps.json`): the logarithm of dt per unit log state on every fifth point of the 4001 point grid, integrated exactly with the logarithm linear inside each cell; and the change of log state over one rise and over one fall edge, each edge a staircase of 32 equal voltage steps at the midpoint voltages, chained on the full grid. A pulse in the fast layer is rise, plateau, fall. The read window and the gaps at 0 V are left out of the layer. Before writing the file, the fit asserts that every plateau, rise and fall change goes in the direction of the pulse at every temperature and corner and that the plateau map keeps the order of states.

Fit 6a and why it was withdrawn. The first build of fit 6 (16 step edges) passed B2 at all five temperatures. An independent review then found two defects. The time table accumulated time from the slow end of the grid, so in a RESET table with a large total time a short step was lost in rounding, and on runs of cells whose time rounded to zero a RESET could raise the state. And runs of failed points in the edge sweeps survived the median test: on corner 6 (49.5 nm, 0.36 nm) at 293 K the RESET edge changes went the wrong way at most states, and the review measured one depress taking every state from 0.02 to 21 up to 21.95. The nominal B2 trains did not expose either defect: fit 6a passed, and the corrected fit 6 moves the B2 maxima by at most 1.3 percentage points (273 K: 3.21% to 1.92%). Both were corrected (forward integration from the start state with a sparse table of cell time sums; jump pairing in the repair) and the correction was written in the 2026-12-22 addendum of `preregistration.md` before the official refit and rerun. Tolerances and protocol did not change.

Edge staircase convergence (`results/edge_convergence.json`, nominal device, fast layer only). With 16, 32 and 64 steps per edge the SET and RESET switch on the same pulses (273 K: 40 and 42; 293 K: 14 and 65). The read conductance with 16 steps differs from 64 steps by up to 1.71% at 273 K (pulse 42), above the 1.5% fixed for this check, so 16 steps FAILED. 32 steps differ from 64 by at most 0.39% (273 K) and 0.0076% (293 K), within the rule, and fit 6 uses 32.

Fit 6 (official rerun), relative error of the read conductance after each of the 100 pulses against the original (tolerance: median 5%, max 15%):

| Ambient | Median | Max | Pulse of the max | Result |
|---|---|---|---|---|
| 233 K | 0.0003% | 0.0005% | 27 | PASS |
| 273 K | 0.083% | 1.92% | 42 | PASS |
| 293 K | 0.012% | 5.94% | 65 | PASS |
| 310 K | 0.014% | 2.80% | 58 | PASS |
| 358 K | 0.007% | 0.32% | 48 | PASS |

The reference transients of the rerun are identical to those of the fit 6a run. The maxima sit on the pulse where the state switches abruptly. A0 passes and A3 and A4 fail as before (same script, same settings).

Between measured temperatures (diagnostic, not a gate, `results/blend_250k.json`): at 250 K the fast layer blends 233 and 273 K and the original was run with the gate B2 settings. Median and maximum relative error 4.97% and 4.98% (pulse 40). The cell does not switch at 250 K; the error comes from the state, which creeps too far in the blended layer (the read conductance of a 250 K sweep at the layer's state is just as far off), so linear blending of the change in log state overestimates the slow creep between two tables. No tolerance was fixed for it.

Fit 6 is the default (`hfox_pulse_maps.json`); fit 3 is kept as `hfox_pulse_maps_simplified.json`. The maps of fit 5 are not shipped; they are in the history at commit 40863d3. Gate B (fit 3 against the simplified model) is unchanged and is no longer the target.

## Limits

* The cell switches abruptly in both directions (filamentary runaway) and the model has no compliance current. Analog programming in this model means the slow creep before switching and the tail after it. A transistor or a series resistor that limits the SET current is the usual fix and is not modelled yet.
* In the simplified model (`JartTudVcm`) temperature acts only on ionic motion; its current formula was fitted at 293 K. The default fitted layer reads conductance from the original model, which includes the temperature dependence of the electronic current.
* No read noise, no retention drift, no cycle to cycle variability. `PulseMapDevice` exposes read noise and drift as explicit assumptions with default zero.
* Radiation dose is accepted and ignored. Evidence: TiN/HfO2/TiN cells showed no degradation up to 5 Grad(Si) under 1 MeV protons (He and Geer, MRS Proc. 1430, 2012, doi:10.1557/opl.2012.1101). One study, single cells, protons only.
* ngspice clamps divisors smaller than about 1e-32 in behavioural expressions. The netlist is written so that no intermediate is that small; an earlier version that divided by the elementary charge underestimated ionic motion by a factor of about 1.2e10.
* Near the abrupt switching, a transient with a coarse time step can leave the physical range (seen once at 0.1 ns steps for a 100 ns pulse). Gate B uses 0.5 ns steps and checks that every state stays in range.
* The fast layer leaves out the read windows and the gaps at 0 V between pulse and read; gates B and B2 include them in the reference.
* Between two measured temperatures the layer blends the neighbouring tables linearly per sub step (rise, plateau, fall). At 250 K this overestimates the creep and the read conductance is off by about 5% (diagnostic above).
* The nine variability corners are measured tables at 293 K but are not checked against full transients.
* The rate sweeps of fit 6 ran ngspice with default DC tolerances. The independent review of 2026-12-22 (numbers not yet reproduced by a committed script) found that this leaves errors the repair cannot see: in the 233, 273 and 293 K RESET plateau sweeps the rate is low by a factor of 1.6 to 2.3 at n 0.007 to 0.03, a model kink is displaced by 6 to 11 grid points, and log_dtdx is off by up to 2.75 at 273 K. B2 passes with these tables and with tight ones. The next fit should use tight operating point options (`.options reltol=1e-9 abstol=1e-18 vntol=1e-20 gmin=1e-15`).
* The edges are chained on the full 4001 point grid, but the file stores `rise_dx` and `fall_dx` on every fifth point and the fast layer interpolates between those 801 points. At 273 K on the SET fall edge near the runaway onset (n 0.043 to 0.047) the interpolation differs from the full grid chain by up to 0.34 in log state; on the RESET edges by at most 0.0013. Gate B2 passes with the interpolated values.

## Reproduce

```
sudo apt-get install ngspice            # ngspice 42 was used
python spice/gate_a.py --reference Sim_Results_Cadence_JART_Original.csv --out docs/devices/results/gate_a.json
python spice/fit_device_layer.py --out src/thermospike/devices/data/hfox_pulse_maps_simplified.json   # fit 3
python spice/gate_b.py --out docs/devices/results/gate_b.json
OPENVAF_OSDI_MINOR=3 openvaf-r spice/jart_vcm_v1b_var_ngspice.va -o jart_v1b_var.osdi
python spice/edge_convergence.py --osdi jart_v1b_var.osdi --out docs/devices/results/edge_convergence.json
python spice/fit_device_layer.py --osdi jart_v1b_var.osdi --edge-levels 32 --out src/thermospike/devices/data/hfox_pulse_maps.json  # fit 6
python spice/gate_original.py --osdi jart_v1b_var.osdi --reference Sim_Results_Cadence_JART_Original.csv --out docs/devices/results/gate_original.json
python spice/blend_250k.py --osdi jart_v1b_var.osdi --out docs/devices/results/blend_250k.json   # diagnostic
```

The reference traces for gate A2 are distributed by the authors of the simplified model (GitHub `vntinas/JART-TUD-VCM-memristor-model`) and are not copied here.
