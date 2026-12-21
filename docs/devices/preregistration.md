# Device layer: tolerances fixed before any run

Written 2026-12-21, before any simulation in this branch was run. The commit that adds this file comes before the commits that add results, so the order can be checked in the history. A tolerance below is never changed after a run. A missed tolerance is reported as FAILED.

## What is simulated

The device is a filamentary HfOx valence change memory cell (oxygen vacancies move under the field and write the state; electrons carry the read current). The model is the simplified JART VCM of Ntinas et al. (SMACD 2023, doi:10.1109/SMACD58065.2023.10192107), which approximates the JART VCM v1b var model of Bengel et al. (IEEE TCAS-I 67(12), 2020, doi:10.1109/TCSI.2020.3018502) from Forschungszentrum Juelich. The equations and fitted coefficients are taken from the authors' published description and implemented here from scratch twice: once as an ngspice behavioural netlist and once in NumPy.

The original JART VCM v1b Verilog-A code is not used in this branch (see the README of this folder for why).

## Gate A1: the two implementations agree

Triangular sweep 0 to -1.3 V to 0 to +1.3 V to 0 at 1 V/s, initial state 0.010, state bounds 0.004 and 22 (units of 10^26 m^-3), at the nine corners of filament radius {40.5, 45, 49.5} nm and disc length {0.36, 0.40, 0.44} nm.

- Pass if, at every corner, the median absolute difference between log10|I| from ngspice and from NumPy is at most 0.02 decades, over all time points where both currents are at least 1 nA.

## Gate A2: the simplified model follows the original JART v1b var

Same sweep and corners. Reference: the published traces of the original JART VCM v1b var model run in Cadence, distributed by the authors of the simplified model.

- Pass if, at every corner, the median absolute difference between log10|I| of the ngspice model and of the reference is at most 0.1 decades, over all reference points where both currents are at least 1 nA.
- The 95th percentile of the same difference is reported, not gated.

## Gate B: the fitted device layer follows ngspice

Pulse programming at ambient temperatures {233, 273, 293, 310, 358} K: a train of identical SET pulses followed by a train of identical RESET pulses, with a small read voltage after each pulse. The fitted model in `thermospike.devices` predicts the read conductance after every pulse.

- Pass if, for every temperature, the median relative error of the read conductance against ngspice is at most 5% and the maximum is at most 15%.
- Pulse amplitude, width, count and read voltage are chosen once in `spice/pulse_train.py` and are the same for every temperature.

## Radiation dose

No compact model of HfOx cells includes a dose term that this branch could fit. The dose parameter exists in the interface and has no effect in the HfOx model. The basis is one measurement: TiN/HfO2/TiN cells showed no degradation up to 5 Grad(Si) under 1 MeV protons (He and Geer, MRS Proc. 1430, 2012, doi:10.1557/opl.2012.1101). Heavy ions, thermal cycling and full arrays with their CMOS are untested. No gate is set on dose.

## Gate C (phase 1 network, fixed now, run later)

A spiking network with memristive synapses computes three EEG markers on open resting EEG. A software reference in float64 computes the same markers on the same data. Three device seeds (each seed draws device to device variability).

- Peak alpha frequency: within 0.25 Hz of the reference.
- Aperiodic exponent of the power spectrum: within 0.10 of the reference.
- Lempel Ziv complexity (normalised): within 5% relative of the reference.
- Pass only if all three hold on every recording and every seed.

## Addendum, 2026-12-21 evening: the original JART VCM v1b var model

Written before any run of the original model. The owner approved compiling OpenVAF and opened access to Juelich DATA. The original Verilog-A file (JART VCM v1b var, doi:10.26165/JUELICH-DATA/FERGKU, CC0) is compiled with OpenVAF-Reloaded and loaded in ngspice through OSDI. The tolerances are the ones already fixed above; none is new.

Edits to the original file, only those needed to run it in ngspice, each listed in the edited copy: the ambient temperature `T0` becomes a parameter (it is a fixed local constant of 293 K in the original); the cycle to cycle variability events (`@(cross ...)`) and the persistent switch `trig` are removed, with the filament radius and disc length held at `rnew` and `lnew`. ngspice does not keep hidden state between evaluations, and with `rnew = rdet`, `lnew = ldet` and no events the removed code leaves the equations unchanged.

State bounds and start as in gate A: 0.004, 22 and 0.010 (10^26 m^-3).

- Gate A0 (setup check): the original model in ngspice against the published Cadence traces of the same model, nine corners, same sweep. Pass if the median absolute log10 current difference is at most 0.1 decades at every corner.
- Gate A3: the simplified model (ngspice netlist of this branch) against the original model in ngspice, nine corners at 293 K, same sweep and metric, tolerance 0.1 decades at every corner.
- Gate A4: the same comparison for the nominal device at 233, 273, 310 and 358 K, tolerance 0.1 decades at every temperature.
- Gate B2: the fitted device layer (fit 3) against full ngspice pulse trains of the original model, protocol of gate B, five temperatures, median relative error at most 5% and maximum at most 15% at every temperature.

## Addendum, 2026-12-21 night: pulse edges and the solver settings of the gate B2 reference

Written before the official rerun of gate B2. The tolerances do not change: median relative error at most 5% and maximum at most 15% at every one of the five temperatures.

What was seen before writing this, stated so the reader can weigh it. Gate B2 with fit 5 failed at 273 K only (maximum 93.7% at pulse 42). Three diagnostics followed, all at 273 K on the nominal device:

1. The 1 ns edges of each pulse move the state by about 0.2% of the change over the whole pulse. The read window moves it by less than 1e-7 of the state.
2. The fit integrated the time to move through the state with the trapezoid rule on a grid with linear interpolation. Near switching the integrand changes by a large factor per grid cell, so each pulse moved the state slightly too little. An exact integral, with the logarithm of the integrand linear inside each cell, removes that bias.
3. The reference transient itself was not converged. Run again with `reltol` 1e-7 and 1e-9 (from 1e-5) and `vntol` 1e-12 and 1e-14 (from 1e-9), the SET pulse of the original at 273 K ends in a different state and the RESET comes one pulse earlier. Between `reltol` 1e-9 and 1e-10 the read conductance changes by at most 0.26% at 273 K and at most 0.01% at the other temperatures. The old reference differs from the 1e-10 run by up to a factor of 12.6 at 273 K and by up to 0.7% at the other temperatures.

An offline chain at 273 K, with both corrections and a converged reference, gave a maximum relative error of 3.0%; without the edges, 10.2%. The other four temperatures were not checked offline before this addendum.

Changes for the official rerun, nothing else:

- Reference: the gate B2 pulse trains of the original model run with `.options method=gear reltol=1e-9 abstol=1e-15 vntol=1e-14 maxord=2`, maximum step 0.5 ns as before. Gates A0, A3 and A4 keep their settings and results.
- Fast layer (fit 6): the time integral uses the exact rule of point 2, stored as the logarithm of dt per unit log state on every fifth point of the 4001 point grid. Each rise and fall edge is a staircase of 16 equal voltage steps at the midpoint voltages, each lasting 1/16 ns, chained at fit time on the full grid and stored as the change of log state over one rise and over one fall, for SET and RESET, at every nominal temperature and every corner. The read window and the gaps at 0 V stay out, per point 1.
