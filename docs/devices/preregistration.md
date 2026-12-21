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
