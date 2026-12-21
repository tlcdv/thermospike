# Next step: a memristive network on open EEG (gate C, not run yet)

Gate C is fixed in `preregistration.md`. This file says how it will be run, so the next session starts from a decided design. Nothing here has been executed.

## Data

Open resting state EEG with eyes closed and eyes open segments (alpha is the marker that must move). Candidates, licence to be read in full before any download: the PhysioNet EEG Motor Movement/Imagery baseline runs (runs 1 and 2, 64 channels, 160 Hz) and the MPI Leipzig LEMON resting state set on OpenNeuro. Download goes to a temporary folder outside the repository; no EEG data is committed.

## Software reference (float64)

* Welch power spectrum, 2 s Hann windows, 50% overlap.
* Aperiodic exponent: straight line fit of log10 power against log10 frequency over 2 to 40 Hz with 7 to 14 Hz excluded.
* Peak alpha frequency: frequency of the largest residual peak (power above the aperiodic line) in 7 to 13 Hz.
* Lempel Ziv complexity (LZ76), on the signal binarised at its median, normalised by n / log2 n.

## Memristive core

* The spectral step is a matrix product: a window of samples times a bank of cosine and sine filters at 0.25 Hz spacing from 1 to 40 Hz. Each weight is a differential pair of HfOx cells (G+ minus G-), programmed with `PulseMapDevice` by write and verify (pulse until the read conductance passes the target), so programming error comes from the device dynamics, not from an assumed noise.
* Inputs are read voltages, outputs are column currents, read through an ADC of stated bit depth.
* Spiking part in Brian2: a delta modulator turns each channel into up and down spikes; complexity is computed on the spike train and on the median binarised signal, and both are reported.
* Three device seeds, each drawing device to device variability from the nine measured corners at 293 K. A second run at 310 K (body temperature) uses the nominal device, because corners exist at 293 K only.

## What could make gate C fail, said in advance

* The abrupt switching of this cell (no compliance current) may leave too few distinct conductance levels for a fine filter bank. If so, the result is FAILED, and the fix is a compliance transistor in the cell model, not a looser tolerance.
* 0.25 Hz resolution for peak alpha frequency needs long enough recordings; recordings shorter than 60 s are excluded before the run, not after.
