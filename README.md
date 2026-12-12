# PSL-GPR

Reference implementation of physics-structured Gaussian process regression
for thermomechanical displacements and reduced-space aperture metrics.

## Quick start

Use Python 3.10 or newer in an isolated environment. From this directory run

    python -m pip install -r requirements.txt
    python -B verify.py
    python -B run_example.py
    python -B replay.py tables

The example generates a toy grid and artificial fields in memory from a fixed
random seed. It prints diagnostic metrics and writes no files. The small ranks
and short optimization budget keep the demonstration fast. The numbers are
illustrative and cannot reproduce the engineering benchmarks.

The synthetic example uses 128 posterior draws per condition. It computes the standard deviation with divisor M (ddof=0) and applies a numerical floor of 1e-12 in each output's units. Reference gain is computed by coherent summation of the area-weighted, detrended phase phasors. Predicted and projected gains use the quadratic approximation in Eq. (20). The gain discrepancy in Eq. (22) therefore includes both POD projection and gain approximation effects. The numerical equivalence checks in verify.py use the same quadratic gain formula for all three evaluation paths.

## Method and interfaces

- **features.py** converts named arrays into mechanical and thermal feature
  blocks. Each column has one value per condition. Prepared blocks can also
  be passed directly to the fitting functions.
- **kernels.py** implements sliced ARD radial basis kernels, channel-weighted
  load inner products and the zero-excitation gate.
- **model.py** fits a zero-reference POD basis and independent Gaussian
  processes per mode. Set weighted=False in fit_mechanical for the shared
  load weight. Supply thermal increments separately, omit Young's modulus
  from thermal structure inputs and use positive expansion coefficients.
  The training fold determines the RMS scales, expansion reference and gate.
- **rf.py** provides direct reconstruction-based evaluation, spatial-moment
  reuse, modal preprojection and partitioned phase commands. Use millimetres
  for coordinates and displacement, hertz for frequency, degrees for scan
  angles and radians for phase commands. Supply nonnegative quadrature
  weights with a positive sum and noncollinear aperture coordinates.
- **calibration.py** implements condition scores, grouped out-of-fold
  refitting via a callback, design-level maxima, interval clipping and
  Winkler scores. For truncation adjustment, pass the projected reference
  outputs to calibrate and use the returned RMS in interval. Fit each basis
  inside its training fold. Empirical condition coverage does not imply
  simultaneous coverage for every condition in a design.

## Array conventions

Input blocks have shape (conditions, features). Uniform excitation and
expansion are vectors. Snapshot arrays have shape (conditions, nodes, 3)
in aperture x, y and normal order. A flattened snapshot row uses node-major
order. Choose a rank no greater than the numerical rank of each training
snapshot matrix. The thermal gate requires a positive median scaled gradient
norm. The posterior returns modal means and standard deviations. Pass
include_noise=True to include observation noise.

Use preproject with a basis shaped (modes, nodes, 3) and propagate with
coefficients on the final axis. The example handles one scan query per
batch. Run verify.py to check load linearity, thermal constraints, agreement
between all three RF paths, phase compensation and grouped calibration.

## Reproducing the reported statistics

Run the following command from the repository root with Python 3.10 or newer.
The replay uses only the standard library.

    python -B replay.py tables

Expected checks include the following results.

- Table 8. Mean elevation coverage rises from 73.7% to 87.3% with truncation adjustment.
- Table 9. Pooled phase RMS falls from 10.398 to 3.641 degrees for 32 partitions and 8-bit commands. Gain improves in 117 of 118 conditions.
- Table S20. Learned weights reduce total error in all ten paired draws. The median relative reduction is 32.8%.

The five files in tables/ contain derived experimental statistics. Case and
design labels are pseudonyms. Some records report individual condition
metrics and squared norms. No engineering input vectors, design split lists,
mesh coordinates, FE snapshots or trained model files are included.
The replay aggregates archived scores and errors. It cannot regenerate
per-condition predictions, calibration intervals or timings from raw inputs.

### Summary replay

The replay command expects five CSV files in its argument directory.
Use the standard Python interpreter without optimization so that assertions
are enabled. It checks summary arithmetic without refitting a surrogate.

| Input | Interpretation |
| --- | --- |
| table8_splits.csv | Covered and test counts, widths and Winkler scores by metric, method and split. Report equal-weight split means and sample SD of coverage. |
| table8_oof_quantiles.csv | OOF multipliers by metric, method and split at 90% nominal coverage. |
| table9_cases.csv | Phase RMS in degrees and gain recovery in dB per configuration and condition. Improvements exceed 1e-9 dB. |
| case_sums.csv | Reference energy and residual sums of squares per condition and training draw. |
| paired_by_training_set.csv | Paired errors by training draw for consistency checks. |

For Table S20, compute pooled errors for each draw before taking the median
of the paired percentage reductions. Each draw uses the same holdout.

## Optional training on your own arrays

To fit the two branches on a compatible numeric archive that you supply, run

    python -B train_sample.py my_sample.npz

### Training sample

Use a numeric NumPy archive (no Python objects). Each condition belongs to
one design. Supply the following arrays, with N conditions and P aperture nodes.

| Array | Shape | Meaning |
| --- | --- | --- |
| design, train | (N,) each | Integer group and boolean training mask. Keep designs disjoint. |
| mechanical_structure, loads | (N, S), (N, L) | Structural inputs and uncentered generalized loads |
| thermal_structure, transport | (N, T), (N, H) | Thermal structure and heat transfer features |
| gradient, uniform, expansion | (N, G), (N,), (N,) | Gradient features, uniform excitation and positive expansion coefficient |
| xy_mm, weights | (P, 2), (P,) | Aperture coordinates and area weights |
| mechanical_mm, thermal_mm | (N, P, 3) each | Mechanical displacement and thermal increment in local aperture axes |

The sample runner fits 12 mechanical and 18 thermal modes. It reports the
pooled relative displacement error in percent and compares two evaluations
of the same predicted field at 3 GHz, 15 degrees azimuth and 10 degrees
elevation. The illustrative query omits manufacturing offsets. This is a
separate demonstration with a smaller training set. Kernel parameters near
optimizer bounds may trigger convergence warnings. Inspect these when
adapting the model to new training sets.

