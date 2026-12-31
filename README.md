# PSL-GPR

Reference implementation accompanying *Goal-oriented modal reduction and physics-structured learning for predicting beam pointing across phased-array designs*.

This repository provides a portable implementation of zero-reference POD, physics-structured mechanical and thermal-increment GP regression, goal-oriented joint greedy mode selection, static balanced basis construction, reduced-space output evaluation, and grouped calibration.

## Installation and examples

Python 3.10 or newer:

```sh
python -m pip install -r requirements.txt
python -B verify.py
python -B verify_goal.py
python -B goal_example.py
python -B run_example.py
python -B replay.py data
```

The examples use a fixed-seed artificial 20-node grid with 30 conditions from 15 toy designs. They are algorithm demonstrations, not engineering benchmark reproductions. All basis construction and GP fitting in the examples use training designs only.

## Repository structure

- `model.py`, `kernels.py`, `features.py`: zero-reference POD and independent physics-structured modal GPs; selected reconstruction and dual basis rows can be passed to the fit routines.
- `goal_selection.py`: training-only candidate Gram matrices, energy and contiguous selectors, joint greedy selection, and static balanced basis reconstruction.
- `rf.py`: direct and reduced-space evaluation on supplied arrays.
- `calibration.py`: grouped out-of-fold refitting and prediction intervals.
- `goal_example.py`: matched-total-rank demonstration, comparing projection and prediction on held-out synthetic designs.
- `verify.py`, `verify_goal.py`: numerical verification of core identities, including exact training-tail Gram values, basis quotas, and biorthogonality.
- `run_example.py`: grouped calibration on synthetic data.
- `train_sample.py`, `generate_sample.py`: fit supplied arrays and regenerate the included artificial archive.
- `replay.py`: arithmetic replay of published aggregate statistics.

## Data

The data directory includes a synthetic NPZ archive and three rounded summaries.

- [Independent elevation errors](data/independent_elevation.csv) cover 177 conditions on 25 independent Dataset I designs (Figs. 8 and 9). The file compares joint greedy selection with self-allocated static balancing using refitted predictors. Branch counts coincide at ranks 30 and 36. At ranks 20 and 24, the matched-count balanced results in Table S4 use different allocations.
- [Rank-30 error decomposition](data/elevation_decomposition_rank30.csv) reports the 18/12 comparison in Table S6 and Fig. 9. The three routes are joint greedy selection, mapping 48 predictions to balanced coordinates, and direct refitting in balanced coordinates. Use the reported signed interaction for this comparison. Reconstructing it from rounded RMS values introduces rounding error. Independently rounded components can differ from the reported total by 0.01 squared microdegrees.
- [Repeated splits](data/repeated_split_mae.csv) give five splits each for Dataset I at rank 30 and Dataset II at rank 20, two of the settings summarized in Table S7. Statistics calculated from rounded entries can differ slightly from those calculated before rounding.

Units are microdegrees (udeg) for elevation, squared microdegrees (udeg2) for mean squares and interactions, and millidegrees (mdeg) for phase. The replay script checks aggregate arithmetic and uses Table S6 for rank-30 ratios and interactions when available. For joint greedy selection, the displayed RMS values give 3.59 after division, while the mean squares give 3.58 as in Fig. 9. The engineering inputs, design identifiers, FE fields, meshes and fitted models remain confidential.

### Changes since v1.0.1

The revised independent elevation summary updates eight prediction MAEs, four regression RMS errors and seven prediction RMS errors. Projection errors and the repeated split data are unchanged. The rank-30 decomposition is new. The replay script now reads the decomposition. Model code is unchanged.

```sh
python -B generate_sample.py data/synthetic_sample.npz
python -B train_sample.py data/synthetic_sample.npz --mechanical-rank 2 --thermal-rank 2 --maxiter 8
```

### Array interface

The NPZ uses standard numeric arrays (no pickled objects):

| Array | Shape |
| --- | --- |
| design, train | (N,) |
| mechanical_structure, loads | (N,S), (N,L) |
| thermal_structure, transport, gradient | (N,T), (N,H), (N,G) |
| uniform, expansion | (N,) |
| xy_mm, weights | (P,2), (P,) |
| mechanical_mm, thermal_mm | (N,P,3) |

Use disjoint design groups, positive expansion, and compatible mesh topology. Fields are in millimetres, queries in Hz and degrees. Thermal structure excludes Young's modulus. The candidate basis is computed from training snapshots only, with thermal increments normalized by their training expansion ratio before POD and restored to physical units for mode-selection metrics. The selected reconstruction and dual rows are shared across conditions. For original POD subsets, the two bases coincide; for static balancing they are biorthogonal. All comparisons use the same queries and reference fields.

This release does not include any confidential engineering data, solver inputs, actual mesh, trained parameters.
