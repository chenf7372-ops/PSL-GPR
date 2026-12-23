# PSL-GPR

Reference implementation accompanying *Goal-oriented modal reduction for phased-array antennas using physics-structured Gaussian processes*.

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

The `data/` directory contains a synthetic NPZ archive and two small CSV summaries derived from supplementary Tables S8.5, S8.8 and S8.9. The CSV files contain only rounded aggregate errors for independent validation and repeated splits, not individual conditions, engineering inputs, design identifiers, FE snapshots, geometry, or model weights. Replaying them recomputes aggregate arithmetic; it does not regenerate the underlying engineering experiments. Full raw engineering datasets are not publicly available due to confidentiality.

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

This release does not include any confidential engineering data, solver inputs, actual mesh, trained parameters, or private paths.
