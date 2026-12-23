"""Train on a caller-provided sample and check full and reduced RF evaluations."""
import argparse
import json

import numpy as np
from threadpoolctl import threadpool_limits

from model import fit_mechanical, fit_thermal
from rf import direct, preproject, propagate


def evaluate(data, mechanical_rank=12, thermal_rank=18, maxiter=85):
    train = data["train"]
    groups = data["design"]
    if train.dtype != bool or groups.ndim != 1 or groups.shape != train.shape:
        raise ValueError("Use one boolean train flag and one design label per row.")
    test = ~train
    if not train.any() or not test.any() or set(groups[train]) & set(groups[test]):
        raise ValueError("Use nonempty, disjoint training and test designs.")
    xy, weights = data["xy_mm"], data["weights"]
    m = data["mechanical_mm"]
    t = data["thermal_mm"]
    if m.shape != t.shape or m.shape != (len(train), len(xy), 3):
        raise ValueError("Snapshot dimensions must be conditions by nodes by three.")
    mech = (data["mechanical_structure"], data["loads"])
    therm = tuple(data[k] for k in ("thermal_structure", "transport", "gradient",
                                    "uniform", "expansion"))
    fm = fit_mechanical(*(x[train] for x in mech), m[train], rank=mechanical_rank, maxiter=maxiter)
    ft = fit_thermal(*(x[train] for x in therm), t[train], rank=thermal_rank, maxiter=maxiter)
    cm, _ = fm.posterior(*(x[test] for x in mech))
    ct, _ = ft.posterior(*(x[test] for x in therm))
    coeff = np.column_stack((cm, ct))
    basis = np.vstack((fm.modal.modes, ft.modal.modes))
    pred = (coeff @ basis).reshape(-1, len(xy), 3)
    truth = m[test].astype(float) + t[test]
    rel = np.linalg.norm(pred - truth) / np.linalg.norm(truth)
    # Illustrative common query, with no manufacturing shape term.
    query = (3e9, 15., 10.)
    ops = preproject(xy, weights, basis.reshape(-1, len(xy), 3))
    reduced = propagate(ops, coeff, *query)
    full = direct(xy, weights, pred, *query)
    reference = direct(xy, weights, truth, *query)
    for key in full:
        np.testing.assert_allclose(reduced[key], full[key], atol=1e-10, rtol=1e-8)
    return {"train_conditions": int(train.sum()), "test_conditions": int(test.sum()),
            "train_designs": len(set(groups[train])), "test_designs": len(set(groups[test])),
            "nodes": len(xy), "pooled_relative_L2_percent": float(100 * rel),
            "direct_reduced_agreement": True,
            "query_MAE": {k: float(np.abs(v - reference[k]).mean()) for k, v in reduced.items()}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sample", help="Numeric NPZ file following the documented schema")
    parser.add_argument("--mechanical-rank", type=int, default=12)
    parser.add_argument("--thermal-rank", type=int, default=18)
    parser.add_argument("--maxiter", type=int, default=85)
    args = parser.parse_args()
    with np.load(args.sample, allow_pickle=False) as arrays, threadpool_limits(limits=1):
        print(json.dumps(evaluate(dict(arrays), args.mechanical_rank, args.thermal_rank, args.maxiter), indent=2, allow_nan=False))
