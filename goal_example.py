"""Small synthetic demonstration of matched-budget basis selection and prediction."""
from warnings import catch_warnings, simplefilter
import numpy as np
from sklearn.exceptions import ConvergenceWarning
from run_example import synthetic, reference_metrics
from model import fit_mechanical, fit_thermal
from goal_selection import build_pool, select, selected_bases, balanced_bases
from rf import preproject, propagate, direct


def run():
    groups, xy, w, mech, therm, m, t = synthetic()
    tr, te = groups < 10, groups >= 10
    queries = np.tile([4e9, 12., -7.], (tr.sum(),1))
    pool = build_pool(m[tr],t[tr],therm[-1][tr],xy,w,queries,(3,3))
    truth = reference_metrics(xy,w,m[te]+t[te],*queries[0])
    for method in ("energy", "contiguous", "greedy", "balanced"):
        if method == "balanced":
            (bm,dm),(bt,dt),quota = balanced_bases(pool,4)
        else:
            ids,quota = select(pool,4,strategy=method)
            bm,bt = selected_bases(pool,ids)
            dm,dt = bm,bt
        with catch_warnings():
            simplefilter("ignore", ConvergenceWarning)
            fm = fit_mechanical(*(x[tr] for x in mech),m[tr],rank=quota[0],basis=bm,dual=dm,maxiter=8)
            ft = fit_thermal(*(x[tr] for x in therm),t[tr],rank=quota[1],basis=bt,dual=dt,maxiter=8)
        cm,_ = fm.posterior(*(x[te] for x in mech))
        ct,_ = ft.posterior(*(x[te] for x in therm))
        coeff = np.column_stack((cm,ct))
        basis = np.vstack((bm,bt))
        ops = preproject(xy,w,basis.reshape(-1,len(xy),3))
        y = propagate(ops,coeff,*queries[0])
        full = direct(xy,w,(coeff@basis).reshape(-1,len(xy),3),*queries[0])
        for key in y:
            np.testing.assert_allclose(y[key],full[key],atol=1e-10,rtol=1e-8)
        proj = np.column_stack((m[te].reshape(te.sum(),-1)@dm.T,t[te].reshape(te.sum(),-1)@dt.T))
        yp = propagate(ops,proj,*queries[0])
        proj_mae = np.abs(yp["elevation_pointing_error_deg"]-truth["elevation_pointing_error_deg"]).mean()
        pred_mae = np.abs(y["elevation_pointing_error_deg"]-truth["elevation_pointing_error_deg"]).mean()
        print(f"{method:12s} {quota} {proj_mae:.6g} {pred_mae:.6g} degrees")


if __name__ == "__main__":
    print("Synthetic only: strategy, allocation, projection MAE, prediction MAE")
    run()
