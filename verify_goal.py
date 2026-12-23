"""Numerical checks for the training Gram matrices and selected bases."""
import numpy as np
from run_example import synthetic
from goal_selection import build_pool, select, selected_bases, balanced_bases, truncation_scales
from rf import planar_fit, scan_direction, C_M_S


def main():
    groups,xy,w,mech,therm,m,t=synthetic()
    train=groups<10
    q=np.tile([4e9,12.,-7.],(train.sum(),1))
    pool=build_pool(m[train],t[train],therm[-1][train],xy,w,q,(3,3))
    keep,quota=select(pool,4)
    assert sum(quota)==4 and len(keep)==4
    for strategy in ("energy","contiguous","greedy"):
        ids,quota=select(pool,4,strategy=strategy)
        assert len(set(ids))==4 and sum(quota)==4
        bm,bt=selected_bases(pool,ids)
        for p in (bm,bt):
            np.testing.assert_allclose(p@p.T,np.eye(len(p)),atol=1e-10)
    tail=sorted(set(range(pool.size))-set(keep))
    phi=np.vstack((pool.basis_m,pool.basis_t))
    fields=(pool.coeff[:,tail]@phi[tail]).reshape(train.sum(),len(xy),3)
    paths=(fields@scan_direction(q[0,1],q[0,2])).T
    residual,slopes=planar_fit(xy,w,paths)
    expected=np.r_[np.sqrt(np.mean(slopes[1]**2))*180/np.pi*1e6,
                   np.sqrt(np.mean(slopes[0]**2))*180/np.pi*1e6,
                   np.sqrt(np.mean(np.average(residual**2,axis=0,weights=w)))*180/np.pi*1e3*(2*np.pi*q[0,0]/C_M_S*1e-3),
                   np.sqrt(np.mean(np.sum(pool.coeff[:,tail]**2,axis=1)))]
    np.testing.assert_allclose(truncation_scales(pool,keep),expected,rtol=1e-9,atol=1e-10)
    for rows,dual in balanced_bases(pool,4,quotas=(2,2))[:2]:
        np.testing.assert_allclose(dual@rows.T,np.eye(len(rows)),atol=1e-10)
    print("Goal selection checks passed: exact tail Gram, rank quotas, dual bases.")


if __name__ == "__main__":
    main()
