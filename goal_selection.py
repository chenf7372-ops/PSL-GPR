"""Training-only goal-oriented subset selection and static balanced reduction.

The candidate rows are uncentered, orthonormal POD modes within each branch.
Coefficients supplied here are in physical displacement units.
"""
from dataclasses import dataclass
import numpy as np
from rf import C_M_S, preproject, scan_direction
from model import zero_reference_pod

DEFAULT_WEIGHTS = (0.40, 0.25, 0.25, 0.10)


@dataclass
class Pool:
    basis_m: np.ndarray
    basis_t: np.ndarray
    coeff: np.ndarray
    operators: tuple
    slope_x: np.ndarray
    slope_y: np.ndarray
    phase_gram: np.ndarray
    grams: np.ndarray
    energy: np.ndarray

    @property
    def rm(self):
        return len(self.basis_m)

    @property
    def size(self):
        return self.coeff.shape[1]


def build_pool(mechanical, thermal, expansion, xy, area, queries, ranks):
    """Construct candidate modes and training Gram matrices; queries are Hz, deg, deg."""
    expansion = np.asarray(expansion, float)
    if np.any(expansion <= 0):
        raise ValueError("Positive thermal-expansion coefficients required.")
    ratio = expansion / expansion.mean()
    bm, cm = zero_reference_pod(mechanical, ranks[0])
    bt, ct = zero_reference_pod(thermal / ratio[:, None, None], ranks[1])
    c = np.column_stack((cm, ct * ratio[:, None]))
    ops = preproject(xy, area, np.vstack((bm, bt)).reshape(-1, len(xy), 3))
    G, B = ops
    queries = np.asarray(queries, float)
    if queries.shape != (len(c), 3) or np.any(queries[:, 0] <= 0):
        raise ValueError("One positive-frequency query per training snapshot required.")
    s = np.stack([scan_direction(az, el) for _, az, el in queries])
    bx, by = np.einsum("kai,ni->kna", B, s) * (180 / np.pi * 1e6)
    waves = 2 * np.pi * queries[:, 0] / C_M_S * 1e-3
    phase = np.einsum("aibj,ni,nj->nab", G, s, s)
    phase *= (180 / np.pi * 1e3 * waves[:, None, None])**2
    x, y = c * bx, c * by
    grams = np.stack((y.T @ y / len(c), x.T @ x / len(c),
                      np.einsum("na,nab,nb->ab", c, phase, c) / len(c)))
    return Pool(bm, bt, c, ops, bx, by, phase, grams, np.mean(c*c, axis=0))


def _core(pool, core):
    m, t = core
    if not (0 <= m <= pool.rm and 0 <= t <= pool.size-pool.rm):
        raise ValueError("Invalid core quotas")
    return tuple(range(m)) + tuple(range(pool.rm, pool.rm+t))


def _tail(pool, keep):
    return np.array(sorted(set(range(pool.size))-set(keep)), dtype=int)


def truncation_scales(pool, keep):
    idx = _tail(pool, keep)
    return np.sqrt(np.maximum(np.r_[pool.grams[:, idx[:, None], idx].sum(axis=(1, 2)),
                                     pool.energy[idx].sum()], 0.))


def _objective(pool, keep, scales, weights):
    return float(np.dot(weights, truncation_scales(pool, keep)/scales))


def select(pool, budget, core=(1, 1), weights=DEFAULT_WEIGHTS, strategy="greedy"):
    """Return sorted combined candidate indices and the two quotas."""
    keep = list(_core(pool, core))
    if not len(keep) <= budget <= pool.size:
        raise ValueError("Budget must contain the core and fit the pool.")
    weights = np.asarray(weights, float)
    if weights.shape != (4,) or np.any(weights < 0):
        raise ValueError("Provide four nonnegative objective weights.")
    if strategy == "energy":
        keep += sorted(_tail(pool, keep), key=lambda a: (-pool.energy[a], a))[:budget-len(keep)]
    else:
        if len(keep) == budget:
            return tuple(keep), (core[0], core[1])
        scales = truncation_scales(pool, keep)
        if np.any(scales <= 0):
            raise ValueError("All four initial truncation scales must be positive.")
        if strategy == "contiguous":
            candidates = [list(range(r))+list(range(pool.rm, pool.rm+budget-r))
                          for r in range(core[0], pool.rm+1)
                          if core[1] <= budget-r <= pool.size-pool.rm]
            keep = min(candidates, key=lambda s: _objective(pool,s,scales,weights))
        elif strategy == "greedy":
            while len(keep) < budget:
                a = min(_tail(pool, keep),
                        key=lambda i: (_objective(pool, keep+[int(i)], scales, weights), int(i)))
                keep.append(int(a))
        else:
            raise ValueError("strategy must be energy, contiguous or greedy")
    keep = tuple(sorted(keep))
    rm = sum(i < pool.rm for i in keep)
    return keep, (rm, budget-rm)


def selected_bases(pool, indices):
    """Return mechanical and thermal reconstruction rows (dual equals primal)."""
    return (pool.basis_m[[i for i in indices if i < pool.rm]],
            pool.basis_t[[i-pool.rm for i in indices if i >= pool.rm]])


def balanced_bases(pool, budget, core=(1, 1), weights=DEFAULT_WEIGHTS, quotas=None):
    """Static balanced reconstruction and dual rows; optionally hold quotas fixed."""
    k0 = _core(pool, core)
    if not len(k0) <= budget <= pool.size:
        raise ValueError("Invalid budget")
    scales2 = np.maximum(truncation_scales(pool, k0)**2, 1e-30)
    w = np.asarray(weights, float) / scales2
    if w.shape != (4,) or np.any(w < 0):
        raise ValueError("Provide four nonnegative weights.")
    factors = []
    for sl, phi in ((slice(0, pool.rm), pool.basis_m),
                    (slice(pool.rm, pool.size), pool.basis_t)):
        c = pool.coeff[:, sl]
        bx, by = pool.slope_x[:, sl], pool.slope_y[:, sl]
        X = c.T / np.sqrt(len(c))
        W = (w[0]*(by.T @ by)/len(c) + w[1]*(bx.T @ bx)/len(c)
             + w[2]*pool.phase_gram[:, sl, sl].mean(axis=0) + w[3]*np.eye(len(phi)))
        ev, evec = np.linalg.eigh((W+W.T)/2)
        Y = evec*np.sqrt(np.maximum(ev, 1e-18))
        U, sv, VT = np.linalg.svd(Y.T @ X, full_matrices=False)
        safe = np.sqrt(np.maximum(sv, 1e-15))
        R, L = (X @ VT.T)/safe, (Y @ U)/safe
        factors.append((sv, R, L, phi))
    if quotas is None:
        quotas = list(core)
        tail = sorted(((float(s), j, i)
                       for j, (sv, _, _, _) in enumerate(factors)
                       for i, s in enumerate(sv) if i >= core[j]),
                      key=lambda q: (-q[0],q[1],q[2]))
        for _, j, _ in tail[:budget-sum(core)]:
            quotas[j] += 1
    if sum(quotas) != budget or any(not 1 <= r <= len(factors[j][0])
                                    for j, r in enumerate(quotas)):
        raise ValueError("Invalid balanced quotas")
    pairs = []
    for (sv, R, L, phi), rank in zip(factors, quotas):
        rows, dual = R[:, :rank].T @ phi, L[:, :rank].T @ phi
        if not np.allclose(dual @ rows.T, np.eye(rank), atol=1e-8, rtol=1e-8):
            raise ValueError("Selected singular directions are numerically degenerate.")
        pairs.append((rows, dual))
    return pairs[0], pairs[1], tuple(quotas)
