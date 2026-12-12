"""Demonstrate grouped refitting on an artificial aperture generated in memory."""
from warnings import catch_warnings, simplefilter

import numpy as np
from sklearn.exceptions import ConvergenceWarning

from calibration import calibrate, grouped_oof, interval, winkler
from model import fit_mechanical, fit_thermal
from rf import (C_M_S, coherent_gain_db, direct, planar_fit, preproject,
                propagate, scan_direction)

METRICS = ("phase_rms_deg", "gain_loss_dB",
           "azimuth_pointing_error_deg", "elevation_pointing_error_deg")


def synthetic(seed=42):
    rng = np.random.default_rng(seed)
    group = np.repeat(np.arange(15), 2)
    n = len(group)
    xy = np.array([(x, y) for x in range(5) for y in range(4)], float) * 12
    geometry = rng.uniform(0.5, 1.5, (15, 2))[group]
    transport = rng.uniform(0.5, 1.5, (n, 2))
    load = rng.normal(size=(n, 3))
    gradient = rng.normal(size=(n, 2))
    uniform = rng.normal(size=n)
    alpha = rng.uniform(1, 2, 15)[group]
    # Arbitrary low-rank fields with exact load linearity and expansion scaling.
    m = load / geometry[:, :1]
    t = alpha[:, None] * np.column_stack((uniform, gradient / transport))
    patterns = rng.normal(scale=0.02, size=(6, len(xy), 3))
    mech = np.einsum("ij,jkl->ikl", m, patterns[:3])
    therm = np.einsum("ij,jkl->ikl", t, patterns[3:])
    return group, xy, np.ones(len(xy)), (geometry, load), (
        geometry, transport, gradient, uniform, alpha), mech, therm


def reference_metrics(xy, w, fields, f_hz, az_deg, el_deg):
    """Use coherent summation of detrended phases for the reference gain."""
    result = direct(xy, w, fields, f_hz, az_deg, el_deg)
    path_mm = (fields @ scan_direction(az_deg, el_deg)).T
    residual_mm, _ = planar_fit(xy, w, path_mm)
    phase_rad = (2 * np.pi * f_hz / C_M_S * 1e-3) * residual_mm
    result["gain_loss_dB"] = np.array([
        coherent_gain_db(phase, w) for phase in phase_rad.T
    ])
    return result


def run():
    groups, xy, w, mechanical, thermal, m, t = synthetic()
    query = (4e9, 12., -7.)
    rng = np.random.default_rng(41)

    def evaluate(train, held):
        # Refit preprocessing, POD, gate and GP parameters inside each fold.
        with catch_warnings():
            simplefilter("ignore", ConvergenceWarning)  # Deliberately short toy fits.
            fm = fit_mechanical(*(x[train] for x in mechanical), m[train], rank=2, maxiter=8)
            ft = fit_thermal(*(x[train] for x in thermal), t[train], rank=2, maxiter=8)
        mu_m, sd_m = fm.posterior(*(x[held] for x in mechanical), include_noise=True)
        mu_t, sd_t = ft.posterior(*(x[held] for x in thermal), include_noise=True)
        mu, sd = np.hstack((mu_m, mu_t)), np.hstack((sd_m, sd_t))
        draws = rng.normal(mu[:, None], sd[:, None], (len(held), 128, mu.shape[1]))
        modes = np.vstack((fm.modal.modes, ft.modal.modes)).reshape(-1, len(xy), 3)
        ops = preproject(xy, w, modes)
        pred = propagate(ops, draws, *query)
        # Project each branch separately. Held-out fields enter only for scoring.
        coeff = np.hstack((m[held].reshape(len(held), -1) @ fm.modal.modes.T,
                           t[held].reshape(len(held), -1) @ ft.modal.modes.T))
        proj = propagate(ops, coeff, *query)
        truth = reference_metrics(xy, w, m[held] + t[held], *query)
        samples = np.stack([pred[k] for k in METRICS], axis=-1)
        std = np.maximum(samples.std(axis=1, ddof=0), 1e-12)
        return (np.column_stack([truth[k] for k in METRICS]),
                samples.mean(axis=1), std,
                np.column_stack([proj[k] for k in METRICS]))

    train = np.flatnonzero(groups < 10)
    test = np.flatnonzero(groups >= 10)
    oof = grouped_oof(groups[train], lambda a, b: evaluate(train[a], train[b]))
    truth, mean, std, _ = evaluate(train, test)
    print("Synthetic example only | metric, coverage, mean width, mean Winkler score")
    for adjusted in (False, True):
        q, rms = calibrate(*oof[:3], projected=oof[3] if adjusted else None)
        low, high = interval(mean, std, q, truncation_rms=rms,
                             lower=[0, -np.inf, -np.inf, -np.inf],
                             upper=[np.inf, 0, np.inf, np.inf])
        coverage = ((low <= truth) & (truth <= high)).mean(axis=0)
        width = (high - low).mean(axis=0)
        score = winkler(truth, low, high).mean(axis=0)
        print("Grouped OOF + truncation" if adjusted else "Grouped OOF")
        for name, c, d, s in zip(METRICS, coverage, width, score):
            print(f"{name:32s} {c:.2f} {d:.4g} {s:.4g}")


if __name__ == "__main__":
    run()
