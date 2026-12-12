"""Numerical checks on generated arrays."""
from warnings import catch_warnings, simplefilter

import numpy as np
from sklearn.exceptions import ConvergenceWarning

from calibration import grouped_oof, calibrate, winkler
from model import fit_mechanical, fit_thermal
from rf import (coherent_gain_db, direct, phase_commands, preproject,
                propagate, propagate_moments, spatial_moments)


def check_synthetic_methods():
    rng = np.random.default_rng(7)
    count = 24
    structure = rng.normal(size=(count, 2))
    loads = rng.normal(size=(count, 11))
    transport = rng.normal(size=(count, 2))
    gradient = rng.normal(size=(count, 7))
    uniform = rng.normal(size=count)
    expansion = rng.uniform(1e-5, 2e-5, size=count)
    mechanical_fields = loads[:, :3] @ rng.normal(size=(3, 36))
    thermal_fields = (gradient[:, :2] @ rng.normal(size=(2, 36)) + uniform[:, None]) * (expansion / 1e-5)[:, None]
    with catch_warnings():
        # Short optimization budgets suffice for the constraint smoke test.
        simplefilter("ignore", ConvergenceWarning)
        mechanical = fit_mechanical(structure, loads, mechanical_fields, rank=3, maxiter=10)
        thermal = fit_thermal(structure, transport, gradient, uniform, expansion, thermal_fields,
                              rank=3, maxiter=10)
    s = np.repeat(structure[:1], 3, axis=0)
    a, b = loads[:2]
    mean_m, _ = mechanical.posterior(s, np.array([a, b, a + b]))
    np.testing.assert_allclose(mean_m[0] + mean_m[1], mean_m[2], atol=1e-9)
    mean_t, std_t = thermal.posterior(structure[:1], transport[:1], np.zeros((1, 7)), [0], expansion[:1])
    np.testing.assert_allclose(mean_t, 0, atol=1e-12)
    np.testing.assert_allclose(std_t, 0, atol=1e-7)

    t_args = (structure[:2], transport[:2], gradient[:2], uniform[:2])
    first = thermal.posterior(*t_args, expansion[:2])
    doubled = thermal.posterior(*t_args, 2 * expansion[:2])
    np.testing.assert_allclose(doubled, np.asarray(first) * 2, atol=1e-12)
    np.testing.assert_allclose(mechanical.posterior(s, np.zeros((3, 11)))[0], 0, atol=1e-12)

    xy = rng.uniform(-100, 100, (12, 2))
    w = rng.uniform(1, 2, len(xy))
    basis = np.vstack([mechanical.modal.modes, thermal.modal.modes]).reshape(-1, len(xy), 3)
    coefficients = rng.normal(size=(16, len(basis))) * 0.01
    fields = (coefficients @ basis.reshape(len(basis), -1)).reshape(-1, len(xy), 3)
    operators = preproject(xy, w, basis)
    moments = spatial_moments(xy, w, fields)
    for options in [(9.5e9, 20., -10.), (5.5e9, -30., 30.)]:
        full = direct(xy, w, fields, *options)
        reduced = propagate(operators, coefficients, *options)
        reused = propagate_moments(moments, *options)
        for key in full:
            np.testing.assert_allclose(reduced[key], full[key], atol=1e-12)
            np.testing.assert_allclose(reused[key], full[key], atol=1e-12)
    partitions = np.repeat(np.arange(3), 4)
    phase = np.repeat([0.09, -0.12, 0.55], 4)
    correction, _ = phase_commands(phase, w, partitions, 8)
    assert coherent_gain_db(phase + correction, w) > coherent_gain_db(phase, w)
    print("Synthetic checks passed: load superposition, zero thermal excitation, RF equivalence, compensation")


def check_calibration():
    groups = np.repeat(np.arange(10), 2)
    y = np.arange(len(groups), dtype=float)[:, None]

    def evaluate(train, held):
        np.testing.assert_equal(np.intersect1d(groups[train], groups[held]).size, 0)
        values = y[held]
        return values, values - 5, np.full_like(values, 4), values - 3

    block = grouped_oof(groups, evaluate)
    np.testing.assert_array_equal(block[0], y)
    q, rms = calibrate(*block)
    np.testing.assert_allclose(q, [1])
    np.testing.assert_allclose(rms, [3])
    np.testing.assert_allclose(calibrate(*block[:3])[0], [1.25])
    np.testing.assert_allclose(winkler(np.array([-1, 1, 3]), 0, 2), [22, 2, 22])
    print("Grouped folds, calibration scales and interval scores passed.")


if __name__ == "__main__":
    check_synthetic_methods()
    check_calibration()
