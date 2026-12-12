"""Standardized residual calibration used for grouped predictions."""

import math
import numpy as np


def scores(truth, mean, std):
    return np.abs(np.asarray(truth) - mean) / np.maximum(std, 1e-12)


def quantile(residual_scores, level=0.9):
    values = np.asarray(residual_scores, dtype=float)
    if not 0 < level < 1 or values.ndim != 1 or not len(values):
        raise ValueError("Use a nonempty vector of scores and a level between zero and one.")
    k = math.ceil((len(values) + 1) * level) - 1
    return float(np.partition(values, k)[k]) if k < len(values) else np.inf


def joint_quantile(residual_scores, groups, level=0.9):
    """Calibrate one maximum over all conditions and outputs in each design."""
    g = np.asarray(groups)
    r = np.asarray(residual_scores)
    return quantile([np.max(r[g == group]) for group in np.unique(g)], level)


def interval(mean, std, q, *, lower=-np.inf, upper=np.inf, truncation_rms=0):
    half = q * np.maximum(np.hypot(std, truncation_rms), 1e-12)
    return np.clip(mean - half, lower, upper), np.clip(mean + half, lower, upper)


def grouped_oof(groups, evaluate, folds=5):
    """Refit on each training fold. Return truth, mean, SD and projected truth in row order."""
    from sklearn.model_selection import GroupKFold

    groups = np.asarray(groups)
    if groups.ndim != 1 or len(np.unique(groups)) < folds:
        raise ValueError("Supply a vector with at least one distinct design per fold.")
    outputs = None
    for train, held in GroupKFold(folds).split(groups, groups=groups):
        block = np.asarray(evaluate(train, held), dtype=float)
        if block.ndim != 3 or block.shape[:2] != (4, len(held)) or not np.isfinite(block).all():
            raise ValueError("Return four finite matrices (held conditions, outputs).")
        if outputs is None:
            outputs = np.empty((4, len(groups), block.shape[2]))
        if outputs.shape[2] != block.shape[2]:
            raise ValueError("Output dimensions differ between folds.")
        outputs[:, held, :] = block
    return tuple(outputs)


def calibrate(truth, mean, std, projected=None, level=0.9):
    """Estimate one multiplier and one RMS truncation scale per output."""
    truth, mean, std = map(np.asarray, (truth, mean, std))
    if truth.ndim != 2 or mean.shape != truth.shape or std.shape != truth.shape or np.any(std < 0):
        raise ValueError("Expected matching condition-by-output matrices and nonnegative SDs.")
    rms = np.zeros(truth.shape[1])
    if projected is not None:
        if np.shape(projected) != truth.shape:
            raise ValueError("Projected outputs must match the reference shape.")
        rms = np.sqrt(np.mean((truth - projected)**2, axis=0))
    residual = scores(truth, mean, np.hypot(std, rms))
    return np.array([quantile(column, level) for column in residual.T]), rms


def winkler(truth, low, high, level=0.9):
    """Interval score per observation. Lower values indicate better performance."""
    if not 0 < level < 1 or np.any(np.asarray(low) > high):
        raise ValueError("Check interval bounds and nominal level.")
    miss = np.maximum(low - truth, 0) + np.maximum(truth - high, 0)
    return high - low + 2 * miss / (1 - level)
