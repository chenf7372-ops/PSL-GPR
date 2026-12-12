"""Aperture-plane projection, RF propagation, and quantized phase compensation."""

import numpy as np


C_M_S = 299_792_458.0


def planar_fit(xy_mm, weights, fields):
    """Fit a weighted plane to each column and return residuals and slopes."""
    xy_mm = np.asarray(xy_mm, dtype=float)
    weights = np.asarray(weights, dtype=float)
    plane = np.column_stack((np.ones(len(xy_mm)), xy_mm))
    sqrt_weight = np.sqrt(weights)[:, None]
    coefficients = np.linalg.lstsq(plane * sqrt_weight, fields * sqrt_weight, rcond=None)[0]
    return fields - plane @ coefficients, coefficients[1:]


def preproject(xy_mm, weights, basis):
    """Return Gram tensor and slope maps for basis shaped (mode, node, 3).

    Coordinates and displacement use millimeters. Displacement components
    are expressed along aperture x, aperture y, and the forward normal.
    A supplied deterministic shape can be appended as a mode with coefficient one.
    """
    count = len(basis)
    columns = np.asarray(basis, dtype=float).transpose(1, 0, 2).reshape(len(xy_mm), -1)
    residual, slopes = planar_fit(xy_mm, weights, columns)
    w = np.asarray(weights, dtype=float)
    gram = ((residual * (w / w.sum())[:, None]).T @ residual).reshape(count, 3, count, 3)
    return gram, slopes.reshape(2, count, 3)


def scan_direction(az_deg, el_deg):
    az, el = np.radians([az_deg, el_deg])
    return np.array([np.sin(az) * np.cos(el), np.sin(el), np.cos(az) * np.cos(el)])


def rf_metrics(path_variance, slopes, f_hz, az_deg, el_deg):
    az, el = np.radians([az_deg, el_deg])
    phase = (2 * np.pi * f_hz / C_M_S * 1e-3) * np.sqrt(np.maximum(path_variance, 0))
    u = np.clip(np.sin(az) * np.cos(el) - slopes[0], -0.999999, 0.999999)
    v = np.clip(np.sin(el) - slopes[1], -0.999999, 0.999999)
    daz = np.arctan2(u, np.sqrt(np.maximum(1 - u*u - v*v, 1e-12))) - az
    return {
        "phase_rms_deg": np.degrees(phase),
        "gain_loss_dB": -10 / np.log(10) * phase**2,
        "azimuth_pointing_error_deg": np.degrees(np.arctan2(np.sin(daz), np.cos(daz))),
        "elevation_pointing_error_deg": np.degrees(np.arcsin(v) - el),
    }


def propagate(operators, coefficients, f_hz, az_deg, el_deg):
    """Evaluate the second-order RF outputs directly on modal draws."""
    gram, slopes = operators
    s = scan_direction(az_deg, el_deg)
    projected = np.einsum("aibj,i,j->ab", gram, s, s)
    variance = np.einsum("...a,ab,...b->...", coefficients, projected, coefficients)
    tilt = np.einsum("...a,kai,i->k...", coefficients, slopes, s)
    return rf_metrics(variance, tilt, f_hz, az_deg, el_deg)


def direct(xy_mm, weights, fields, f_hz, az_deg, el_deg):
    """Use reconstructed fields shaped (draw, node, 3) as the RF reference path."""
    path = (fields @ scan_direction(az_deg, el_deg)).T
    residual, slopes = planar_fit(xy_mm, weights, path)
    variance = np.average(residual**2, axis=0, weights=weights)
    return rf_metrics(variance, slopes, f_hz, az_deg, el_deg)


def spatial_moments(xy_mm, weights, fields):
    """Compute the per-draw 3×3 residual moments and slopes from full fields."""
    count, nodes, _ = fields.shape
    columns = fields.transpose(1, 0, 2).reshape(nodes, -1)
    residual, slopes = planar_fit(xy_mm, weights, columns)
    residual = residual.reshape(nodes, count, 3)
    w = np.asarray(weights, dtype=float)
    moment = np.einsum("ndi,n,ndj->dij", residual, w / w.sum(), residual)
    return moment, slopes.reshape(2, count, 3)


def propagate_moments(moments, f_hz, az_deg, el_deg):
    """Query a scan direction using cached full-field moments."""
    moment, slopes = moments
    s = scan_direction(az_deg, el_deg)
    variance = np.einsum("dij,i,j->d", moment, s, s)
    return rf_metrics(variance, slopes @ s, f_hz, az_deg, el_deg)


def phase_commands(phase_rad, weights, partitions, bits):
    """Return quantized per-node corrections and the partition code values in radians."""
    _, inverse = np.unique(partitions, return_inverse=True)
    node_phasors = np.asarray(weights) * np.exp(1j * phase_rad)
    phasors = np.zeros(inverse.max() + 1, dtype=complex)
    np.add.at(phasors, inverse, node_phasors)
    if bits < 1:
        raise ValueError("bits must be positive.")
    step = 2 * np.pi / (1 << bits)
    commands = step * np.round(np.angle(phasors[0] * phasors.conj()) / step)
    return commands[inverse], commands


def coherent_gain_db(phase_rad, weights):
    """Coherent aperture gain in the commanded direction, relative to the ideal aperture."""
    gain = np.abs(np.average(np.exp(1j * phase_rad), weights=weights))
    return 20 * np.log10(np.clip(gain, np.finfo(float).tiny, 1.0))
