"""Portable mechanical and thermal-increment POD–GP fits on supplied arrays."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, WhiteKernel
from sklearn.preprocessing import StandardScaler

from kernels import SliceRBF, SliceWeightedLinear, SliceZeroGate


@dataclass
class ModalFit:
    modes: np.ndarray
    models: list
    scales: np.ndarray

    def posterior(self, features, *, include_noise=False):
        """Return independent modal means and standard deviations."""
        means, deviations = [], []
        for gp, scale in zip(self.models, self.scales):
            mean, std = gp.predict(features, return_std=True)
            variance = std**2
            if not include_noise:
                # Both fits place WhiteKernel at the outermost sum.
                variance = np.maximum(variance - gp.kernel_.k2.noise_level, 0)
            means.append(mean * scale)
            deviations.append(np.sqrt(variance) * scale)
        return np.column_stack(means), np.column_stack(deviations)


@dataclass
class MechanicalFit:
    modal: ModalFit
    structure_scaler: StandardScaler
    load_rms: np.ndarray

    def posterior(self, structure, loads, *, include_noise=False):
        features = np.column_stack((self.structure_scaler.transform(structure), loads / self.load_rms))
        return self.modal.posterior(features, include_noise=include_noise)


@dataclass
class ThermalFit:
    modal: ModalFit
    structure_scaler: StandardScaler
    transport_scaler: StandardScaler
    gradient_rms: np.ndarray
    uniform_rms: np.ndarray
    expansion_ref: float
    tau: float

    def posterior(self, structure, transport, gradient, uniform, expansion, *, include_noise=False):
        features = np.column_stack((
            self.structure_scaler.transform(structure), self.transport_scaler.transform(transport),
            gradient / self.gradient_rms, np.asarray(uniform).reshape(-1, 1) / self.uniform_rms,
        ))
        mean, std = self.modal.posterior(features, include_noise=include_noise)
        scale = np.asarray(expansion).reshape(-1, 1) / self.expansion_ref
        return mean * scale, std * np.abs(scale)


def rms_scale(values):
    rms = np.sqrt(np.mean(np.asarray(values, dtype=float)**2, axis=0))
    return np.where(rms < 1e-12, 1.0, rms)


def zero_reference_pod(fields, rank):
    """Return the uncentered POD rows and projected coefficients."""
    snapshots = np.asarray(fields, dtype=float)
    if snapshots.ndim < 2:
        raise ValueError("Supply a snapshot matrix.")
    snapshots = snapshots.reshape(len(snapshots), -1)
    if rank < 1 or rank > min(snapshots.shape):
        raise ValueError("The POD rank must fit the snapshot matrix.")
    eigvals, vectors = np.linalg.eigh(snapshots @ snapshots.T)
    order = np.argsort(eigvals)[-rank:][::-1]
    if eigvals[order[-1]] <= np.finfo(float).eps * len(snapshots) * eigvals[-1]:
        raise ValueError("Requested rank exceeds the numerical snapshot rank.")
    sv = np.sqrt(eigvals[order])
    return (vectors[:, order].T @ snapshots) / sv[:, None], vectors[:, order] * sv


def fit_modes(features, fields, rank, kernel, maxiter, seed, basis=None, dual=None):
    snapshots = np.asarray(fields, dtype=float)
    if snapshots.ndim < 2 or len(snapshots) != len(features):
        raise ValueError("Supply one displacement snapshot per input row.")
    snapshots = snapshots.reshape(len(features), -1)
    if basis is None:
        modes, coefficients = zero_reference_pod(snapshots, rank)
    else:
        modes = np.asarray(basis, dtype=float)
        dual = modes if dual is None else np.asarray(dual, dtype=float)
        if modes.shape != (rank, snapshots.shape[1]) or dual.shape != modes.shape:
            raise ValueError("Reconstruction and dual rows must match the selected rank.")
        if not np.allclose(dual @ modes.T, np.eye(rank), atol=1e-8, rtol=1e-8):
            raise ValueError("The supplied bases must be biorthogonal.")
        coefficients = snapshots @ dual.T
    scales = rms_scale(coefficients)

    def optimizer(objective, start, bounds):
        result = minimize(objective, start, jac=True, bounds=bounds, method="L-BFGS-B",
                          options={"maxiter": maxiter})
        return result.x, result.fun

    models = [GaussianProcessRegressor(kernel=kernel, optimizer=optimizer, normalize_y=False,
                                      random_state=seed + j).fit(features, coefficients[:, j] / scale)
              for j, scale in enumerate(scales)]
    return ModalFit(modes, models, scales)


def fit_mechanical(structure, loads, fields, *, rank=12, weighted=True, maxiter=85, seed=101, basis=None, dual=None):
    """Fit the mechanical covariance with diagonal weights or one fitted equal weight."""
    scaler = StandardScaler().fit(structure)
    load_rms = rms_scale(loads)
    features = np.column_stack((scaler.transform(structure), loads / load_rms))
    ns, nl = structure.shape[1], loads.shape[1]
    weights = np.full(nl, 0.2) if weighted else 0.2
    kernel = (SliceRBF(0, ns, np.full(ns, 5.), (0.2, 1e4))
              * SliceWeightedLinear(ns, ns + nl, weights, (1e-7, 1e4))
              + WhiteKernel(1e-5, (1e-9, 0.2)))
    return MechanicalFit(fit_modes(features, fields, rank, kernel, maxiter, seed, basis, dual), scaler, load_rms)


def fit_thermal(structure, transport, gradient, uniform, expansion, fields, *, rank=18,
                gate_ratio=0.05, maxiter=75, seed=101, basis=None, dual=None):
    """Fit the gated thermal covariance. Thermal structure columns exclude Young's modulus."""
    uniform = np.asarray(uniform).reshape(-1, 1)
    alpha = np.asarray(expansion, dtype=float).reshape(-1)
    if len(alpha) != len(structure) or len(fields) != len(structure):
        raise ValueError("Each thermal input must have a matching expansion and snapshot.")
    if not np.isfinite(alpha).all() or np.any(alpha <= 0) or gate_ratio <= 0:
        raise ValueError("Training expansion coefficients and gate ratio must be positive.")
    structure_scaler = StandardScaler().fit(structure)
    transport_scaler = StandardScaler().fit(transport)
    gradient_rms, uniform_rms = rms_scale(gradient), rms_scale(uniform)
    g = gradient / gradient_rms
    features = np.column_stack((structure_scaler.transform(structure),
                                transport_scaler.transform(transport), g, uniform / uniform_rms))
    tau = float(gate_ratio * np.median(np.linalg.norm(g, axis=1)))
    if tau <= 0:
        raise ValueError("The median training gradient norm must be positive to define the gate scale.")
    ns, nt = structure.shape[1], structure.shape[1] + transport.shape[1]
    ng = nt + gradient.shape[1]
    linear_u = SliceRBF(0, ns, np.full(ns, 5.), (0.2, 1e4)) * SliceWeightedLinear(ng, ng+1, 0.2, (1e-7, 1e4))
    linear_g = (SliceRBF(0, nt, np.full(nt, 5.), (0.2, 1e4))
                * SliceWeightedLinear(nt, ng, np.full(ng-nt, 0.2), (1e-7, 1e4)))
    residual = (SliceZeroGate(nt, ng, tau) * ConstantKernel(0.05, (1e-6, 10.))
                * SliceRBF(0, ng, np.full(ng, 10.), (0.5, 1e4)))
    kernel = linear_u + linear_g + residual + WhiteKernel(1e-5, (1e-9, 0.2))
    expansion_ref = float(alpha.mean())
    shape = (len(alpha),) + (1,) * (np.ndim(fields) - 1)
    normalized_fields = fields / (alpha / expansion_ref).reshape(shape)
    modal = fit_modes(features, normalized_fields, rank, kernel, maxiter, seed, basis, dual)
    return ThermalFit(modal, structure_scaler, transport_scaler, gradient_rms, uniform_rms, expansion_ref, tau)
