"""Slice-aware Gaussian process kernels for PSL-GPR."""
import numpy as np
from scipy.spatial.distance import cdist, pdist, squareform
from sklearn.gaussian_process.kernels import (
    Hyperparameter,
    Kernel,
    NormalizedKernelMixin,
    StationaryKernelMixin,
)


class SliceRBF(StationaryKernelMixin, NormalizedKernelMixin, Kernel):
    """Unit-amplitude ARD-RBF kernel operating on columns [start:end]."""

    def __init__(self, start, end, length_scale=1.0, length_scale_bounds=(1e-1, 1e4)):
        self.start = int(start)
        self.end = int(end)
        self.length_scale = length_scale
        self.length_scale_bounds = length_scale_bounds

    @property
    def anisotropic(self):
        return np.iterable(self.length_scale) and len(self.length_scale) > 1

    @property
    def hyperparameter_length_scale(self):
        if self.anisotropic:
            return Hyperparameter(
                "length_scale", "numeric", self.length_scale_bounds, len(self.length_scale)
            )
        return Hyperparameter("length_scale", "numeric", self.length_scale_bounds)

    def __call__(self, X, Y=None, eval_gradient=False):
        X = np.atleast_2d(X)[:, self.start : self.end]
        ls = np.asarray(self.length_scale, dtype=float)
        if Y is None:
            dists = pdist(X / ls, metric="sqeuclidean")
            K = np.exp(-0.5 * dists)
            K = squareform(K)
            np.fill_diagonal(K, 1.0)
        else:
            if eval_gradient:
                raise ValueError("Gradient can only be evaluated when Y is None.")
            Y = np.atleast_2d(Y)[:, self.start : self.end]
            dists = cdist(X / ls, Y / ls, metric="sqeuclidean")
            K = np.exp(-0.5 * dists)

        if eval_gradient:
            if self.hyperparameter_length_scale.fixed:
                return K, np.empty((X.shape[0], X.shape[0], 0))
            if not self.anisotropic or ls.shape[0] == 1:
                K_grad = (K * squareform(dists))[:, :, np.newaxis]
                return K, K_grad
            else:
                # dK / d(log ls_r) = K * ((X_ir - X_jr) / ls_r)^2
                Xs = X / ls
                diff_sq = (Xs[:, np.newaxis, :] - Xs[np.newaxis, :, :]) ** 2
                K_grad = diff_sq * K[:, :, np.newaxis]
                return K, K_grad
        return K

    def __repr__(self):
        return f"SliceRBF(start={self.start}, end={self.end}, length_scale={self.length_scale})"


class SliceWeightedLinear(Kernel):
    """Diagonal weighted linear kernel K(X, Y) = (X_s * w) @ Y_s.T on columns [start:end]."""

    def __init__(self, start, end, weights=1.0, weights_bounds=(1e-6, 1e4)):
        self.start = int(start)
        self.end = int(end)
        self.weights = weights
        self.weights_bounds = weights_bounds

    @property
    def hyperparameter_weights(self):
        if np.iterable(self.weights) and len(self.weights) > 1:
            return Hyperparameter("weights", "numeric", self.weights_bounds, len(self.weights))
        return Hyperparameter("weights", "numeric", self.weights_bounds)

    def is_stationary(self):
        return False

    def diag(self, X):
        Xs = np.atleast_2d(X)[:, self.start : self.end]
        w = np.asarray(self.weights, dtype=float)
        return np.sum((Xs * Xs) * w, axis=1)

    def __call__(self, X, Y=None, eval_gradient=False):
        Xs = np.atleast_2d(X)[:, self.start : self.end]
        w = np.asarray(self.weights, dtype=float)
        if Y is None:
            Ys = Xs
        else:
            if eval_gradient:
                raise ValueError("Gradient can only be evaluated when Y is None.")
            Ys = np.atleast_2d(Y)[:, self.start : self.end]

        K = (Xs * w) @ Ys.T
        if eval_gradient:
            if self.hyperparameter_weights.fixed:
                return K, np.empty((Xs.shape[0], Xs.shape[0], 0))
            if not (np.iterable(self.weights) and len(self.weights) > 1):
                # scalar weight w: dK / d(log w) = K
                return K, K[:, :, np.newaxis]
            # Vector weights w_r: dK / d(log w_r) = w_r * outer(Xs[:, r], Xs[:, r])
            K_grad = (Xs[:, np.newaxis, :] * Xs[np.newaxis, :, :]) * w[np.newaxis, np.newaxis, :]
            return K, K_grad
        return K

    def __repr__(self):
        return f"SliceWeightedLinear(start={self.start}, end={self.end}, weights={self.weights})"


class SliceZeroGate(Kernel):
    """Fixed outer-product gate that vanishes at zero gradient excitation."""

    def __init__(self, start, end, tau):
        self.start = start
        self.end = end
        self.tau = tau

    def _values(self, X):
        forcing = np.atleast_2d(X)[:, self.start:self.end]
        return -np.expm1(-np.sum(forcing**2, axis=1) / (2 * self.tau**2))

    def __call__(self, X, Y=None, eval_gradient=False):
        g = self._values(X)
        if eval_gradient and Y is not None:
            raise ValueError("Gradient can only be evaluated when Y is None.")
        matrix = np.outer(g, g if Y is None else self._values(Y))
        if eval_gradient:
            return matrix, np.empty((*matrix.shape, 0))
        return matrix

    def diag(self, X):
        return self._values(X)**2

    def is_stationary(self):
        return False
