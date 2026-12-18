"""Pricing kernels Z > 0 with E[Z] = 1: binomial, Black-Scholes and a gamma-exponential kernel.

Each kernel provides
  * moment(w)        : E[Z^w] for complex w (paper Sect. 6.1, eq. (6.9) and Sect. 6.2),
  * z_weights(n)     : nodes z_i and Z-weighted weights w_i with E[Z f(Z)] = sum_i w_i f(z_i),
  * prob_weights(n)  : nodes and ordinary weights pi_i with E[f(Z)] = sum_i pi_i f(z_i).
phi_theta(xi) = E[Z^(1-theta+i xi)] is eq. (4.3).
"""
from dataclasses import dataclass

import numpy as np
from scipy import special


@dataclass(frozen=True)
class BinomialKernel:
    """Single-period binomial kernel (6.1): Z = q/p w.p. p, (1-q)/(1-p) w.p. 1-p."""
    p: float
    q: float

    def __post_init__(self) -> None:
        if not (0 < self.p < 1 and 0 < self.q < 1 and self.p != self.q):
            raise ValueError("need p, q in (0,1) with p != q")

    @property
    def z_u(self) -> float:
        return self.q / self.p

    @property
    def z_d(self) -> float:
        return (1.0 - self.q) / (1.0 - self.p)

    @property
    def theta_0(self) -> float:
        """Critical tilting parameter theta_0 of Sect. 6.1."""
        lq = np.log(self.q / (1.0 - self.q))
        lp = np.log(self.p / (1.0 - self.p))
        return float(lq / (lq - lp))

    def a(self, theta: float) -> float:
        """a_theta = p z_u^(1-theta)."""
        return self.p * self.z_u ** (1.0 - theta)

    def b(self, theta: float) -> float:
        """b_theta = (1-p) z_d^(1-theta)."""
        return (1.0 - self.p) * self.z_d ** (1.0 - theta)

    def moment(self, w):
        w = np.asarray(w)
        return self.p * self.z_u ** w + (1.0 - self.p) * self.z_d ** w

    def z_weights(self, n: int = 2) -> tuple[np.ndarray, np.ndarray]:
        return np.array([self.z_u, self.z_d]), np.array([self.q, 1.0 - self.q])

    def prob_weights(self, n: int = 2) -> tuple[np.ndarray, np.ndarray]:
        return np.array([self.z_u, self.z_d]), np.array([self.p, 1.0 - self.p])


@dataclass(frozen=True)
class BlackScholesKernel:
    """Z = exp(-lam B_1 - lam^2/2), market price of risk lam != 0 (Sect. 6.2)."""
    lam: float

    def __post_init__(self) -> None:
        if self.lam == 0:
            raise ValueError("lambda must be nonzero")

    def moment(self, w):
        w = np.asarray(w)
        return np.exp(self.lam ** 2 * w * (w - 1.0) / 2.0)

    def phi(self, theta: float, xi):
        """Closed form (6.9) of phi_theta."""
        xi = np.asarray(xi)
        m = np.exp(self.lam ** 2 * (1.0 - theta) * (-theta) / 2.0)
        return m * np.exp(-self.lam ** 2 * xi ** 2 / 2.0 + 1j * self.lam ** 2 * (0.5 - theta) * xi)

    def z_weights(self, n: int = 200) -> tuple[np.ndarray, np.ndarray]:
        # Gauss-Hermite for (6.6): E[Z f(Z)] = (2 pi)^(-1/2) int f(e^(lam eta + lam^2/2)) e^(-eta^2/2) d eta
        eta, w = special.roots_hermitenorm(n)
        return np.exp(self.lam * eta + self.lam ** 2 / 2.0), w / np.sqrt(2.0 * np.pi)

    def prob_weights(self, n: int = 200) -> tuple[np.ndarray, np.ndarray]:
        z, w = self.z_weights(n)
        return z, w / z


@dataclass(frozen=True)
class GammaExpKernel:
    """Z = exp(Y)/E[exp(Y)] with Y ~ Gamma(shape, scale); needs scale < 1.

    E[Z^w] = (1 - w s)^(-k) (1 - s)^(k w) for Re(w) < 1/s (moment generating function of Y).
    log Z has a smooth density on (log(1-s)^k, inf) that is not Gaussian.
    """
    shape: float
    scale: float

    def __post_init__(self) -> None:
        if not (self.shape > 1 and 0 < self.scale < 1):
            raise ValueError("need shape > 1 and 0 < scale < 1")

    def moment(self, w):
        w = np.asarray(w)
        if np.any(np.real(w) >= 1.0 / self.scale):
            raise ValueError("moment is infinite for Re(w) >= 1/scale")
        return (1.0 - w * self.scale) ** (-self.shape) * np.exp(self.shape * w * np.log1p(-self.scale))

    def log_mgf_shift(self) -> float:
        """log E[exp(Y)]."""
        return -self.shape * np.log1p(-self.scale)

    def _nodes(self, n: int) -> tuple[np.ndarray, np.ndarray]:
        """Composite Gauss-Legendre rule (n nodes in total) for the Gamma(shape, scale) density of Y."""
        panels = max(n // 16, 1)
        y_max = self.scale * (self.shape + 60.0 + 10.0 * np.sqrt(self.shape))
        edges = np.linspace(0.0, y_max, panels + 1)
        x, w = np.polynomial.legendre.leggauss(16)
        y = (0.5 * (edges[1:] - edges[:-1])[:, None] * x[None, :] + 0.5 * (edges[1:] + edges[:-1])[:, None]).ravel()
        wy = (0.5 * (edges[1:] - edges[:-1])[:, None] * w[None, :]).ravel()
        pdf = np.exp(-y / self.scale) * y ** (self.shape - 1.0) / (special.gamma(self.shape) * self.scale ** self.shape)
        return np.exp(y - self.log_mgf_shift()), wy * pdf

    def prob_weights(self, n: int = 200) -> tuple[np.ndarray, np.ndarray]:
        return self._nodes(n)

    def z_weights(self, n: int = 200) -> tuple[np.ndarray, np.ndarray]:
        z, pi = self._nodes(n)
        return z, pi * z

    def pdf_log_z(self, s: np.ndarray) -> np.ndarray:
        """Density of log Z at s (zero below the support boundary)."""
        y = s + self.log_mgf_shift()
        out = np.zeros_like(y, dtype=float)
        pos = y > 0
        out[pos] = np.exp(-y[pos] / self.scale) * y[pos] ** (self.shape - 1.0) / (
            special.gamma(self.shape) * self.scale ** self.shape)
        return out


def phi_theta(kernel, theta: float, xi):
    """phi_theta(xi) = E[Z^(1-theta+i xi)], eq. (4.3)."""
    return kernel.moment(1.0 - theta + 1j * np.asarray(xi))


def apply_K(kernel, g, y: np.ndarray, n: int = 200) -> np.ndarray:
    """(K g)(y) = E[Z g(yZ)] for a vectorised function g of y > 0 (left side of (IE'))."""
    z, w = kernel.z_weights(n)
    y = np.asarray(y, dtype=float)
    return (g(y[..., None] * z) * w).sum(axis=-1)


def apply_K_tilted(kernel, g_tilde, t: np.ndarray, theta: float, n: int = 200) -> np.ndarray:
    """Tilted representation of K g from the tilted g~: sum_i w_i z_i^(-theta) g~(t + log z_i)."""
    z, w = kernel.z_weights(n)
    return sum(wi * zi ** (-theta) * g_tilde(t + np.log(zi)) for zi, wi in zip(z, w))
