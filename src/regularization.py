"""Inversion formula (4.2), Tikhonov-regularised solution (4.5)/(6.10) and the quantities of Sect. 4.

Everything is spectral: for data with tilted Fourier transform F = F_theta(I2 + h) and
phi = phi_theta, the regularised solution has transform
    F_theta J2^(alpha,h) = conj(phi) F / (|phi|^2 + alpha (1 + theta^2 + xi^2)),
and ||g||^2 + ||T g||^2 = (1/2pi) int (1 + theta^2 + xi^2) |F_theta g|^2 dxi, because
F_theta(Tg)(xi) = (theta - i xi) F_theta g(xi) (T g(y) = -y g'(y)).
"""
import numpy as np

from src.tilted_fourier import inverse_tilted_ft


def tikhonov_weight(xi: np.ndarray, theta: float) -> np.ndarray:
    """Penalty weight 1 + theta^2 + xi^2 of (4.5)."""
    return 1.0 + theta ** 2 + xi ** 2


def tikhonov_spectrum(F_data: np.ndarray, phi: np.ndarray, xi: np.ndarray, theta: float, alpha: float) -> np.ndarray:
    """F_theta J2^(alpha,h) of (4.5) for data transform F_data = F_theta(I2 + h)."""
    if alpha <= 0:
        raise ValueError("alpha must be positive")
    return np.conj(phi) * F_data / (np.abs(phi) ** 2 + alpha * tikhonov_weight(xi, theta))


def inversion_spectrum(F_data: np.ndarray, phi: np.ndarray, xi: np.ndarray, cutoff: float) -> np.ndarray:
    """Unregularised F_theta J2 = F_theta I2 / phi_theta of (2.7), restricted to |xi| <= cutoff."""
    out = np.zeros_like(F_data)
    keep = np.abs(xi) <= cutoff
    out[keep] = F_data[keep] / phi[keep]
    return out


def to_tilted_samples(G: np.ndarray, t: np.ndarray, imag_tol: float = 1e-8) -> np.ndarray:
    """Real tilted samples of the function whose tilted transform is G; the imaginary part must vanish."""
    g = inverse_tilted_ft(G, t)
    scale = max(float(np.max(np.abs(g.real))), 1e-300)
    if float(np.max(np.abs(g.imag))) > imag_tol * scale:
        raise ValueError("inverse tilted transform is not real: spectrum lacks conjugate symmetry")
    return g.real


def norm_sq(G: np.ndarray, dxi: float) -> float:
    """||g||_{L_theta}^2 = (1/2pi) int |F_theta g|^2 dxi."""
    return float(np.sum(np.abs(G) ** 2) * dxi / (2.0 * np.pi))


def norm_sq_with_T(G: np.ndarray, xi: np.ndarray, theta: float, dxi: float) -> float:
    """||g||^2 + ||T g||^2 = (1/2pi) int (1 + theta^2 + xi^2) |F_theta g|^2 dxi."""
    return float(np.sum(tikhonov_weight(xi, theta) * np.abs(G) ** 2) * dxi / (2.0 * np.pi))


def tikhonov_objective(G: np.ndarray, F_data: np.ndarray, phi: np.ndarray, xi: np.ndarray,
                       theta: float, alpha: float, dxi: float) -> float:
    """Tikhonov functional (4.6) of a candidate g with transform G, evaluated spectrally."""
    misfit = float(np.sum(np.abs(phi * G - F_data) ** 2) * dxi / (2.0 * np.pi))
    return misfit + alpha * norm_sq_with_T(G, xi, theta, dxi)


def regularisation_error_spectrum(F_J2: np.ndarray, phi: np.ndarray, xi: np.ndarray, theta: float, alpha: float) -> np.ndarray:
    """F_theta(J2^(alpha,0) - J2) = -alpha w F_theta J2 / (|phi|^2 + alpha w) for exact data F_I2 = phi F_J2."""
    w = tikhonov_weight(xi, theta)
    return -alpha * w * F_J2 / (np.abs(phi) ** 2 + alpha * w)


def worst_case_frequency(phi_abs, theta: float, alpha: float, xi_hi: float = 80.0) -> float:
    """Frequency xi >= 0 maximising |phi| / (|phi|^2 + alpha (1 + theta^2 + xi^2)) (largest amplification)."""
    xi = np.linspace(0.0, xi_hi, 80001)
    amp = phi_abs(xi) / (phi_abs(xi) ** 2 + alpha * tikhonov_weight(xi, theta))
    return float(xi[int(np.argmax(amp))])
