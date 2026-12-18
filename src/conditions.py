"""Numerical checks of the paper's conditions on frequency-domain data.

All integrals over xi use the FFT frequency grid of src.tilted_fourier (Riemann sums, exact
for the rapidly decaying transforms handled here).
"""
import numpy as np


def picard_integral(F_I2: np.ndarray, phi: np.ndarray, dxi: float, floor: float = 0.0) -> float:
    """Picard integral (2.5): int |F_theta I2|^2 / |phi_theta|^2 dxi.

    Frequencies where |phi| <= floor are dropped (their contribution is not resolved
    numerically); floor = 0 keeps every frequency.
    """
    keep = np.abs(phi) > floor
    return float(np.sum(np.abs(F_I2[keep]) ** 2 / np.abs(phi[keep]) ** 2) * dxi)


def tau_2(F_I2: np.ndarray, phi: np.ndarray, xi: np.ndarray, theta: float, dxi: float) -> float:
    """tau_2 = (1/2pi) int sqrt(theta^2 + xi^2) |F_theta I2 / phi_theta| dxi, left side of (3.2)."""
    return float(np.sum(np.sqrt(theta ** 2 + xi ** 2) * np.abs(F_I2 / phi)) * dxi / (2.0 * np.pi))


def source_constant(F_I2: np.ndarray, phi: np.ndarray, xi: np.ndarray, theta: float, dxi: float) -> float:
    """S of (4.9): ((1/2pi) int (1 + theta^2 + xi^2) |F_theta I2|^2 / |phi_theta|^4 dxi)^(1/2)."""
    integrand = (1.0 + theta ** 2 + xi ** 2) * np.abs(F_I2) ** 2 / np.abs(phi) ** 4
    return float(np.sqrt(np.sum(integrand) * dxi / (2.0 * np.pi)))


def tau_2_binomial_bound(F_I2: np.ndarray, xi: np.ndarray, theta: float, dxi: float) -> float:
    """Left side of (6.3): (1/2pi) int sqrt(theta^2 + xi^2) |F_theta I2| dxi."""
    return float(np.sum(np.sqrt(theta ** 2 + xi ** 2) * np.abs(F_I2)) * dxi / (2.0 * np.pi))
