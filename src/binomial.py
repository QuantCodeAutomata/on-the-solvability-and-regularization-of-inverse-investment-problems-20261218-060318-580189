"""Binomial model: series solution (6.5) of the functional equation (6.2) and its stability.

The functional equation (6.2) is q J(z_u y) + (1-q) J(z_d y) = I(y), y > 0.
"""
import numpy as np

from src.inverse_marginal import J1, power_mixture
from src.kernels import BinomialKernel


def series_branch(kernel: BinomialKernel, theta: float) -> str:
    """Branch of (6.5): 'up' if a_theta > b_theta, 'down' if a_theta < b_theta."""
    a, b = kernel.a(theta), kernel.b(theta)
    if np.isclose(a, b, rtol=1e-12, atol=0.0):
        raise ValueError("theta equals the critical tilting parameter theta_0: no stable solution")
    return "up" if a > b else "down"


def series_J2(kernel: BinomialKernel, I2, y, theta: float, tol: float, max_terms: int, series_pad: float = 40.0) -> tuple[np.ndarray, int]:
    """Series (6.5) for J2(y) with data I2 (callable); returns values and the number of terms used.

    a_theta > b_theta : J2(y) = (1/q) sum_k (-(1-q)/q)^k       I2(z_d^k / z_u^(k+1) y)
    a_theta < b_theta : J2(y) = (1/(1-q)) sum_k (-q/(1-q))^k   I2(z_u^k / z_d^(k+1) y)
    The argument of I2 moves by the factor z_d/z_u (or z_u/z_d) per term, so at least
    ceil((max|log y| + series_pad) / |log factor|) terms are added before the stopping rule
    (largest absolute term below tol times the largest partial sum) is applied.
    """
    y = np.asarray(y, dtype=float)
    q, zu, zd = kernel.q, kernel.z_u, kernel.z_d
    if series_branch(kernel, theta) == "up":
        pref, ratio, scale_k, scale_0 = 1.0 / q, -(1.0 - q) / q, zd / zu, 1.0 / zu
    else:
        pref, ratio, scale_k, scale_0 = 1.0 / (1.0 - q), -q / (1.0 - q), zu / zd, 1.0 / zd
    k_min = int(np.ceil((float(np.max(np.abs(np.log(y)))) + series_pad) / abs(np.log(scale_k))))
    total = np.zeros_like(y)
    ref = 0.0
    for k in range(max_terms):
        term = pref * ratio ** k * I2(y * scale_0 * scale_k ** k)
        total = total + term
        ref = max(ref, float(np.max(np.abs(total))))
        if k >= k_min and float(np.max(np.abs(term))) <= tol * ref:
            return total, k + 1
    raise RuntimeError("series (6.5) did not reach the tolerance within the maximum number of terms")


def solve_binomial(kernel: BinomialKernel, m: dict[float, float], I2, theta: float, tol: float, max_terms: int):
    """Inverse marginal J = J1 + J2 of (2.6) and (6.5); returns the callables I, J, J2."""
    def I(y):
        return power_mixture(y, m) + I2(y)

    def J2(y):
        return series_J2(kernel, I2, y, theta, tol, max_terms)[0]

    def J(y):
        return J1(y, m, kernel) + J2(y)

    return I, J, J2


def functional_residual(kernel: BinomialKernel, J, I, y) -> np.ndarray:
    """R(y) = q J(z_u y) + (1-q) J(z_d y) - I(y)."""
    y = np.asarray(y, dtype=float)
    return kernel.q * J(kernel.z_u * y) + (1.0 - kernel.q) * J(kernel.z_d * y) - I(y)
