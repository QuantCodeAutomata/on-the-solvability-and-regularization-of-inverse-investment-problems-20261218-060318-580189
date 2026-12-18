"""Tilted Fourier transform F_theta and L_theta norms on a uniform grid in t = log y.

Paper Sect. 2 (Definition 2.2, eq. (2.4)) and Sect. 4 (eq. (4.1)):
    F_theta g(xi) = int_0^inf y^(theta-1-i xi) g(y) dy = int e^(theta t - i xi t) g(e^t) dt,
    ||g||_{L_theta}^2 = int_0^inf y^(2 theta-1) g(y)^2 dy = int (e^(theta t) g(e^t))^2 dt.
All functions are therefore handled through the tilted representation
g~(t) = e^(theta t) g(e^t), for which F_theta g is the ordinary Fourier transform and
||g||_{L_theta} the plain L2(dt) norm (Plancherel, identity (C.1)).
"""
import numpy as np
from scipy import fft as sfft


def make_grid(half_width: float, n: int) -> tuple[np.ndarray, float]:
    """Uniform grid t_j = -half_width + j dt, j = 0..n-1, and its spacing dt."""
    if half_width <= 0 or n < 4:
        raise ValueError("half_width must be positive and n >= 4")
    dt = 2.0 * half_width / n
    return -half_width + dt * np.arange(n), dt


def freq_grid(n: int, dt: float) -> np.ndarray:
    """Angular frequencies xi_k = 2 pi k / (n dt) in FFT order (zero first)."""
    return 2.0 * np.pi * sfft.fftfreq(n, d=dt)


def tilt(g, t: np.ndarray, theta: float) -> np.ndarray:
    """Tilted representation e^(theta t) g(e^t) of a function g of y on the grid t."""
    return np.exp(theta * t) * g(np.exp(t))


def untilt(g_tilde: np.ndarray, t: np.ndarray, theta: float) -> np.ndarray:
    """Values g(e^t) = e^(-theta t) g~(t) of the original function."""
    return np.exp(-theta * t) * g_tilde


def tilted_ft(g_tilde: np.ndarray, t: np.ndarray) -> np.ndarray:
    """F_theta g(xi_k) on the FFT frequency grid, from the tilted samples g~(t_j)."""
    n, dt = len(t), t[1] - t[0]
    xi = freq_grid(n, dt)
    return dt * np.exp(-1j * xi * t[0]) * sfft.fft(g_tilde)


def inverse_tilted_ft(G: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Tilted samples g~(t_j) = (1/2pi) int e^(i xi t) G(xi) dxi (eq. (4.1)), complex."""
    n, dt = len(t), t[1] - t[0]
    xi = freq_grid(n, dt)
    return sfft.ifft(G * np.exp(1j * xi * t[0])) / dt


def l_theta_norm(g_tilde: np.ndarray, dt: float) -> float:
    """||g||_{L_theta} from tilted samples (rectangle rule, exact for decaying data)."""
    return float(np.sqrt(dt * np.sum(np.abs(g_tilde) ** 2)))


def l_theta_norm_spectral(G: np.ndarray, dxi: float) -> float:
    """||g||_{L_theta} = ((1/2pi) int |F_theta g|^2 dxi)^(1/2) (Plancherel)."""
    return float(np.sqrt(np.sum(np.abs(G) ** 2) * dxi / (2.0 * np.pi)))


def freq_spacing(t: np.ndarray) -> float:
    """Spacing d(xi) = 2 pi / (n dt) of the FFT frequency grid."""
    return 2.0 * np.pi / (len(t) * (t[1] - t[0]))


def apply_T_tilted(g_tilde: np.ndarray, t: np.ndarray, theta: float) -> np.ndarray:
    """Tilted representation of T g(y) = -y g'(y): (T g)~ = theta g~ - g~' (spectral derivative)."""
    n, dt = len(t), t[1] - t[0]
    xi = freq_grid(n, dt)
    d_g = sfft.ifft(1j * xi * sfft.fft(g_tilde))
    return (theta * g_tilde - d_g).real
