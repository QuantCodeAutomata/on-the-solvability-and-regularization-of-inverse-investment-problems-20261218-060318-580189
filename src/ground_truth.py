"""Ground-truth data for the unstable problem: I2 = K J2, so F_theta I2 = phi_theta F_theta J2 (proof of Lemma A.4)."""
import numpy as np

from src import conditions, tilted_fourier as tf
from src.kernels import phi_theta

SPECTRAL_NOISE = 1e-12  # relative level below which the spectrum of J2 is FFT round-off
PHI_FLOOR = 1e-60  # frequencies with |phi_theta| below this are beyond double precision and are dropped


def build(kernel, theta: float, J2, t: np.ndarray) -> dict:
    """Spectral data of a smooth J2 (callable of y) and of I2 = K J2 on the grid t.

    Returns keys: xi, dxi, phi, J2_tilde, F_J2, F_I2, resolved (mask |phi| > PHI_FLOOR).
    """
    xi, dxi = tf.freq_grid(len(t), t[1] - t[0]), tf.freq_spacing(t)
    phi = phi_theta(kernel, theta, xi)
    J2_tilde = tf.tilt(J2, t, theta)
    F_J2 = tf.tilted_ft(J2_tilde, t)
    # FFT round-off (~1e-16) in the spectral tail would be divided by phi_theta in S; drop it
    xi_max = np.max(np.abs(xi)[np.abs(F_J2) > SPECTRAL_NOISE * np.max(np.abs(F_J2))])
    F_J2 = np.where(np.abs(xi) <= xi_max, F_J2, 0.0)
    resolved = np.abs(phi) > PHI_FLOOR
    F_I2 = np.where(resolved, phi * F_J2, 0.0)
    return {"xi": xi, "dxi": dxi, "phi": phi, "J2_tilde": J2_tilde, "F_J2": F_J2, "F_I2": F_I2, "resolved": resolved}


def source_constant(gt: dict, theta: float) -> float:
    """S of (4.9), evaluated on the resolved frequencies."""
    r = gt["resolved"]
    return conditions.source_constant(gt["F_I2"][r], gt["phi"][r], gt["xi"][r], theta, gt["dxi"])
