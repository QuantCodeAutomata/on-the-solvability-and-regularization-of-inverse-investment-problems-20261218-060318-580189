"""Synthetic inputs of the experiments (no market data is used).

Functions of y > 0 are returned as vectorised callables; perturbations used with FFT-based
routines are returned as samples of their tilted representation e^(theta t) h(e^t) on the grid t.
"""
import numpy as np


def log_gaussian_bump(amplitude: float, width: float):
    """I2(y) = amplitude * exp(-(log y)^2 / (2 width^2)); in L_theta for every theta."""
    def I2(y):
        return amplitude * np.exp(-np.log(np.asarray(y, dtype=float)) ** 2 / (2.0 * width ** 2))

    return I2


def example_5_1_I2(eps: float):
    """I2(y) = eps cos(pi log_3 y) / ((1 + y)(1 + 3y)) of Example 5.1."""
    def I2(y):
        y = np.asarray(y, dtype=float)
        return eps * np.cos(np.pi * np.log(y) / np.log(3.0)) / ((1.0 + y) * (1.0 + 3.0 * y))

    return I2


def example_5_1_D(y):
    """D(y) = y^(-1) cos(pi log_3(2y/3)) of Example 5.1."""
    y = np.asarray(y, dtype=float)
    return np.cos(np.pi * np.log(2.0 * y / 3.0) / np.log(3.0)) / y


def tilted_envelope_function(theta: float, center_freq: float, width: float, amplitude: float):
    """Function of y whose tilted representation is amplitude exp(-t^2/(2 width^2)) cos(center_freq t)."""
    def h(y):
        t = np.log(np.asarray(y, dtype=float))
        return amplitude * np.exp(-theta * t - t ** 2 / (2.0 * width ** 2)) * np.cos(center_freq * t)

    return h


def random_harmonic_function(theta: float, n_terms: int, max_freq: float, width: float, amplitude: float,
                             rng: np.random.Generator):
    """Random sum of Gaussian-enveloped harmonics (tilted representation), a generic element of L_theta."""
    freqs = rng.uniform(0.0, max_freq, n_terms)
    phases = rng.uniform(0.0, 2.0 * np.pi, n_terms)
    coefs = rng.normal(size=n_terms) / np.sqrt(n_terms)

    def h(y):
        t = np.log(np.asarray(y, dtype=float))
        wave = sum(c * np.cos(f * t + p) for c, f, p in zip(coefs, freqs, phases))
        return amplitude * np.exp(-theta * t - t ** 2 / (2.0 * width ** 2)) * wave

    return h


def ground_truth_J2(theta: float, amplitude: float, variance: float, modulation: float):
    """J2(y) = amplitude y^(-theta) exp(-(log y)^2 / (2 variance)) (1 + modulation sin(log y)).

    With variance = 2 this is c y^(-theta) exp(-(log y)^2/4) (1 + 0.5 sin log y); both J2 and T J2
    lie in L_theta.
    """
    def J2(y):
        t = np.log(np.asarray(y, dtype=float))
        return amplitude * np.exp(-theta * t - t ** 2 / (2.0 * variance)) * (1.0 + modulation * np.sin(t))

    return J2


def band_limited_noise(t: np.ndarray, norm: float, band: tuple[float, float], width: float,
                       rng: np.random.Generator) -> np.ndarray:
    """Tilted samples of a random function with frequencies in `band`, Gaussian envelope, given L_theta norm."""
    n, dt = len(t), t[1] - t[0]
    xi = 2.0 * np.pi * np.fft.rfftfreq(n, d=dt)
    spec = np.where((xi >= band[0]) & (xi <= band[1]),
                    rng.normal(size=xi.size) + 1j * rng.normal(size=xi.size), 0.0)
    noise = np.fft.irfft(spec, n=n) * np.exp(-t ** 2 / (2.0 * width ** 2))
    return noise * (norm / np.sqrt(dt * np.sum(noise ** 2)))


def narrow_band_noise(t: np.ndarray, norm: float, freq: float, width: float) -> np.ndarray:
    """Tilted samples of envelope(t) cos(freq t) normalised to the L_theta norm `norm`."""
    h = np.exp(-t ** 2 / (2.0 * width ** 2)) * np.cos(freq * t)
    return h * (norm / np.sqrt((t[1] - t[0]) * np.sum(h ** 2)))
