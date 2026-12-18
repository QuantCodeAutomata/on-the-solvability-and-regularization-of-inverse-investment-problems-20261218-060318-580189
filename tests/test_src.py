"""Unit tests of the library modules on small synthetic inputs."""
import numpy as np
import pytest

from data import generate_synthetic as gs
from src import conditions, ground_truth, regularization as reg
from src import tilted_fourier as tf
from src.binomial import functional_residual, series_branch, series_J2, solve_binomial
from src.inverse_marginal import J1, invert_decreasing, monotonicity_report, power_mixture
from src.kernels import BinomialKernel, BlackScholesKernel, GammaExpKernel, apply_K, phi_theta

KERNEL = BinomialKernel(p=0.5, q=0.75)
M = {0.5: 1.0, 2.0: 1.0}


def test_binomial_parameters_match_example_5_1():
    assert KERNEL.z_u == pytest.approx(1.5)
    assert KERNEL.z_d == pytest.approx(0.5)
    assert KERNEL.theta_0 == pytest.approx(1.0)
    assert KERNEL.a(KERNEL.theta_0) == pytest.approx(KERNEL.b(KERNEL.theta_0))


def test_binomial_kernel_has_unit_mean_and_matches_moments():
    z, w = KERNEL.prob_weights()
    assert np.sum(w * z) == pytest.approx(1.0)
    for g in (0.5, 2.0):
        assert KERNEL.moment(1 - 1 / g) == pytest.approx(KERNEL.a(1 / g) + KERNEL.b(1 / g))


def test_invalid_kernels_rejected():
    with pytest.raises(ValueError):
        BinomialKernel(p=0.5, q=0.5)
    with pytest.raises(ValueError):
        BlackScholesKernel(lam=0.0)


def test_binomial_phi_bounded_away_from_zero_off_theta_0():
    xi = np.linspace(-50, 50, 20001)
    for theta in (0.5, 0.9, 1.1, 2.0):
        gap = abs(KERNEL.a(theta) - KERNEL.b(theta))
        assert np.min(np.abs(phi_theta(KERNEL, theta, xi))) >= gap * (1 - 1e-12)


def test_binomial_phi_vanishes_at_theta_0():
    xi_star = np.pi / np.log(KERNEL.z_d / KERNEL.z_u)
    assert abs(phi_theta(KERNEL, KERNEL.theta_0, xi_star)) < 1e-15


def test_series_branch_selection_and_critical_theta():
    assert series_branch(KERNEL, 0.7) == "up"
    assert series_branch(KERNEL, 1.2) == "down"
    with pytest.raises(ValueError):
        series_branch(KERNEL, KERNEL.theta_0)


@pytest.mark.parametrize("theta", [0.7, 1.2])
def test_series_solution_solves_functional_equation(theta):
    I2 = gs.log_gaussian_bump(0.01, 1.5)
    I, J, _ = solve_binomial(KERNEL, M, I2, theta, 1e-15, 600)
    y = np.exp(np.linspace(-6, 6, 301))
    res = functional_residual(KERNEL, J, I, y)
    assert np.max(np.abs(res) / I(y)) < 1e-12


def test_series_terms_decay_geometrically():
    I2 = gs.log_gaussian_bump(0.01, 1.5)
    _, n_loose = series_J2(KERNEL, I2, np.array([1.0]), 0.7, 1e-6, 600, series_pad=5.0)
    _, n_tight = series_J2(KERNEL, I2, np.array([1.0]), 0.7, 1e-12, 600, series_pad=5.0)
    assert n_tight > n_loose


def test_series_does_not_converge_error_when_max_terms_too_small():
    I2 = gs.log_gaussian_bump(0.01, 1.5)
    with pytest.raises(RuntimeError):
        series_J2(KERNEL, I2, np.array([1.0]), 0.7, 1e-15, 3)


def test_J1_closed_form_example_5_1():
    y = np.array([0.3, 1.0, 4.0])
    expected = 0.75 * y ** -2.0 + (np.sqrt(6) - np.sqrt(2)) * y ** -0.5
    np.testing.assert_allclose(J1(y, M, KERNEL), expected, rtol=1e-13)


def test_example_5_1_D_solves_homogeneous_equation():
    y = np.exp(np.linspace(-8, 8, 501))
    lhs = 0.75 * gs.example_5_1_D(1.5 * y) + 0.25 * gs.example_5_1_D(0.5 * y)
    assert np.max(np.abs(lhs)) < 1e-12 * np.max(np.abs(gs.example_5_1_D(y)))


def test_tilted_ft_matches_gaussian_closed_form():
    t, dt = tf.make_grid(40.0, 2 ** 13)
    xi = tf.freq_grid(len(t), dt)
    g_tilde = np.exp(-t ** 2 / 2)
    F = tf.tilted_ft(g_tilde, t)
    np.testing.assert_allclose(F, np.sqrt(2 * np.pi) * np.exp(-xi ** 2 / 2), atol=1e-12)


def test_plancherel_identity_and_roundtrip():
    t, dt = tf.make_grid(40.0, 2 ** 13)
    g_tilde = np.exp(-(t - 1) ** 2) * np.cos(3 * t)
    F = tf.tilted_ft(g_tilde, t)
    assert tf.l_theta_norm_spectral(F, tf.freq_spacing(t)) == pytest.approx(tf.l_theta_norm(g_tilde, dt), rel=1e-10)
    np.testing.assert_allclose(tf.inverse_tilted_ft(F, t).real, g_tilde, atol=1e-12)


def test_T_operator_in_frequency_domain():
    t, _ = tf.make_grid(40.0, 2 ** 13)
    theta = 0.8
    g = lambda y: np.exp(-np.log(y) ** 2 / 2) * y ** -theta
    Tg_tilde = tf.apply_T_tilted(tf.tilt(g, t, theta), t, theta)
    xi = tf.freq_grid(len(t), t[1] - t[0])
    F_Tg = tf.tilted_ft(Tg_tilde, t)
    np.testing.assert_allclose(F_Tg, (theta - 1j * xi) * tf.tilted_ft(tf.tilt(g, t, theta), t), atol=1e-9)


def test_black_scholes_moments_and_phi_formula():
    k = BlackScholesKernel(lam=0.5)
    xi = np.linspace(-5, 5, 11)
    np.testing.assert_allclose(k.phi(0.7, xi), phi_theta(k, 0.7, xi), rtol=1e-13)
    assert k.moment(1.0) == pytest.approx(1.0)
    assert np.all(np.abs(k.phi(0.7, np.array([0.0, 10.0, 20.0]))) > 0)
    assert abs(k.phi(0.7, 20.0)) < 1e-20 * abs(k.phi(0.7, 0.0))


def test_black_scholes_gauss_hermite_reproduces_moments():
    k = BlackScholesKernel(lam=0.5)
    z, pi = k.prob_weights()
    assert np.sum(pi) == pytest.approx(1.0)
    assert np.sum(pi * z ** 1.7) == pytest.approx(float(k.moment(1.7)), rel=1e-10)


def test_gamma_kernel_normalisation_and_density():
    k = GammaExpKernel(shape=3.0, scale=0.4)
    z, pi = k.prob_weights()
    assert np.sum(pi) == pytest.approx(1.0, abs=1e-10)
    assert np.sum(pi * z) == pytest.approx(1.0, abs=1e-10)
    s = np.linspace(-5, 15, 200001)
    assert np.sum(k.pdf_log_z(s)) * (s[1] - s[0]) == pytest.approx(1.0, abs=1e-4)
    assert np.sum(pi * z ** (0.3 + 1j * 2.0)) == pytest.approx(complex(k.moment(0.3 + 1j * 2.0)), rel=1e-8)


def test_forward_operator_multiplies_spectrum_by_phi():
    k = BlackScholesKernel(lam=0.5)
    theta = 1.0
    t, _ = tf.make_grid(60.0, 2 ** 13)
    J2 = gs.ground_truth_J2(theta, 0.01, 2.0, 0.5)
    KJ2_tilde = np.exp(theta * t) * apply_K(k, J2, np.exp(t))
    xi = tf.freq_grid(len(t), t[1] - t[0])
    F_lhs = tf.tilted_ft(KJ2_tilde, t)
    F_rhs = phi_theta(k, theta, xi) * tf.tilted_ft(tf.tilt(J2, t, theta), t)
    sel = np.abs(xi) < 8
    np.testing.assert_allclose(F_lhs[sel], F_rhs[sel], atol=1e-12)


def test_tikhonov_spectrum_is_inverse_for_alpha_to_zero_and_damped_otherwise():
    xi = np.linspace(-10, 10, 101)
    phi = np.exp(-xi ** 2 / 2) + 0j
    F = phi * np.exp(-xi ** 2 / 4)
    exact = F / phi
    approx = reg.tikhonov_spectrum(F, phi, xi, 1.0, 1e-14)
    np.testing.assert_allclose(approx[np.abs(xi) < 3], exact[np.abs(xi) < 3], rtol=1e-6)
    assert np.all(np.abs(reg.tikhonov_spectrum(F, phi, xi, 1.0, 1.0)) <= np.abs(exact) + 1e-15)
    with pytest.raises(ValueError):
        reg.tikhonov_spectrum(F, phi, xi, 1.0, 0.0)


def test_tikhonov_minimises_functional():
    xi = np.linspace(-12, 12, 481)
    dxi = xi[1] - xi[0]
    phi = np.exp(-xi ** 2 / 2) + 0j
    F = phi * np.exp(-xi ** 2 / 4) + 1e-3 * np.exp(-(xi - 6) ** 2)
    alpha, theta = 1e-3, 1.0
    G = reg.tikhonov_spectrum(F, phi, xi, theta, alpha)
    base = reg.tikhonov_objective(G, F, phi, xi, theta, alpha, dxi)
    rng = np.random.default_rng(0)
    for _ in range(10):
        d = 1e-2 * (rng.standard_normal(len(xi)) + 1j * rng.standard_normal(len(xi))) * np.exp(-xi ** 2 / 20)
        assert reg.tikhonov_objective(G + d, F, phi, xi, theta, alpha, dxi) > base


def test_picard_integral_diverges_for_slowly_decaying_data():
    xi = np.linspace(-12, 12, 4801)
    dxi = xi[1] - xi[0]
    phi = np.exp(-xi ** 2 / 2) + 0j
    good = phi * np.exp(-xi ** 2 / 4)
    bad = phi * (1 + xi ** 2) ** -0.25
    vals_good = [conditions.picard_integral(good[np.abs(xi) <= c], phi[np.abs(xi) <= c], dxi) for c in (4, 8, 12)]
    vals_bad = [conditions.picard_integral(bad[np.abs(xi) <= c], phi[np.abs(xi) <= c], dxi) for c in (4, 8, 12)]
    assert vals_good[2] == pytest.approx(vals_good[0], rel=1e-3)
    assert vals_bad[2] > 1.4 * vals_bad[0]


def test_invert_decreasing_and_monotonicity_report():
    f = lambda y: 1 / y + 2 / np.sqrt(y)
    s = np.array([0.5, 1.0, 5.0])
    x = invert_decreasing(f, s)
    np.testing.assert_allclose(f(x), s, rtol=1e-10)
    assert monotonicity_report(lambda y: y ** -0.5 + y ** -2.0)["strictly_decreasing"]
    assert not monotonicity_report(lambda y: y ** -0.5 + 0.5 * np.sin(np.log(y) * 5))["strictly_decreasing"]


def test_ground_truth_satisfies_forward_relation_and_source_constant():
    k = BlackScholesKernel(lam=0.5)
    t, _ = tf.make_grid(60.0, 2 ** 13)
    gt = ground_truth.build(k, 1.0, gs.ground_truth_J2(1.0, 0.01, 2.0, 0.5), t)
    r = gt["resolved"]
    np.testing.assert_allclose(gt["F_I2"][r], (gt["phi"] * gt["F_J2"])[r])
    S = ground_truth.source_constant(gt, 1.0)
    w = np.sqrt(1 + 1.0 + gt["xi"][r] ** 2) * gt["F_J2"][r] / np.abs(gt["phi"][r])
    direct = tf.l_theta_norm_spectral(w, gt["dxi"])
    assert S == pytest.approx(direct, rel=1e-6)


def test_power_mixture_decreasing_with_limits():
    y = np.array([1e-12, 1.0, 1e12])
    v = power_mixture(y, M)
    assert v[0] > v[1] > v[2] > 0
    assert v[0] > 1e5 and v[2] < 1e-5
