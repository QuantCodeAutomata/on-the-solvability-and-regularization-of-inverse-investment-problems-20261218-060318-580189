"""Experiment 2: tilt-dependence in the binomial model, Example 5.1.

Run from the repository root:  python -m exp.exp2
"""
import time

import matplotlib.pyplot as plt
import numpy as np

from data import generate_synthetic as gs
from src import conditions, reporting
from src import config as C
from src import tilted_fourier as tf
from src.binomial import functional_residual, series_J2, series_branch
from src.inverse_marginal import J1, check_inverse_marginal_utility, monotonicity_report, power_mixture, tau_1
from src.kernels import BinomialKernel, phi_theta


def make_functions(kernel: BinomialKernel, eps: float):
    """I, J1 and the closed-form solutions J^{theta'}, J^{theta''} of Example 5.1."""
    I2 = gs.example_5_1_I2(eps)

    def I(y):
        return power_mixture(y, C.EXP2_M) + I2(y)

    def J_1(y):
        return J1(y, C.EXP2_M, kernel)

    def J_low(y):
        y = np.asarray(y, dtype=float)
        return J_1(y) + 2.0 * y / (1.0 + 2.0 * y) * eps * gs.example_5_1_D(y)

    def J_high(y):
        y = np.asarray(y, dtype=float)
        return J_1(y) - eps * gs.example_5_1_D(y) / (1.0 + 2.0 * y)

    return I2, I, J_1, J_low, J_high


def theta_conditions(kernel: BinomialKernel, theta: float, I2, t: np.ndarray) -> dict:
    """Assumption 2.5 side conditions, Picard (2.5) and regularity (3.2) for one tilting parameter."""
    dt, dxi = t[1] - t[0], tf.freq_spacing(t)
    xi = tf.freq_grid(len(t), dt)
    F = tf.tilted_ft(tf.tilt(I2, t, theta), t)
    phi = phi_theta(kernel, theta, xi)
    t2, t1 = conditions.tau_2(F, phi, xi, theta, dxi), tau_1(theta, C.EXP2_M, kernel)
    return {
        "theta": theta, "a_theta": kernel.a(theta), "b_theta": kernel.b(theta),
        "abs_a_minus_b": abs(kernel.a(theta) - kernel.b(theta)),
        "norm_I2_L_theta": tf.l_theta_norm(tf.tilt(I2, t, theta), dt),
        "picard_integral": conditions.picard_integral(F, phi, dxi),
        "tau_1": t1, "tau_2": t2, "regularity_3_2_holds": bool(t2 < t1),
        "tau_2_over_tau_1": t2 / t1,
        "E_abs_log_Z": float(np.sum(kernel.prob_weights()[1] * np.abs(np.log(kernel.prob_weights()[0])))),
    }


def eps_scan(kernel: BinomialKernel, y: np.ndarray, t: np.ndarray) -> list[dict]:
    """Monotonicity of I and of the closed-form J's, and tau_2 < tau_1, as functions of eps."""
    rows = []
    for eps in C.EXP2_EPS_SCAN:
        I2, I, _, J_low, J_high = make_functions(kernel, eps)
        row = {"eps": eps}
        for name, f in (("I", I), ("J_theta_prime", J_low), ("J_theta_double_prime", J_high)):
            rep = monotonicity_report(f, n=200001)
            row[f"{name}_strictly_decreasing"] = rep["strictly_decreasing"]
        for tag, theta in (("theta_prime", C.EXP2_THETA_1), ("theta_double_prime", C.EXP2_THETA_2)):
            c = theta_conditions(kernel, theta, I2, t)
            row[f"tau2_over_tau1_{tag}"] = c["tau_2_over_tau_1"]
        rows.append(row)
    return rows


def norm_growth(f, theta: float, half_widths=(20.0, 40.0, 80.0)) -> list[float]:
    """L_theta norm of f(y) restricted to |log y| <= w: bounded iff f lies in L_theta."""
    out = []
    for w in half_widths:
        t = np.linspace(-w, w, int(2 ** 16))
        out.append(tf.l_theta_norm(np.exp(theta * t) * f(np.exp(t)), t[1] - t[0]))
    return out


def main() -> None:
    start = time.time()
    kernel = BinomialKernel(C.EXP2_P, C.EXP2_Q)
    t, _ = tf.make_grid(C.GRID_HALF_WIDTH, C.GRID_POINTS)
    y = np.exp(np.linspace(-C.Y_RESIDUAL_LOG_RANGE, C.Y_RESIDUAL_LOG_RANGE, C.Y_RESIDUAL_POINTS))
    eps = C.EXP2_EPS
    I2, I, J_1, J_low, J_high = make_functions(kernel, eps)
    th1, th2 = C.EXP2_THETA_1, C.EXP2_THETA_2

    res = {"p": C.EXP2_P, "q": C.EXP2_Q, "z_u": kernel.z_u, "z_d": kernel.z_d, "eps": eps,
           "theta_0": kernel.theta_0, "theta_prime": th1, "theta_double_prime": th2,
           "theta_0_between": bool(th1 < kernel.theta_0 < th2),
           "tilt_independence_5_1_fails": bool(kernel.theta_0 in (th1, th2) or th1 < kernel.theta_0 < th2)}

    # J1 from (2.6) against the stated closed form
    y_chk = np.exp(np.linspace(-5, 5, 101))
    stated = 0.75 * y_chk ** -2.0 + (np.sqrt(6.0) - np.sqrt(2.0)) * y_chk ** -0.5
    res["J1_weights"] = {"gamma_1/2": float(1.0 / kernel.moment(1.0 - 2.0)), "gamma_2": float(1.0 / kernel.moment(0.5)),
                         "stated_3/4": 0.75, "stated_sqrt6_minus_sqrt2": float(np.sqrt(6.0) - np.sqrt(2.0))}
    res["J1_max_abs_diff_vs_stated"] = float(np.max(np.abs(J_1(y_chk) - stated)))

    res["conditions"] = [theta_conditions(kernel, th, I2, t) for th in (th1, th2)]
    res["I_monotonicity"] = monotonicity_report(I, n=200001)

    # functional equation, ordering and difference of the closed forms
    sol = {}
    for name, f in (("J_theta_prime", J_low), ("J_theta_double_prime", J_high)):
        r = functional_residual(kernel, f, I, y)
        mono = monotonicity_report(f, n=200001)
        util = check_inverse_marginal_utility(f, I, kernel, C.UTILITY_X_POINTS, C.VALUE_AT_ONE)
        sol[name] = {"max_abs_residual": float(np.max(np.abs(r))), "max_rel_residual": float(np.max(np.abs(r) / I(y))),
                     "strictly_decreasing": mono["strictly_decreasing"], "left_end": mono["value_at_left_end"],
                     "right_end": mono["value_at_right_end"], "utility_check_max_abs_err": util["max_abs_err"]}
    res["solutions"] = sol
    diff = J_low(y) - J_high(y)
    res["max_scaled_diff_minus_epsD"] = float(np.max(np.abs(diff - eps * gs.example_5_1_D(y)) * y) / eps)
    res["max_abs_diff_J"] = float(np.max(np.abs(diff)))
    hom = kernel.q * gs.example_5_1_D(kernel.z_u * y) + (1.0 - kernel.q) * gs.example_5_1_D(kernel.z_d * y)
    res["homogeneous_max_abs_D"] = float(np.max(np.abs(hom)))  # D ~ 1/y, scaled version below
    res["homogeneous_max_rel_D"] = float(np.max(np.abs(hom) * y))

    # series (6.5) at further tilts on each side of theta_0 reproduces the closed forms
    series = []
    for theta in C.EXP2_SAME_SIDE_THETAS + (th1, th2):
        j2, n_terms = series_J2(kernel, I2, y, theta, C.SERIES_TOL, C.SERIES_MAX_TERMS)
        target = J_low(y) if theta < kernel.theta_0 else J_high(y)
        series.append({"theta": theta, "branch": series_branch(kernel, theta), "terms": n_terms,
                       "max_abs_diff_to_closed_form": float(np.max(np.abs(j2 + J_1(y) - target))),
                       "max_rel_diff_to_closed_form": float(np.max(np.abs(j2 + J_1(y) - target) / np.abs(target)))})
    res["series_vs_closed_form"] = series

    # class membership: each solution's J2 lies in its own L_theta only
    comp_low = lambda u: J_low(u) - J_1(u)
    comp_high = lambda u: J_high(u) - J_1(u)
    res["norm_growth_half_widths"] = [20.0, 40.0, 80.0]
    res["norms_J2_low_in_L_theta_prime"] = norm_growth(comp_low, th1)
    res["norms_J2_low_in_L_theta_double_prime"] = norm_growth(comp_low, th2)
    res["norms_J2_high_in_L_theta_double_prime"] = norm_growth(comp_high, th2)
    res["norms_J2_high_in_L_theta_prime"] = norm_growth(comp_high, th1)

    # singularity of phi at theta_0
    xi_star = np.pi / np.log(kernel.z_d / kernel.z_u)
    phi0 = kernel.a(kernel.theta_0) * kernel.z_u ** (1j * xi_star) + kernel.b(kernel.theta_0) * kernel.z_d ** (1j * xi_star)
    res["phi_theta0_at_xi_star"] = {"xi_star": float(xi_star), "abs_phi": float(abs(phi0)),
                                    "abs_phi_at_zero": float(abs(phi_theta(kernel, kernel.theta_0, 0.0)))}
    xi = np.linspace(-30, 30, 60001)
    res["min_abs_phi_theta_prime"] = float(np.min(np.abs(phi_theta(kernel, th1, xi))))
    res["min_abs_phi_theta_double_prime"] = float(np.min(np.abs(phi_theta(kernel, th2, xi))))

    res["eps_scan"] = eps_scan(kernel, y, t)
    res["runtime_seconds"] = time.time() - start
    reporting.save_json("exp2_summary", res)
    reporting.save_table("exp2_eps_scan", res["eps_scan"])
    reporting.save_table("exp2_series_vs_closed_form", series)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    yy = np.exp(np.linspace(-4, 6, 3000))
    axes[0].loglog(yy, J_low(yy), label="J^{theta'}, theta'=3/4"); axes[0].loglog(yy, J_high(yy), "--", label="J^{theta''}, theta''=3/2")
    axes[0].loglog(yy, I(yy), ":", label="I"); axes[0].set(title="Two inverse marginals", xlabel="y"); axes[0].legend()
    axes[1].semilogx(yy, J_low(yy) - J_high(yy), label="J^{theta'} - J^{theta''}")
    axes[1].semilogx(yy, eps * gs.example_5_1_D(yy), "--", label="eps D(y)"); axes[1].set(title="Difference = eps D", xlabel="y"); axes[1].legend()
    yh = np.exp(np.linspace(-6, 6, 3000))
    axes[2].semilogx(yh, (kernel.q * gs.example_5_1_D(kernel.z_u * yh) + (1 - kernel.q) * gs.example_5_1_D(kernel.z_d * yh)) * yh)
    axes[2].set(title="y x (E[Z D(yZ)]) (machine zero)", xlabel="y")
    reporting.save_figure("exp2_example_5_1", fig)

    for k in ("theta_0_between", "J1_max_abs_diff_vs_stated", "max_scaled_diff_minus_epsD", "homogeneous_max_abs_D"):
        print(k, res[k])
    for c in res["conditions"]:
        print(c["theta"], "tau2/tau1", c["tau_2_over_tau_1"], "picard", c["picard_integral"])
    for k, v in sol.items():
        print(k, v)
    print(f"done in {res['runtime_seconds']:.0f}s")


if __name__ == "__main__":
    main()
