"""Experiment 1: binomial-model inverse investment problem, series solution (6.5) and stability (4.4).

Run from the repository root:  python -m exp.exp1
"""
import time

import matplotlib.pyplot as plt
import numpy as np

from data import generate_synthetic as gs
from src import config as C
from src import conditions, reporting
from src import tilted_fourier as tf
from src.binomial import functional_residual, series_J2, series_branch, solve_binomial
from src.inverse_marginal import check_inverse_marginal_utility, monotonicity_report, tau_1
from src.kernels import BinomialKernel, phi_theta


def l_theta_of(f, theta: float, t: np.ndarray) -> float:
    """||f||_{L_theta} of a callable f(y) on the grid t."""
    return tf.l_theta_norm(tf.tilt(f, t, theta), t[1] - t[0])


def scaled(h, norm: float, theta: float, t: np.ndarray):
    """h rescaled to the L_theta norm `norm`."""
    c = norm / l_theta_of(h, theta, t)
    return lambda y: c * h(y)


def conditions_for_theta(kernel: BinomialKernel, theta: float, I2, t: np.ndarray) -> dict:
    """Assumption 2.5 / Picard / (6.3) / L_theta membership for one tilting parameter."""
    dt, xi = t[1] - t[0], tf.freq_grid(len(t), t[1] - t[0])
    dxi = tf.freq_spacing(t)
    F = tf.tilted_ft(tf.tilt(I2, t, theta), t)
    phi = phi_theta(kernel, theta, xi)
    gap = abs(kernel.a(theta) - kernel.b(theta))
    lhs, rhs = conditions.tau_2_binomial_bound(F, xi, theta, dxi), gap * tau_1(theta, C.EXP1_M, kernel)
    return {
        "theta": theta, "theta_0": kernel.theta_0, "a_theta": kernel.a(theta), "b_theta": kernel.b(theta),
        "branch": series_branch(kernel, theta), "abs_a_minus_b": gap,
        "min_abs_phi_on_grid": float(np.min(np.abs(phi))),
        "min_abs_phi_ge_gap": bool(np.min(np.abs(phi)) >= gap * (1 - 1e-9)),
        "norm_I2_L_theta": tf.l_theta_norm(tf.tilt(I2, t, theta), dt),
        "norm_I2_spectral": tf.l_theta_norm_spectral(F, dxi),
        "picard_integral": conditions.picard_integral(F, phi, dxi),
        "regularity_lhs_6_3": lhs, "regularity_rhs_6_3": rhs, "regularity_6_3_holds": bool(lhs < rhs),
    }


def verify_solution(kernel: BinomialKernel, theta: float, I2) -> tuple[dict, tuple]:
    """Residual of (6.2), monotonicity, limits and utility recovery for J = J1 + J2."""
    I, J, J2 = solve_binomial(kernel, C.EXP1_M, I2, theta, C.SERIES_TOL, C.SERIES_MAX_TERMS)
    y = np.exp(np.linspace(-C.Y_RESIDUAL_LOG_RANGE, C.Y_RESIDUAL_LOG_RANGE, C.Y_RESIDUAL_POINTS))
    res = functional_residual(kernel, J, I, y)
    _, n_terms = series_J2(kernel, I2, y, theta, C.SERIES_TOL, C.SERIES_MAX_TERMS)
    mono_J, mono_I = monotonicity_report(J), monotonicity_report(I)
    util = check_inverse_marginal_utility(J, I, kernel, C.UTILITY_X_POINTS, C.VALUE_AT_ONE)
    out = {
        "series_terms": n_terms,
        "max_abs_residual": float(np.max(np.abs(res))),
        "max_rel_residual": float(np.max(np.abs(res) / I(y))),
        "J_strictly_decreasing": mono_J["strictly_decreasing"], "I_strictly_decreasing": mono_I["strictly_decreasing"],
        "J_left_end_value": mono_J["value_at_left_end"], "J_right_end_value": mono_J["value_at_right_end"],
        "utility_check_max_abs_err": util["max_abs_err"], "utility_check_rows": util["rows"],
    }
    return out, (I, J, J2)


def stability_study(kernel: BinomialKernel, theta: float, I2, J2, t: np.ndarray) -> list[dict]:
    """Bound (4.4): ||J2^h - J2||_{L_theta} <= ||h||_{L_theta} / |a_theta - b_theta|."""
    gap = abs(kernel.a(theta) - kernel.b(theta))
    rng = np.random.default_rng(C.RANDOM_SEED)
    xi_star = np.pi / abs(np.log(kernel.z_d / kernel.z_u))  # |phi_{theta}| is smallest here (6.4)
    shapes = {
        "random": gs.random_harmonic_function(theta, C.EXP1_H_RANDOM_TERMS, 5.0, C.EXP1_H_WIDTH, 1.0, rng),
        "worst_frequency": gs.tilted_envelope_function(theta, xi_star, C.EXP1_H_WIDTH, 1.0),
        "zero_frequency": gs.tilted_envelope_function(theta, 0.0, C.EXP1_H_WIDTH, 1.0),
    }
    y = np.exp(t)
    base = J2(y)
    rows = []
    for name, shape in shapes.items():
        for norm in C.EXP1_H_NORMS:
            h = scaled(shape, norm, theta, t)
            diff = series_J2(kernel, lambda u: I2(u) + h(u), y, theta, C.SERIES_TOL, C.SERIES_MAX_TERMS)[0] - base
            d_norm = tf.l_theta_norm(np.exp(theta * t) * diff, t[1] - t[0])
            rows.append({"theta": theta, "perturbation": name, "h_norm": norm, "J2_diff_norm": d_norm,
                         "ratio": d_norm / norm, "lipschitz_constant_bound": 1.0 / gap,
                         "bound_holds": bool(d_norm <= norm / gap * (1 + 1e-9))})
    return rows


def make_figure(kernel, results, curves) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    y = np.exp(np.linspace(-6, 6, 1200))
    for theta, (I, J, J2) in curves.items():
        axes[0].loglog(y, J(y), label=f"J, theta={theta}")
    axes[0].loglog(y, curves[C.EXP1_THETAS[0]][0](y), "k--", label="I")
    axes[0].set(title="Inverse marginals I and J", xlabel="y", ylabel="value"); axes[0].legend()
    for theta, (I, J, J2) in curves.items():
        axes[1].semilogx(y, J2(y), label=f"J2, theta={theta}")
    axes[1].set(title="Series component J2 (6.5)", xlabel="y", ylabel="J2(y)"); axes[1].legend()
    for theta in C.EXP1_THETAS:
        rows = [r for r in results["stability"] if r["theta"] == theta and r["perturbation"] == "worst_frequency"]
        axes[2].loglog([r["h_norm"] for r in rows], [r["J2_diff_norm"] for r in rows], "o-", label=f"theta={theta}")
        axes[2].loglog([r["h_norm"] for r in rows], [r["h_norm"] / abs(kernel.a(theta) - kernel.b(theta)) for r in rows], "k:")
    axes[2].set(title="Stability (4.4): error vs ||h|| (dotted: bound)", xlabel="||h||", ylabel="||J2^h - J2||"); axes[2].legend()
    reporting.save_figure("exp1_binomial", fig)


def main() -> None:
    start = time.time()
    kernel = BinomialKernel(C.EXP1_P, C.EXP1_Q)
    t, _ = tf.make_grid(C.GRID_HALF_WIDTH, C.GRID_POINTS)
    I2 = gs.log_gaussian_bump(C.EXP1_EPS, C.EXP1_I2_WIDTH)
    results = {"p": C.EXP1_P, "q": C.EXP1_Q, "z_u": kernel.z_u, "z_d": kernel.z_d, "theta_0": kernel.theta_0,
               "m": {str(g): w for g, w in C.EXP1_M.items()}, "conditions": [], "solution": [], "stability": []}
    curves = {}
    for theta in C.EXP1_THETAS:
        results["conditions"].append(conditions_for_theta(kernel, theta, I2, t))
        sol, curves[theta] = verify_solution(kernel, theta, I2)
        results["solution"].append({"theta": theta, **sol})
        results["stability"] += stability_study(kernel, theta, I2, curves[theta][2], t)
    results["all_bounds_hold"] = all(r["bound_holds"] for r in results["stability"])
    results["runtime_seconds"] = time.time() - start
    reporting.save_json("exp1_summary", results)
    reporting.save_table("exp1_stability", results["stability"])
    make_figure(kernel, results, curves)
    for c, s in zip(results["conditions"], results["solution"]):
        print(f"theta={c['theta']}: branch={c['branch']} (6.3) {c['regularity_6_3_holds']} "
              f"max rel residual={s['max_rel_residual']:.2e} utility err={s['utility_check_max_abs_err']:.2e}")
    print("stability bound holds everywhere:", results["all_bounds_hold"], f"({results['runtime_seconds']:.0f}s)")


if __name__ == "__main__":
    main()
