"""Experiment 3: instability and Tikhonov regularisation in the Black-Scholes model.

Run from the repository root:  python -m exp.exp3
"""
import time

import matplotlib.pyplot as plt
import numpy as np

from data import generate_synthetic as gs
from src import config as C
from src import conditions, ground_truth, reporting
from src import regularization as reg
from src import tilted_fourier as tf
from src.inverse_marginal import J1, check_inverse_marginal_utility, monotonicity_report, power_mixture, tau_1
from src.kernels import BlackScholesKernel, apply_K, phi_theta


def moment_function_check(kernel: BlackScholesKernel, theta: float, rng: np.random.Generator) -> dict:
    """phi_theta of (6.9) against quadrature and Monte Carlo estimates of E[Z^(1-theta+i xi)]."""
    xi = np.array([0.0, 0.5, 1.0, 2.0, 3.0])
    closed = phi_theta(kernel, theta, xi)
    z, pi = kernel.prob_weights(C.QUAD_NODES)
    quad = np.array([np.sum(pi * z ** (1.0 - theta + 1j * x)) for x in xi])
    samples = np.exp(-kernel.lam * rng.standard_normal(C.EXP3_MC_SAMPLES) - kernel.lam ** 2 / 2.0)
    mc = np.array([np.mean(samples ** (1.0 - theta + 1j * x)) for x in xi])
    grid = np.linspace(0.0, 30.0, 3001)
    abs_phi = np.abs(phi_theta(kernel, theta, grid))
    return {"xi": xi, "max_rel_err_quadrature": float(np.max(np.abs(quad - closed) / np.abs(closed))),
            "max_abs_err_monte_carlo": float(np.max(np.abs(mc - closed))),
            "abs_phi_at_xi": {str(float(x)): float(a) for x, a in zip(grid[[0, 300, 600, 1500, 3000]], abs_phi[[0, 300, 600, 1500, 3000]])},
            "E_Z_pow_1_minus_theta": float(kernel.moment(1.0 - theta)),
            "max_abs_err_log_modulus_vs_formula": float(np.max(np.abs(
                np.log(np.abs(kernel.moment(1.0 - theta + 1j * grid))) - (np.log(kernel.moment(1.0 - theta)) - kernel.lam ** 2 * grid ** 2 / 2.0))))}


def forward_check(kernel, theta: float, J2, gt: dict, t: np.ndarray) -> dict:
    """F_theta(K J2) = phi_theta F_theta J2 using the Gaussian convolution (6.6) by Gauss-Hermite quadrature."""
    KJ2_tilde = lambda tt: np.exp(theta * tt) * apply_K(kernel, J2, np.exp(tt), C.QUAD_NODES)
    quad_tilde = KJ2_tilde(t)
    F_quad = tf.tilted_ft(quad_tilde, t)
    r = gt["resolved"]
    return {"max_abs_spectrum_diff": float(np.max(np.abs(F_quad[r] - gt["F_I2"][r]))),
            "rel_L_theta_diff": tf.l_theta_norm_spectral(F_quad[r] - gt["F_I2"][r], gt["dxi"])
            / tf.l_theta_norm_spectral(gt["F_I2"][r], gt["dxi"])}


def instability_demo(gt: dict, theta: float, t: np.ndarray, rng: np.random.Generator) -> dict:
    """Unregularised inversion (4.2) of perturbed data: error/||h|| is unbounded as noise moves to high frequency."""
    xi, phi, dxi = gt["xi"], gt["phi"], gt["dxi"]
    cutoff = float(np.max(np.abs(xi[gt["resolved"]])))
    rows = []
    for k in C.EXP3_NOISE_EXPONENTS:
        for xi0 in C.EXP3_HF_FREQUENCIES:
            F_h = np.exp(-(xi - xi0) ** 2 / (2.0 * C.EXP3_HF_WIDTH_XI ** 2)) + np.exp(-(xi + xi0) ** 2 / (2.0 * C.EXP3_HF_WIDTH_XI ** 2))
            F_h = F_h * (10.0 ** -k / tf.l_theta_norm_spectral(F_h, dxi))  # real h: F_h(-xi) = conj F_h(xi); ||h|| = 10^-k
            J2h = reg.inversion_spectrum(gt["F_I2"] + F_h, phi, xi, cutoff) - gt["F_J2"]
            err = tf.l_theta_norm_spectral(J2h, dxi)
            rows.append({"noise_exponent": k, "xi0": xi0, "h_norm": 10.0 ** -k, "error": err, "ratio": err / 10.0 ** -k,
                         "inv_abs_phi_at_xi0": float(1.0 / np.abs(phi_at(gt, xi0)))})
    random_rows = []
    for k in C.EXP3_NOISE_EXPONENTS:
        h = gs.band_limited_noise(t, 10.0 ** -k, C.EXP3_NOISE_BAND, C.EXP3_NOISE_WIDTH, rng)
        F_h = tf.tilted_ft(h, t)
        err = tf.l_theta_norm_spectral(reg.inversion_spectrum(gt["F_I2"] + F_h, phi, xi, cutoff) - gt["F_J2"], dxi)
        random_rows.append({"noise_exponent": k, "h_norm": 10.0 ** -k, "error_random_band_noise": err, "ratio": err / 10.0 ** -k})
    return {"cutoff_xi": cutoff, "narrow_band": rows, "random_band": random_rows}


def phi_at(gt: dict, xi0: float) -> complex:
    """phi_theta at the grid frequency nearest to xi0."""
    return gt["phi"][int(np.argmin(np.abs(gt["xi"] - xi0)))]


def no_solution_demo(kernel, theta: float, gt: dict) -> list[dict]:
    """Data with |F h| = (1+xi^2)^(-1) e^(-lam^2 xi^2/4) lies in L_theta but violates the Picard condition."""
    xi, dxi = gt["xi"], gt["dxi"]
    F_h = np.exp(-kernel.lam ** 2 * xi ** 2 / 4.0) / (1.0 + xi ** 2)
    rows = []
    for cutoff in C.EXP3_NO_SOLUTION_CUTOFFS:
        keep = (np.abs(xi) <= cutoff) & gt["resolved"]
        rows.append({"cutoff": cutoff, "norm_h_L_theta": tf.l_theta_norm_spectral(F_h, dxi),
                     "picard_integral_up_to_cutoff": conditions.picard_integral(F_h[keep], gt["phi"][keep], dxi),
                     "norm_J2_candidate_up_to_cutoff": tf.l_theta_norm_spectral(F_h[keep] / gt["phi"][keep], dxi)})
    return rows


def regularisation_study(gt: dict, theta: float, t: np.ndarray, S: float, rng: np.random.Generator, phi_abs) -> dict:
    """Bounds (4.7), (4.8), monotonicity of the regularisation error and the rate of Corollary 4.4."""
    xi, phi, dxi = gt["xi"], gt["phi"], gt["dxi"]
    r = gt["resolved"]
    F_I2, F_J2, w = gt["F_I2"], gt["F_J2"], reg.tikhonov_weight(xi, theta)
    snorm = lambda G: tf.l_theta_norm_spectral(G, dxi)

    def solve(F_data, alpha):
        return np.where(r, reg.tikhonov_spectrum(np.where(r, F_data, 0.0), np.where(r, phi, 1.0), xi, theta, alpha), 0.0)

    alphas = np.asarray(C.EXP3_ALPHAS)
    reg_err = np.array([snorm(solve(F_I2, a) - F_J2) for a in alphas])
    out = {"alpha": alphas, "regularisation_error": reg_err, "bound_sqrt_alpha_S_over_2": np.sqrt(alphas) * S / 2.0}
    out["reg_error_nondecreasing"] = bool(np.all(np.diff(reg_err) >= -1e-15 * reg_err.max()))
    out["reg_error_bound_holds"] = bool(np.all(reg_err <= out["bound_sqrt_alpha_S_over_2"] * (1 + 1e-9)))
    out["reg_error_at_smallest_alpha"] = float(reg_err[0])

    rows = []
    for k in C.EXP3_NOISE_EXPONENTS:
        for rep in range(C.EXP3_NOISE_REPEATS):
            h1 = tf.tilted_ft(gs.band_limited_noise(t, 10.0 ** -k, C.EXP3_NOISE_BAND, C.EXP3_NOISE_WIDTH, rng), t)
            h2 = tf.tilted_ft(gs.band_limited_noise(t, 10.0 ** -k, C.EXP3_NOISE_BAND, C.EXP3_NOISE_WIDTH, rng), t)
            for a, e0 in zip(alphas, reg_err):
                Gh = solve(F_I2 + h1, a)
                lhs47 = reg.norm_sq_with_T(Gh - solve(F_I2 + h2, a), xi, theta, dxi)
                rhs47 = snorm(h1 - h2) ** 2 / (4.0 * a)
                tot = snorm(Gh - F_J2)
                rows.append({"noise_exponent": k, "repeat": rep, "alpha": a, "lhs_4_7": lhs47, "rhs_4_7": rhs47,
                             "ok_4_7": bool(lhs47 <= rhs47 * (1 + 1e-9)), "total_error": tot,
                             "rhs_4_8": e0 + snorm(h1) / (2.0 * np.sqrt(a)),
                             "ok_4_8": bool(tot <= (e0 + snorm(h1) / (2.0 * np.sqrt(a))) * (1 + 1e-9))})
    out["bounds_all_ok_4_7"] = all(x["ok_4_7"] for x in rows)
    out["bounds_all_ok_4_8"] = all(x["ok_4_8"] for x in rows)
    out["n_bound_checks"] = len(rows)
    out["tightest_ratio_4_7"] = float(max(x["lhs_4_7"] / x["rhs_4_7"] for x in rows))
    out["tightest_ratio_4_8"] = float(max(x["total_error"] / x["rhs_4_8"] for x in rows))

    # Corollary 4.4: alpha_0 = ||h|| / S; random noise and the adversarial narrow-band noise at the worst frequency
    rate = []
    for k in C.EXP3_NOISE_EXPONENTS:
        hn = 10.0 ** -k
        a0 = hn / S
        errs = []
        for _ in range(C.EXP3_NOISE_REPEATS):
            h = tf.tilted_ft(gs.band_limited_noise(t, hn, C.EXP3_NOISE_BAND, C.EXP3_NOISE_WIDTH, rng), t)
            errs.append(snorm(solve(F_I2 + h, a0) - F_J2))
        xi_w = reg.worst_case_frequency(phi_abs, theta, a0)
        hw = tf.tilted_ft(gs.narrow_band_noise(t, hn, xi_w, C.EXP3_NOISE_WIDTH), t)
        err_w = snorm(solve(F_I2 + hw, a0) - F_J2)
        reg0 = snorm(solve(F_I2, a0) - F_J2)
        rate.append({"h_norm": hn, "alpha_0": a0, "error_random_max": max(errs), "error_adversarial": err_w,
                     "regularisation_error": reg0, "bound_sqrt_S_h": float(np.sqrt(S * hn)),
                     "bound_holds": bool(max(max(errs), err_w) <= np.sqrt(S * hn) * (1 + 1e-9)),
                     "reg_error_bound_holds": bool(reg0 <= np.sqrt(a0) * S / 2.0 * (1 + 1e-9)), "worst_xi": xi_w})
    out["rate_rows"] = rate
    lh = np.log([x["h_norm"] for x in rate])
    out["empirical_rate_random"] = float(np.polyfit(lh, np.log([x["error_random_max"] for x in rate]), 1)[0])
    out["empirical_rate_adversarial"] = float(np.polyfit(lh, np.log([x["error_adversarial"] for x in rate]), 1)[0])
    out["empirical_rate_regularisation_error"] = float(np.polyfit(lh, np.log([x["regularisation_error"] for x in rate]), 1)[0])
    out["_rows"] = rows
    return out


def minimiser_check(gt: dict, theta: float, t: np.ndarray, S: float, rng: np.random.Generator) -> dict:
    """J2^(alpha,h) minimises (4.6): objective of the minimiser vs perturbed feasible candidates; C^1 regularity."""
    xi, phi, dxi, r = gt["xi"], gt["phi"], gt["dxi"], gt["resolved"]
    alpha = 1e-6
    h = tf.tilted_ft(gs.band_limited_noise(t, 1e-3, C.EXP3_NOISE_BAND, C.EXP3_NOISE_WIDTH, rng), t)
    F_data = np.where(r, gt["F_I2"] + h, 0.0)
    G = np.where(r, reg.tikhonov_spectrum(F_data, np.where(r, phi, 1.0), xi, theta, alpha), 0.0)
    f_min = reg.tikhonov_objective(G, F_data, phi, xi, theta, alpha, dxi)
    gaps = []
    for _ in range(C.EXP3_FUNCTIONAL_PERTURBATIONS):
        scale = 10.0 ** rng.uniform(-6, -1)
        d = tf.tilted_ft(gs.band_limited_noise(t, scale, (0.0, 30.0), C.EXP3_NOISE_WIDTH, rng), t)
        gaps.append(reg.tikhonov_objective(G + np.where(r, d, 0.0), F_data, phi, xi, theta, alpha, dxi) - f_min)
    # C^1: the derivative's spectrum xi F_theta J2^(alpha,h) must be integrable
    c1 = float(np.sum(np.abs(xi) * np.abs(G)) * dxi / (2.0 * np.pi))
    return {"alpha": alpha, "objective_at_minimiser": f_min, "min_objective_gap_over_candidates": float(min(gaps)),
            "all_candidates_worse": bool(min(gaps) > 0.0), "n_candidates": len(gaps), "int_abs_xi_F_J2_alpha_h": c1,
            "norm_J2_alpha_h": tf.l_theta_norm_spectral(G, dxi), "norm_T_J2_alpha_h": float(np.sqrt(max(reg.norm_sq_with_T(G, xi, theta, dxi) - reg.norm_sq(G, dxi), 0.0)))}


def full_iip(kernel, theta: float, J2, gt: dict, t: np.ndarray, S: float) -> dict:
    """Assemble J = J1 + J2, check (6.6), regularity (6.8), monotonicity and E[U(J(V'(x)Z))] = V(x)."""
    xi, phi, dxi = gt["xi"], gt["phi"], gt["dxi"]
    r = gt["resolved"]
    m = C.EXP3_M
    I2 = lambda y: apply_K(kernel, J2, y, C.QUAD_NODES)
    I = lambda y: power_mixture(y, m) + I2(y)
    y = np.exp(np.linspace(-C.Y_RESIDUAL_LOG_RANGE, C.Y_RESIDUAL_LOG_RANGE, C.Y_RESIDUAL_POINTS))
    J = lambda y: J1(y, m, kernel) + J2(y)
    res = apply_K(kernel, J, y, C.QUAD_NODES) - I(y)
    J1_weights = {str(g): float(np.exp(kernel.lam ** 2 * (g - 1.0) / (2.0 * g ** 2))) for g in m}
    J1_formula = lambda yy: sum(w * np.exp(kernel.lam ** 2 * (g - 1.0) / (2.0 * g ** 2)) * yy ** (-1.0 / g) for g, w in m.items())
    t2 = conditions.tau_2(gt["F_I2"][r], phi[r], xi[r], theta, dxi)
    t1 = tau_1(theta, m, kernel)
    out = {"max_abs_residual_6_6": float(np.max(np.abs(res))), "max_rel_residual_6_6": float(np.max(np.abs(res) / I(y))),
           "J1_max_rel_diff_vs_BS_formula": float(np.max(np.abs(J1(y, m, kernel) - J1_formula(y)) / J1_formula(y))),
           "J1_weights": J1_weights, "tau_2": t2, "tau_1": t1, "regularity_6_8_holds": bool(t2 < t1)}
    out["E_abs_log_Z"] = float(np.sum(kernel.prob_weights(C.QUAD_NODES)[1] * np.abs(np.log(kernel.prob_weights(C.QUAD_NODES)[0]))))
    mono = monotonicity_report(J, n=200001)
    out.update({"J_strictly_decreasing": mono["strictly_decreasing"], "J_left_end": mono["value_at_left_end"],
                "J_right_end": mono["value_at_right_end"]})
    util = check_inverse_marginal_utility(J, I, kernel, C.UTILITY_X_POINTS, C.VALUE_AT_ONE)
    out["utility_exact_J2_max_abs_err"] = util["max_abs_err"]

    # regularised J2 from data containing only the discretisation error (alpha small, h = 0)
    G = np.where(r, reg.tikhonov_spectrum(gt["F_I2"], np.where(r, phi, 1.0), xi, theta, 1e-12), 0.0)
    J2_reg_tilde = reg.to_tilted_samples(G, t)
    J2_reg = lambda yy: np.interp(np.log(yy), t, np.exp(-theta * t) * J2_reg_tilde, left=0.0, right=0.0)
    Jr = lambda yy: J1(yy, m, kernel) + J2_reg(yy)
    util_r = check_inverse_marginal_utility(Jr, I, kernel, C.UTILITY_X_POINTS, C.VALUE_AT_ONE)
    out["utility_regularised_J2_max_abs_err"] = util_r["max_abs_err"]
    out["regularised_J2_max_rel_err_on_grid"] = float(np.max(np.abs(J2_reg(y[500:3500]) - J2(y[500:3500])) / np.max(np.abs(J2(y)))))
    out["utility_rows_exact"] = util["rows"]
    return out


def make_figure(res: dict, gt: dict, theta: float) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    xi = np.linspace(0.0, 15.0, 600)
    for lam in C.EXP3_LAMBDAS:
        axes[0].semilogy(xi, np.abs(phi_theta(BlackScholesKernel(lam), theta, xi)), label=f"lambda={lam}")
    axes[0].set(title="|phi_theta(xi)| decays: instability", xlabel="xi", ylabel="|phi|"); axes[0].legend()
    reg_s = res["regularisation"]
    axes[1].loglog(reg_s["alpha"], reg_s["regularisation_error"], "o-", label="||J2^(a,0) - J2||")
    axes[1].loglog(reg_s["alpha"], reg_s["bound_sqrt_alpha_S_over_2"], "k--", label="sqrt(alpha) S / 2")
    axes[1].set(title="Regularisation error", xlabel="alpha"); axes[1].legend()
    rr = reg_s["rate_rows"]
    hh = [x["h_norm"] for x in rr]
    axes[2].loglog(hh, [x["error_random_max"] for x in rr], "o-", label="random noise")
    axes[2].loglog(hh, [x["error_adversarial"] for x in rr], "s-", label="adversarial noise")
    axes[2].loglog(hh, [x["bound_sqrt_S_h"] for x in rr], "k--", label="sqrt(S ||h||)")
    axes[2].set(title="Rate at alpha_0 = ||h||/S (Cor. 4.4)", xlabel="||h||_{L_theta}", ylabel="error"); axes[2].legend()
    reporting.save_figure("exp3_black_scholes", fig)


def run_lambda(lam: float, theta: float, full: bool) -> dict:
    rng = np.random.default_rng(C.RANDOM_SEED)
    kernel = BlackScholesKernel(lam)
    t, _ = tf.make_grid(C.GRID_HALF_WIDTH, C.GRID_POINTS)
    J2 = gs.ground_truth_J2(theta, C.EXP3_J2_AMPLITUDE, C.EXP3_J2_VARIANCE, C.EXP3_J2_MODULATION)
    gt = ground_truth.build(kernel, theta, J2, t)
    S = ground_truth.source_constant(gt, theta)
    res = {"lambda": lam, "theta": theta, "S": S,
           "norm_J2_L_theta": tf.l_theta_norm_spectral(gt["F_J2"], gt["dxi"]),
           "norm_I2_L_theta": tf.l_theta_norm_spectral(gt["F_I2"], gt["dxi"]),
           "picard_integral_6_7": float(np.sum(np.abs(gt["F_J2"][gt["resolved"]]) ** 2) * gt["dxi"]),
           "moment_function": moment_function_check(kernel, theta, rng), "forward_operator": forward_check(kernel, theta, J2, gt, t),
           "inf_abs_phi_on_grid": float(np.min(np.abs(gt["phi"])))}
    res["instability"] = instability_demo(gt, theta, t, rng)
    res["no_solution"] = no_solution_demo(kernel, theta, gt)
    res["regularisation"] = regularisation_study(gt, theta, t, S, rng, lambda x: np.abs(phi_theta(kernel, theta, x)))
    res["minimiser"] = minimiser_check(gt, theta, t, S, rng)
    res["full_iip"] = full_iip(kernel, theta, J2, gt, t, S)
    return res


def main() -> None:
    start = time.time()
    theta = C.EXP3_THETA
    runs = {}
    for lam in C.EXP3_LAMBDAS:
        runs[lam] = run_lambda(lam, theta, True)
        print(f"lambda={lam}: S={runs[lam]['S']:.3g} bounds 4.7/4.8 {runs[lam]['regularisation']['bounds_all_ok_4_7']}/"
              f"{runs[lam]['regularisation']['bounds_all_ok_4_8']} rate(random/adv)="
              f"{runs[lam]['regularisation']['empirical_rate_random']:.2f}/{runs[lam]['regularisation']['empirical_rate_adversarial']:.2f}"
              f" ({time.time() - start:.0f}s)")
    main_run = runs[C.EXP3_LAMBDA]
    rows_main = main_run["regularisation"].pop("_rows")
    for lam, r in runs.items():
        if lam != C.EXP3_LAMBDA:
            r["regularisation"].pop("_rows")
    reporting.save_table("exp3_regularisation_bounds_lambda_main", rows_main)
    reporting.save_table("exp3_rate_study", [{"lambda": lam, **x} for lam, r in runs.items() for x in r["regularisation"]["rate_rows"]])
    reporting.save_table("exp3_instability", [{"lambda": lam, **x} for lam, r in runs.items() for x in r["instability"]["narrow_band"]])
    reporting.save_json("exp3_summary", {"theta": theta, "runs": {str(k): v for k, v in runs.items()}, "runtime_seconds": time.time() - start})
    make_figure(main_run, None, theta)


if __name__ == "__main__":
    main()
