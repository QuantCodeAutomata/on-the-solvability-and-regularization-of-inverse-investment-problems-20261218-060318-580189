"""Experiment 4: solvability, regularity and stability dichotomy for a general pricing kernel with a density.

Z = exp(Y)/E[exp(Y)] with Y ~ Gamma(shape, scale) (not infinitely divisible log Z, not Gaussian).
Run from the repository root:  python -m exp.exp4
"""
import time

import matplotlib.pyplot as plt
import numpy as np
from scipy import interpolate

from data import generate_synthetic as gs
from src import config as C
from src import conditions, reporting
from src import tilted_fourier as tf
from src.inverse_marginal import (J1, T_J1, check_inverse_marginal_utility, marginal_value, monotonicity_report, power_mixture, tau_1)
from src.kernels import GammaExpKernel, apply_K, phi_theta

T_EVAL = np.linspace(-15.0, 15.0, 3001)  # log-y points where recovered functions are compared (not specified)
XI_CUT = 150.0  # frequencies above this are not used for inversion (phi_theta is below 1e-5 there; not specified)


def kernel_moment_check(kernel: GammaExpKernel, theta: float, t: np.ndarray, rng: np.random.Generator) -> dict:
    """phi_theta (4.3) three ways: closed-form MGF, FFT of e^((2-theta)s) f(e^s), and Monte Carlo."""
    dt = t[1] - t[0]
    xi = tf.freq_grid(len(t), dt)
    s_density = kernel.pdf_log_z(t)  # density of S = log Z
    phi_closed = phi_theta(kernel, theta, xi)
    # FT of e^((2-theta)s) f(e^s) = e^((1-theta)s) g(s) (g = density of S); phi_theta uses e^(+i xi s), so the conjugate
    phi_fft = np.conj(tf.tilted_ft(np.exp((1.0 - theta) * t) * s_density, t))
    sel = np.abs(xi) <= XI_CUT
    samples = np.exp(rng.gamma(kernel.shape, kernel.scale, C.EXP4_MC_SAMPLES) - kernel.log_mgf_shift())
    probe = np.array([0.0, 1.0, 2.0, 5.0])
    mc = np.array([np.mean(samples ** (1.0 - theta + 1j * x)) for x in probe])
    z, pi = kernel.prob_weights(C.QUAD_NODES)
    return {
        "E_Z": float(kernel.moment(1.0)), "E_Z_quadrature": float(np.sum(pi * z)),
        "max_abs_err_fft_vs_closed_form_|xi|<=150": float(np.max(np.abs(phi_fft[sel] - phi_closed[sel]))),
        "max_abs_err_monte_carlo": float(np.max(np.abs(mc - phi_theta(kernel, theta, probe)))),
        "abs_phi_at_xi": {str(x): float(np.abs(phi_theta(kernel, theta, x))) for x in (0.0, 1.0, 10.0, 100.0, 1000.0, 10000.0)},
        "inf_abs_phi_on_grid": float(np.min(np.abs(phi_closed))),
        "abs_phi_times_xi_cubed_at_1000": float(np.abs(phi_theta(kernel, theta, 1000.0)) * 1000.0 ** kernel.shape),
        "E_abs_log_Z": float(np.sum(pi * np.abs(np.log(z)))),
    }


def physical_data(kernel: GammaExpKernel, theta: float, J2, t: np.ndarray) -> dict:
    """I2 = K J2 evaluated by quadrature in y-space, then its tilted spectrum (independent of phi_theta)."""
    y = np.exp(t)
    I2 = apply_K(kernel, J2, y, C.QUAD_NODES)
    F_I2 = tf.tilted_ft(np.exp(theta * t) * I2, t)
    xi = tf.freq_grid(len(t), t[1] - t[0])
    return {"I2": I2, "F_I2": F_I2, "xi": xi, "dxi": tf.freq_spacing(t), "phi": phi_theta(kernel, theta, xi)}


def invert(F_I2: np.ndarray, phi: np.ndarray, xi: np.ndarray, t: np.ndarray, cutoff: float) -> np.ndarray:
    """Inversion formula (4.2): tilted samples of J2 from F_theta J2 = F_theta I2 / phi_theta (|xi| <= cutoff)."""
    G = np.where(np.abs(xi) <= cutoff, F_I2 / phi, 0.0)
    return np.real(tf.inverse_tilted_ft(G, t))


def interp_tilted(t: np.ndarray, g_tilde: np.ndarray, theta: float):
    """Callable y -> J2(y) from tilted samples (cubic spline in t, zero outside the grid)."""
    spline = interpolate.CubicSpline(t, g_tilde)

    def J2(y):
        s = np.log(np.asarray(y, dtype=float))
        inside = (s >= t[0]) & (s <= t[-1])
        return np.where(inside, spline(np.clip(s, t[0], t[-1])) * np.exp(-theta * s), 0.0)

    return J2


def solve_and_verify(kernel: GammaExpKernel, theta: float, m: dict, J2_true, t: np.ndarray, rng: np.random.Generator) -> dict:
    """Steps 3-6: Picard integral, inversion (4.2), residual E[Z J(yZ)] = I(y) (quadrature and Monte Carlo)."""
    d = physical_data(kernel, theta, J2_true, t)
    sel = np.abs(d["xi"]) <= XI_CUT
    picard_scan = {str(c): conditions.picard_integral(np.where(np.abs(d["xi"]) <= c, d["F_I2"], 0.0), d["phi"], d["dxi"])
                   for c in (10.0, 25.0, 50.0, 100.0, XI_CUT)}
    g_tilde = invert(d["F_I2"], d["phi"], d["xi"], t, XI_CUT)
    J2_rec = interp_tilted(t, g_tilde, theta)
    y = np.exp(T_EVAL)
    j2_true, j2_rec = J2_true(y), J2_rec(y)
    scale_ref = float(np.max(np.abs(j2_true)))
    I = lambda yy: power_mixture(yy, m) + apply_K(kernel, J2_true, np.asarray(yy, dtype=float), C.QUAD_NODES)
    J = lambda yy: J1(yy, m, kernel) + J2_rec(yy)
    y_probe = np.exp(np.linspace(-6.0, 6.0, 9))
    samples = np.exp(rng.gamma(kernel.shape, kernel.scale, C.EXP4_MC_SAMPLES) - kernel.log_mgf_shift())
    terms = [samples * J(yy * samples) for yy in y_probe]
    mc = np.array([np.mean(v) for v in terms])
    mc_se = np.array([np.std(v) / np.sqrt(len(v)) for v in terms])
    quad = apply_K(kernel, J, y_probe, C.QUAD_NODES)
    target = I(y_probe)
    resid_grid = apply_K(kernel, J, y, C.QUAD_NODES) - I(y)
    return {
        "picard_integral_by_cutoff": picard_scan, "norm_I2_L_theta": tf.l_theta_norm(np.exp(theta * t) * d["I2"], t[1] - t[0]),
        "max_abs_err_J2_recovered": float(np.max(np.abs(j2_true - j2_rec))), "max_abs_J2": scale_ref,
        "max_rel_residual_quadrature_grid": float(np.max(np.abs(resid_grid) / I(y))),
        "max_rel_residual_quadrature_probe": float(np.max(np.abs(quad - target) / target)),
        "max_rel_residual_monte_carlo": float(np.max(np.abs(mc - target) / target)),
        "monte_carlo_standard_error_rel": float(np.max(mc_se / target)),
        "I": I, "J": J, "data": d, "g_tilde": g_tilde, "J2_rec": J2_rec,
    }


def uniqueness_check(kernel: GammaExpKernel, theta: float, J2_true) -> list[dict]:
    """Step 6: the solution of (IE') recovered on different grid sizes and half-widths is the same function."""
    rows, reference = [], None
    y = np.exp(T_EVAL)
    for n in C.EXP4_GRID_SIZES:
        for pad in C.EXP4_PADDINGS:
            t, _ = tf.make_grid(C.GRID_HALF_WIDTH * pad, n)
            d = physical_data(kernel, theta, J2_true, t)
            cutoff = min(XI_CUT, 0.9 * np.max(np.abs(d["xi"])))
            vals = interp_tilted(t, invert(d["F_I2"], d["phi"], d["xi"], t, cutoff), theta)(y)
            reference = vals if reference is None else reference
            rows.append({"grid_points": n, "half_width": C.GRID_HALF_WIDTH * pad, "dt": float(t[1] - t[0]), "xi_cutoff": float(cutoff),
                         "max_abs_err_vs_true_J2": float(np.max(np.abs(vals - J2_true(y)))),
                         "max_abs_diff_vs_first_grid": float(np.max(np.abs(vals - reference)))})
    return rows


def picard_violation(kernel: GammaExpKernel, theta: float, t: np.ndarray) -> dict:
    """Step 7: F I2' = c phi (1+xi^2)^(-1/4) lies in L2 but F I2'/phi does not; candidate norms diverge."""
    xi, dxi = tf.freq_grid(len(t), t[1] - t[0]), tf.freq_spacing(t)
    phi = phi_theta(kernel, theta, xi)
    F_bad = C.EXP4_BAD_AMPLITUDE * phi * (1.0 + xi ** 2) ** (-0.25)
    g_tilde = tf.inverse_tilted_ft(F_bad, t)
    rows = []
    for c in C.EXP4_BAD_CUTOFFS:
        keep = np.abs(xi) <= c
        rows.append({"cutoff": c, "picard_integral": conditions.picard_integral(np.where(keep, F_bad, 0.0), phi, dxi),
                     "norm_candidate_J2": tf.l_theta_norm_spectral(np.where(keep, F_bad / phi, 0.0), dxi),
                     "residual_norm_after_cutoff": tf.l_theta_norm_spectral(np.where(keep, 0.0, F_bad), dxi)})
    slope = np.polyfit(np.log([r["cutoff"] for r in rows]), [r["picard_integral"] for r in rows], 1)[0]
    return {"norm_I2_prime_L_theta": tf.l_theta_norm_spectral(F_bad, dxi), "imag_over_real_I2_prime": float(np.max(np.abs(g_tilde.imag)) / np.max(np.abs(g_tilde.real))),
            "picard_integral_log_slope": float(slope), "predicted_slope_2c2": 2.0 * C.EXP4_BAD_AMPLITUDE ** 2,
            "norm_I2_prime_tail_decay": rows[-1]["residual_norm_after_cutoff"] / rows[0]["residual_norm_after_cutoff"], "rows": rows}


def regularity_check(kernel: GammaExpKernel, theta: float, m: dict, sol: dict, t: np.ndarray) -> dict:
    """Step 8: tau_1, tau_2 of (3.2), strict monotonicity TJ > 0 and the bounds (3.3); then scaled-up data with tau_2 > tau_1."""
    d, g_tilde = sol["data"], sol["g_tilde"]
    cut = np.abs(d["xi"]) <= XI_CUT
    F_I2, phi, xi, dxi = np.where(cut, d["F_I2"], 0.0), d["phi"], d["xi"], d["dxi"]
    t1, t2 = tau_1(theta, m, kernel), conditions.tau_2(F_I2, phi, xi, theta, dxi)
    sel = np.abs(t) <= 30.0
    TJ2_tilde = tf.apply_T_tilted(g_tilde, t, theta)[sel]  # y^theta T J2(y)
    ts = t[sel]
    TJ1 = T_J1(np.exp(ts), m, kernel)
    TJ = TJ1 + np.exp(-theta * ts) * TJ2_tilde
    out = {"tau_1": t1, "tau_2": t2, "tau_2_below_tau_1": bool(t2 < t1), "min_TJ_over_TJ1": float(np.min(TJ / TJ1)), "min_TJ": float(TJ.min()), "TJ_positive_everywhere": bool(np.all(TJ > 0)),
           "max_abs_TJ_minus_TJ1_times_y_theta": float(np.max(np.abs(TJ - TJ1) * np.exp(theta * ts))),
           "bound_3_3_first_holds": bool(np.max(np.abs(TJ - TJ1) * np.exp(theta * ts)) <= t2),
           "bound_3_3_second_max_ratio": float(np.max(np.abs(TJ - TJ1) / TJ1) / (t2 / t1)), "scaled_rows": []}
    for k in C.EXP4_SCALE_UP:
        TJk = TJ1 + k * (TJ - TJ1)
        J_k = lambda y, k=k: J1(y, m, kernel) + k * sol["J2_rec"](y)
        I_k = lambda y, k=k: power_mixture(y, m) + k * apply_K(kernel, sol["J2_rec"], np.asarray(y, dtype=float), C.QUAD_NODES)
        out["scaled_rows"].append({"scale": k, "tau_2": k * t2, "tau_2_below_tau_1": bool(k * t2 < t1), "min_TJ_over_TJ1": float(np.min(TJk / TJ1)),
                                   "J_strictly_decreasing": bool(monotonicity_report(J_k, -15.0, 15.0, 6001)["strictly_decreasing"]),
                                   "I_strictly_decreasing": bool(monotonicity_report(I_k, -15.0, 15.0, 6001)["strictly_decreasing"])})
    return out


def forward_identity_check(kernel: GammaExpKernel, theta: float, t: np.ndarray) -> list[dict]:
    """Step 9: F_theta(Kg) = phi_theta F_theta g and ||Kg|| <= E[Z^(1-theta)] ||g|| for test functions g in L_theta."""
    xi, dxi = tf.freq_grid(len(t), t[1] - t[0]), tf.freq_spacing(t)
    phi, bound = phi_theta(kernel, theta, xi), float(kernel.moment(1.0 - theta))
    rows = []
    for c, w in [(centre, width) for centre in C.EXP4_FORWARD_TEST_SHIFTS for width in (0.5, 2.0)]:
        g = lambda y, c=c, w=w: np.asarray(y) ** (-theta) * np.exp(-(np.log(y) - c) ** 2 / (2 * w ** 2)) * (1.0 + 0.3 * np.cos(2.0 * np.log(y)))
        Kg = apply_K(kernel, g, np.exp(t), C.QUAD_NODES)
        F_g, F_Kg = tf.tilted_ft(np.exp(theta * t) * g(np.exp(t)), t), tf.tilted_ft(np.exp(theta * t) * Kg, t)
        n_g, n_Kg = tf.l_theta_norm_spectral(F_g, dxi), tf.l_theta_norm_spectral(F_Kg, dxi)
        rows.append({"centre": c, "width": w, "max_abs_err_spectrum": float(np.max(np.abs(F_Kg - phi * F_g))),
                     "max_abs_F_g": float(np.max(np.abs(F_g))), "norm_g": n_g, "norm_Kg": n_Kg, "ratio": n_Kg / n_g,
                     "bound_E_Z_1_minus_theta": bound, "bound_holds": bool(n_Kg <= bound * n_g * (1 + 1e-12))})
    return rows


def iip_check(kernel: GammaExpKernel, m: dict, sol: dict) -> dict:
    """Step 10: monotonicity of I and J, budget E[Z X*] = x and E[U(J(V'(x)Z))] = V(x) with the recovered J."""
    I, J = sol["I"], sol["J"]
    res = check_inverse_marginal_utility(J, I, kernel, C.UTILITY_X_POINTS, C.VALUE_AT_ONE)
    z, pi = kernel.prob_weights(C.QUAD_NODES)
    budget = [float(np.sum(pi * z * J(float(marginal_value(I, x)[0]) * z))) for x in C.UTILITY_X_POINTS]  # E[Z X*] = x
    return {"utility_rows": res["rows"], "budget_E_Z_Xstar": budget, "max_abs_budget_err": max(abs(b - x) for b, x in zip(budget, C.UTILITY_X_POINTS)), "max_abs_err_utility": res["max_abs_err"], "I_monotone": monotonicity_report(I, -20.0, 20.0, 8001),
            "J_monotone": monotonicity_report(J, -20.0, 20.0, 8001)}


def make_figure(kernel, t, sol, bad, rows_unique, theta) -> None:
    """Diagnostics: |phi_theta|, recovered J2, Picard divergence, residual of (IE')."""
    fig, ax = plt.subplots(2, 2, figsize=(11, 8))
    xi = np.linspace(0.0, 2000.0, 4001)
    ax[0, 0].loglog(xi[1:], np.abs(phi_theta(kernel, theta, xi[1:])))
    ax[0, 0].set(title="|phi_theta(xi)| decays to 0 (Riemann-Lebesgue)", xlabel="xi", ylabel="|phi_theta|")
    y = np.exp(T_EVAL)
    ax[0, 1].plot(T_EVAL, sol["J2_rec"](y) * y ** theta, label="recovered via (4.2)")
    ax[0, 1].plot(T_EVAL, sol["J2_true"](y) * y ** theta, "--", label="ground truth")
    ax[0, 1].set(title="J2 (tilted representation)", xlabel="log y", ylabel="y^theta J2(y)")
    ax[0, 1].legend()
    cut = [r["cutoff"] for r in bad["rows"]]
    ax[1, 0].semilogx(cut, [r["norm_candidate_J2"] for r in bad["rows"]], "o-", label="||J2' candidate||")
    ax[1, 0].semilogx(cut, [r["residual_norm_after_cutoff"] * 100 for r in bad["rows"]], "s-", label="100 x data tail")
    ax[1, 0].set(title="Picard violation: candidate norm diverges", xlabel="frequency cut-off", ylabel="L_theta norm")
    ax[1, 0].legend()
    res = apply_K(kernel, sol["J"], y, C.QUAD_NODES) - sol["I"](y)
    ax[1, 1].plot(T_EVAL, res / sol["I"](y))
    ax[1, 1].set(title="relative residual E[Z J(yZ)] / I(y) - 1", xlabel="log y", ylabel="relative residual")
    fig.tight_layout()
    reporting.save_figure("exp4_general_kernel", fig)


def main() -> None:
    start = time.time()
    rng = np.random.default_rng(C.RANDOM_SEED)
    theta, m = C.EXP4_THETA, C.EXP4_M
    kernel = GammaExpKernel(C.EXP4_GAMMA_SHAPE, C.EXP4_GAMMA_SCALE)
    t, _ = tf.make_grid(C.GRID_HALF_WIDTH, C.GRID_POINTS)
    assert float(kernel.moment(1.0 - theta)) < np.inf and 1.0 - 1.0 / min(m) < 1.0 / kernel.scale
    J2_true = gs.ground_truth_J2(theta, C.EXP4_J2_AMPLITUDE, C.EXP4_J2_VARIANCE, C.EXP4_J2_MODULATION)
    moments = kernel_moment_check(kernel, theta, t, rng)
    sol = solve_and_verify(kernel, theta, m, J2_true, t, rng)
    sol["J2_true"] = J2_true
    unique = uniqueness_check(kernel, theta, J2_true)
    bad = picard_violation(kernel, theta, t)
    regularity = regularity_check(kernel, theta, m, sol, t)
    forward = forward_identity_check(kernel, theta, t)
    iip = iip_check(kernel, m, sol)
    public = {k: v for k, v in sol.items() if k not in ("I", "J", "data", "g_tilde", "J2_rec", "J2_true")}
    reporting.save_table("exp4_uniqueness", unique)
    reporting.save_table("exp4_picard_violation", bad["rows"])
    reporting.save_table("exp4_regularity_scaled", regularity["scaled_rows"])
    reporting.save_table("exp4_forward_identity", forward)
    make_figure(kernel, t, sol, bad, unique, theta)
    reporting.save_json("exp4_summary", {"kernel": {"family": "Z = exp(Y)/E exp(Y), Y ~ Gamma(shape, scale)", "shape": kernel.shape, "scale": kernel.scale},
                                         "theta": theta, "m": {str(k): v for k, v in m.items()}, "moments": moments, "solution": public,
                                         "uniqueness": unique, "picard_violation": {k: v for k, v in bad.items() if k != "rows"}, "regularity": regularity, "forward_identity": forward,
                                         "iip": iip, "runtime_seconds": time.time() - start})
    print(f"exp4 done in {time.time() - start:.0f}s; max rel residual {public['max_rel_residual_quadrature_grid']:.1e}, "
          f"tau_2/tau_1 = {regularity['tau_2'] / regularity['tau_1']:.3f}, utility err {iip['max_abs_err_utility']:.1e}")


if __name__ == "__main__":
    main()
