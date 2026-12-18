# Results: On the solvability and regularization of inverse investment problems

Paper: Bahman Angoshtari and Thaleia Zariphopoulou, *On the solvability and regularization of inverse investment
problems*, arXiv:2612.27535 (q-fin.MF), December 2026.

The paper reports no numerical tables; its quantitative statements are exact identities, inequalities and closed
forms (Lemma 6.1, Example 5.1, Prop. 4.2, 4.3, Cor. 4.4, Lemma 6.3). Each is checked numerically on the settings in
`src/config.py`. Verdict "reproduced" means the statement holds on the tested instance within the stated numerical
tolerance (identities at about 1e-12 relative or better, inequalities with the bound respected). All numbers below come
from the files saved by the final run in `results/`. Data: none (analytic/synthetic inputs only); runtime of each
experiment is below 25 s.

## Numerical Solution of the Inverse Investment Problem in the Single-Period Binomial Model (exp_1)

Files: `exp1_summary.json`, `exp1_stability.csv`, `exp1_binomial.png`. Setup: `p=0.5`, `q=0.75` (`z_u=3/2`, `z_d=1/2`,
`theta_0=1`), `m = delta_{0.8} + 0.6 delta_{2.5}`, `I2` a Gaussian-envelope perturbation of amplitude 0.01,
`theta in {0.7, 1.2}` (one on each side of `theta_0`).

| Statement (paper) | Result | Verdict |
|---|---|---|
| `|phi_theta(xi)| >= |a_theta - b_theta|` (6.4) | min over the xi-grid equals the gap: 0.1585 (theta=0.7), 0.1133 (theta=1.2) | reproduced |
| Branch of (6.5): `a_theta > b_theta` up, `<` down | theta=0.7 up (a=0.5647, b=0.4061); theta=1.2 down (a=0.4611, b=0.5743) | reproduced |
| Regularity (6.3) | lhs/rhs = 0.0161/0.1311 and 0.0686/0.1543 | reproduced |
| `J` from (2.6) + (6.5) solves `qJ(z_u y)+(1-q)J(z_d y)=I(y)` | max relative residual 4.8e-16 (56 series terms) | reproduced |
| `J` strictly decreasing, `J(0+)=inf`, `J(inf)=0` | decreasing on the grid; J = 6.9e10 at the left end, 2.1e-4 at the right end of the grid | reproduced |
| Stability (4.4): `||J2^h - J2|| <= ||h|| / |a_theta - b_theta|` | max ratio 2.03 (random h), 5.95 / 7.92 (worst-frequency h) vs. constants 6.31 / 8.83 (94% and 90% of the bound); holds in all 24 cases | reproduced |
| `E[U(J(V'(x)Z))] = V(x)` with `U` from the binomial (3.4) | max abs error 4.4e-16 at x in {0.5, 1, 2, 5} | reproduced |

## Tilt-Dependence of Solutions in the Binomial Model: Example 5.1 (exp_2)

Files: `exp2_summary.json`, `exp2_eps_scan.csv`, `exp2_series_vs_closed_form.csv`, `exp2_example_5_1.png`.
Setup as in Example 5.1 with `eps = 0.3`, `theta' = 3/4`, `theta'' = 3/2`, `m = delta_{1/2} + delta_2`.

| Statement (paper) | Result | Verdict |
|---|---|---|
| `theta' < theta_0 = 1 < theta''`; (5.1) fails | `theta_0 = 1.0` exactly; `|phi_{theta_0}|` at `xi = pi/log(z_d/z_u)` is 3.0e-16 (1.0 at xi=0) | reproduced |
| `J1(y) = (3/4) y^-2 + (sqrt6 - sqrt2) y^-1/2` | weights 0.75 and 1.035276180410083 (= sqrt6 - sqrt2); max abs diff of J1 vs. stated form 1.8e-12 | reproduced |
| Conditions of Thm 3.2 for both thetas | `||I2||_{L_theta}` = 0.0589 / 0.0514; Picard integral 0.628 / 0.141; `tau_2/tau_1` = 0.642 / 0.173 (< 1); `E|log Z|` finite | reproduced |
| `I` is an inverse marginal for `eps <= 0.3` | `I` strictly decreasing, 2.4e17 to 4.5e-5 across the grid; also decreasing for all scanned eps up to 1.0 | reproduced |
| Closed forms `J^{theta'}`, `J^{theta''}` solve (IE') | max relative residual 5.1e-16 and 5.6e-16; both strictly decreasing | reproduced |
| `J^{theta'} - J^{theta''} = eps D` | max scaled difference 1.1e-7 (limited by the magnitude of the values) | reproduced |
| `D` solves `E[Z D(yZ)] = 0` | max relative value 5.4e-15 | reproduced |
| Series (6.5) at tilts on each side recovers the closed forms | thetas 0.5, 0.6, 0.75, 0.9 (up) and 1.1, 1.3, 1.5, 1.9 (down): max abs diff 2.8e-14 (up), 9.1e-13 (down) | reproduced |
| Same side of `theta_0` gives same solution (Prop. 5.2 with `C=0`) | the six extra tilts reproduce `J^{theta'}` or `J^{theta''}` (row above) | reproduced |
| `eps <= 0.3` suffices | `J^{theta'}` is decreasing for eps up to 0.4 and fails at 0.6 and 1.0 (`tau_2/tau_1` = 0.86, 1.28, 2.14); `J^{theta''}` decreasing for all scanned eps | reproduced |

## Instability and Tikhonov Regularization in the Black-Scholes Model (exp_3)

Files: `exp3_summary.json`, `exp3_instability.csv`, `exp3_rate_study.csv`, `exp3_regularisation_bounds_lambda_main.csv`,
`exp3_black_scholes.png`. Setup: `lambda in {0.3, 0.5, 1.0}` (main run 0.5), `theta = 1`, `m = delta_{1/2} + delta_2`, ground-truth
`J2(y) = 0.01 y^-theta exp(-(log y)^2/4) (1 + 0.5 sin log y)`, `I2 = K J2` by (6.6); `alpha` from 1e-10 to 1; noise levels
`||h|| = 10^-k`, k = 2..8.

| Statement (paper) | Result | Verdict |
|---|---|---|
| (6.9): `|phi_theta| = E[Z^{1-theta}] exp(-lambda^2 xi^2/2)` | log-modulus matches formula to 7e-15; quadrature vs. formula relative error <= 4e-13; Monte Carlo (2e6 draws) abs error <= 5.6e-4 | reproduced |
| `inf |phi_theta| = 0` (unstable) | e.g. lambda=1: 1.1e-2 at xi=3, 1.5e-8 at xi=6, 1.4e-49 at xi=15 | reproduced |
| Forward identity `F_theta(I2) = phi_theta F_theta(J2)` and (6.6) | max spectral difference <= 6.1e-15; relative L_theta difference <= 5.4e-14 | reproduced |
| Unregularised inversion (4.2) is unstable | error/`||h||` for narrow-band noise grows with xi0 (lambda=1, `||h||`=0.01: 15.5 at xi0=2, 4.6e4 at xi0=4, 2.8e10 at xi0=6) and tracks `1/|phi(xi0)|`; random band noise gives error/`||h||` of order 1e42-1e58 | reproduced |
| Some perturbed data have no solution in `L_theta` | Picard integral and candidate `||J2'||` grow with the frequency cut-off (lambda=1: 205 at cut-off 5, 1.3e17 at 10, 1.9e43 at 15) | reproduced |
| Bound (4.7), stability of `J2^{(alpha,h)}` | holds in all 385 checks per lambda; largest ratio lhs/rhs 0.130, 0.116, 0.090 for lambda 0.3, 0.5, 1.0 | reproduced |
| Bound (4.8) | holds in all checks per lambda (largest ratio 1.0, attained when the data error is zero) | reproduced |
| Regularisation error nondecreasing in alpha, `<= sqrt(alpha) S/2`, to 0 as alpha to 0 | holds for all lambda; error at alpha=1e-10 is 4.4e-12 (0.3), 5.5e-12 (0.5), 1.2e-8 (1.0) | reproduced |
| Cor. 4.4: `||J2^{(alpha_0,h)} - J2|| <= sqrt(S ||h||)`, `alpha_0 = ||h||/S` | holds for all h-norms and lambdas, for random and adversarial (worst-frequency) h; e.g. lambda=0.5, `||h||`=0.01: error 0.0090 vs. bound 0.0166; S = 0.0262, 0.0276, 0.0548 | reproduced |
| Empirical rate in `||h||` ("approaches 1/2" is the guaranteed worst case) | fitted exponents (random / adversarial): 0.80 / 0.66 (0.3), 0.79 / 0.64 (0.5), 0.57 / 0.53 (1.0); all at least 1/2 | reproduced (bound respected; the exponent 1/2 is an upper limit on convergence speed in general, and the instances here converge faster) |
| `J2^{(alpha,h)}` minimises the Tikhonov functional (4.6) | all 20 perturbed candidates have strictly larger objective (min gap 1.7e-13 at objective 7.2e-7, lambda=0.3) | reproduced |
| Full IIP: (6.8), `J = J1 + J2` solves (6.6), `J1` matches the Black-Scholes form, utility via (3.4) | `tau_2`=0.0153 < `tau_1` = 1.47 / 1.41 / 1.17; residual of (6.6) 1.3e-15 / 3.1e-15 / 7.2e-15 (relative); `J1` relative difference <= 3.7e-16; J strictly decreasing; `E[U(J(V'(x)Z))] = V(x)` with exact J2 to 7e-14 / 4.8e-12 / 6.3e-8 and with the regularised J2 to 1.6e-8 / 1.3e-8 / 6.1e-8 | reproduced |

## General Pricing Kernel with a Density (exp_4)

Files: `exp4_summary.json`, `exp4_uniqueness.csv`, `exp4_picard_violation.csv`, `exp4_regularity_scaled.csv`,
`exp4_forward_identity.csv`, `exp4_general_kernel.png`. Kernel: `Z = exp(Y)/E exp(Y)`, `Y ~ Gamma(3, 0.4)`, `theta = 1`,
`m = delta_{1/2} + delta_2`, ground truth `J2` with `I2 = K J2`.

| Statement (paper) | Result | Verdict |
|---|---|---|
| `phi_theta` from the FFT of `e^{(2-theta)s} f(e^s)` and `phi_theta(xi) to 0` (Riemann-Lebesgue) | FFT vs. closed form 1.7e-8 (|xi| <= 150); Monte Carlo 1.1e-3; `|phi|` = 0.80, 0.014, 1.6e-5, 1.6e-8, 1.6e-11 at xi = 1, 10, 100, 1e3, 1e4 (decay like `|xi|^-3`, the shape-3 gamma) | reproduced |
| Existence under the Picard condition; `J = J1 + J2` solves `E[Z J(yZ)] = I(y)` | Picard integral 0.00698 (stable in the cut-off); recovered `J2` error 5.5e-8; relative residual 3.2e-14 (quadrature), 6.3e-5 (Monte Carlo, standard error 2.7e-4) | reproduced |
| Uniqueness under grid refinement/padding | six grid/padding settings give the same `J2` (max difference between settings 1.2e-7, of the size of the discretisation error) | reproduced |
| Non-existence when the Picard condition fails | datum `F I2' = c phi (1+xi^2)^(-1/4)` is in `L_theta` (norm 0.0059); the truncated Picard integral grows without bound with the cut-off, with log-slope 1.998e-4 vs. the predicted `2c^2` = 2e-4 (logarithmic divergence) | reproduced |
| Regularity (3.2)/(3.3): `tau_2 < tau_1` implies `TJ > 0` and the bound | `tau_2` = 0.0306 < `tau_1` = 1.344; `TJ` positive everywhere; `|TJ - TJ1| <= tau_2 y^-theta` holds; second bound in (3.3) attained at ratio 0.975 of its limit | reproduced |
| Monotonicity fails for large data | with I2 scaled by 1e6 (`tau_2` = 3.1e4), neither `I` nor `J` is monotone; for scales 50 to 1e5 `tau_2 > tau_1` but `J` is still decreasing (the condition is sufficient, not necessary) | reproduced |
| `F_theta(Kg) = phi_theta F_theta g`; `||Kg|| <= E[Z^{1-theta}] ||g||` | spectral difference <= 5.8e-13; norm ratios 0.76 to 0.96 (< 1) for all six test functions | reproduced |
| IIP: `E[U(J(V'(x)Z))] = V(x)`; budget `E[Z X*] = x` | max abs error 5.3e-14; budget error 6.1e-14 | reproduced |

## Deviations from the paper

- Data: the paper uses no market data; all inputs are analytic or synthetic (as in the paper's own examples), so there is no data-source difference.
- Parameters that the paper does not specify were chosen here and are listed in `src/config.py`: `theta`, `m`, `I2`, `J2`, perturbation shapes and norms, `alpha` grid, grid sizes, tolerances, quadrature orders, series truncation tolerance, Monte Carlo sample sizes, the Gamma kernel parameters, and the Picard-violating datum. The paper gives a concrete instance only for Example 5.1 (exp_2), which uses the paper's values.
- Black-Scholes and general-kernel ground truth is built through the forward operator (`I2 = K J2`), so that the Picard and source conditions hold by construction (as the paper's identity `F_theta I2 = phi_theta F_theta J2` implies); the paper gives no concrete example for these models.
- The series (6.5) is truncated at relative tolerance 1e-17 (56 terms for the binomial runs); the paper states only convergence in `L_theta`.
- The regularised solution (4.5)/(6.10) and the Tikhonov functional (4.6) are evaluated spectrally (the weight `1 + theta^2 + xi^2` in the frequency domain), and the minimiser property is checked against 20 perturbed candidates rather than proved.
- The unregularised inversion for random noise is evaluated up to a frequency cut-off where `|phi|` is resolvable; its error is therefore a lower bound on the true amplification (the quotient leaves `L^2` without cut-off).
- Statements that hold for all data (e.g. "for all alpha and h") are checked on the finite grids of `alpha` and noise realisations in `src/config.py`.

## Not reproduced

Nothing to report: every statement of the selected experiments was checked numerically. The paper's multi-period extension (the `m`-period binomial model, "details omitted" in the paper) and the proofs in the appendices are not covered.
