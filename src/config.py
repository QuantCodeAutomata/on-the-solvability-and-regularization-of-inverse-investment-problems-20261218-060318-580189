"""Experiment parameters. Every value is a module-level variable.

Source notes: "paper" = Angoshtari and Zariphopoulou, "On the solvability and
regularization of inverse investment problems"; "not specified" = the paper gives
no value and the choice is a numerical setting of this replication.
"""
import numpy as np

# ---------------------------------------------------------------- common numerics
RANDOM_SEED = 20261218  # seed of all random draws (not specified in the paper)
GRID_HALF_WIDTH = 82.0  # half-width of the uniform grid in t = log y (not specified)
GRID_POINTS = 2 ** 15  # number of points of the t-grid used for FFTs (not specified)
SERIES_TOL = 1e-17  # relative truncation tolerance of the series (6.5) (not specified)
SERIES_MAX_TERMS = 600  # maximum number of terms of the series (6.5) (not specified)
Y_RESIDUAL_LOG_RANGE = 20.0  # residual checks on y in exp(+-this) (not specified)
Y_RESIDUAL_POINTS = 4001  # number of log-spaced points of the residual checks (not specified)
QUAD_NODES = 200  # nodes of Gauss quadrature over the pricing kernel (not specified)
UTILITY_X_POINTS = (0.5, 1.0, 2.0, 5.0)  # initial wealth levels x for E[U(J(V'(x)Z))] = V(x) (not specified)
VALUE_AT_ONE = 0.0  # V(1), arbitrary additive constant of the value function (not specified)

# ---------------------------------------------------------------- exp_1: binomial model
EXP1_P = 0.5  # physical up-probability p (Example 5.1 value, Sect. 6.1)
EXP1_Q = 0.75  # risk-neutral up-probability q (Example 5.1 value, Sect. 6.1)
EXP1_THETAS = (0.7, 1.2)  # tilting parameters on each side of theta_0 = 1 (not specified)
EXP1_M = {0.8: 1.0, 2.5: 0.6}  # risk-aversion measure m of I1: {gamma: weight} (not specified)
EXP1_EPS = 0.01  # amplitude of I2 (not specified)
EXP1_I2_WIDTH = 1.5  # std of the Gaussian envelope of I2 in log y (not specified)
EXP1_H_NORMS = (1e-1, 1e-2, 1e-3, 1e-4)  # L_theta norms of perturbations h in (4.4) (not specified)
EXP1_H_WIDTH = 6.0  # std of the Gaussian envelope of h in log y (not specified)
EXP1_H_RANDOM_TERMS = 12  # number of random harmonics in the random perturbation (not specified)

# ---------------------------------------------------------------- exp_2: Example 5.1
EXP2_P = 0.5  # physical probability p (Example 5.1)
EXP2_Q = 0.75  # risk-neutral probability q (Example 5.1)
EXP2_THETA_1 = 0.75  # tilting parameter theta' (Example 5.1)
EXP2_THETA_2 = 1.5  # tilting parameter theta'' (Example 5.1)
EXP2_EPS = 0.3  # amplitude eps of I2 (Example 5.1: eps <= 0.3 suffices)
EXP2_EPS_SCAN = (0.05, 0.1, 0.2, 0.3, 0.4, 0.6, 1.0)  # eps values for the monotonicity scan (not specified)
EXP2_M = {0.5: 1.0, 2.0: 1.0}  # m = delta_{1/2} + delta_2 (Example 5.1)
EXP2_SAME_SIDE_THETAS = (0.5, 0.6, 0.9, 1.1, 1.3, 1.9)  # extra tilts for the same-side check (Prop. 5.2, not specified)

# ---------------------------------------------------------------- exp_3: Black-Scholes model
EXP3_LAMBDAS = (0.3, 0.5, 1.0)  # market prices of risk lambda (not specified)
EXP3_LAMBDA = 0.5  # lambda of the main run (not specified)
EXP3_THETA = 1.0  # tilting parameter theta (not specified)
EXP3_M = {0.5: 1.0, 2.0: 1.0}  # risk-aversion measure m of I1 (not specified)
EXP3_J2_AMPLITUDE = 0.01  # amplitude c of the ground-truth J2 (not specified)
EXP3_J2_VARIANCE = 2.0  # exp(-t^2/(2 var)) envelope of the tilted J2: exp(-(log y)^2/4) (not specified)
EXP3_J2_MODULATION = 0.5  # amplitude of the sin(log y) modulation of J2 (not specified)
EXP3_ALPHAS = tuple(10.0 ** np.arange(-10, 1))  # regularisation parameters alpha (Sect. 4, not specified)
EXP3_NOISE_EXPONENTS = (2, 3, 4, 5, 6, 7, 8)  # ||h||_{L_theta} = 10^-k (not specified)
EXP3_NOISE_WIDTH = 5.0  # std of the Gaussian envelope of the noise in log y (not specified)
EXP3_NOISE_BAND = (0.0, 40.0)  # frequency band of the random noise (not specified)
EXP3_NOISE_REPEATS = 5  # random noise draws per level (not specified)
EXP3_HF_FREQUENCIES = (2.0, 4.0, 6.0, 8.0, 10.0, 12.0)  # frequencies xi_0 of the instability demo (not specified)
EXP3_HF_WIDTH_XI = 0.5  # std in xi of the spectral bump of the high-frequency noise (not specified)
EXP3_NO_SOLUTION_CUTOFFS = (5.0, 10.0, 15.0, 20.0, 25.0)  # frequency cut-offs of the non-existence demo (not specified)
EXP3_MC_SAMPLES = 2_000_000  # Monte Carlo sample size for phi_theta (not specified)
EXP3_FUNCTIONAL_PERTURBATIONS = 20  # candidates in the Tikhonov minimiser check (not specified)

# ---------------------------------------------------------------- exp_4: general kernel
EXP4_GAMMA_SHAPE = 3.0  # shape k of Y ~ Gamma(k, scale), Z = exp(Y)/E exp(Y) (not specified)
EXP4_GAMMA_SCALE = 0.4  # scale of Y (not specified)
EXP4_THETA = 1.0  # tilting parameter theta (not specified)
EXP4_M = {0.5: 1.0, 2.0: 1.0}  # risk-aversion measure m of I1 (not specified)
EXP4_J2_AMPLITUDE = 0.02  # amplitude of the ground-truth J2 (not specified)
EXP4_J2_VARIANCE = 2.0  # variance of the Gaussian envelope of the tilted J2 in t (not specified)
EXP4_J2_MODULATION = 0.5  # amplitude of the sin modulation of J2 (not specified)
EXP4_BAD_AMPLITUDE = 0.01  # constant c of the Picard-violating datum F I2' = c phi (1+xi^2)^(-1/4) (not specified)
EXP4_BAD_CUTOFFS = (10.0, 20.0, 40.0, 80.0, 160.0, 320.0)  # frequency cut-offs for the divergence demo (not specified)
EXP4_SCALE_UP = (1.0, 20.0, 50.0, 100.0, 1000.0, 1e4, 3e4, 1e5, 1e6)  # multipliers of I2 for the tau_2 > tau_1 case (not specified)
EXP4_GRID_SIZES = (2 ** 13, 2 ** 14, 2 ** 15)  # grid resolutions for the uniqueness check (not specified)
EXP4_PADDINGS = (1.0, 2.0)  # zero-padding factors of the grid half-width (not specified)
EXP4_MC_SAMPLES = 4_000_000  # Monte Carlo sample size for E[Z J(yZ)] (not specified)
EXP4_FORWARD_TEST_SHIFTS = (0.0, 1.0, -2.0)  # centres of the test functions g in L_theta (not specified)
