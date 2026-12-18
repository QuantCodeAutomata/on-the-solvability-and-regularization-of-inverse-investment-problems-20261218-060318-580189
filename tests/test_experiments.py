"""Integration tests: each experiment workflow runs end to end (outputs go to a temporary directory)
and its summary satisfies the properties stated in the paper."""
import json

import pytest

from exp import exp1, exp2, exp3, exp4
from src import reporting


@pytest.fixture()
def results_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(reporting, "RESULTS_DIR", tmp_path)
    return tmp_path


def _load(results_dir, name):
    return json.loads((results_dir / f"{name}_summary.json").read_text())


def test_exp1_binomial_series_solution_and_stability(results_dir):
    exp1.main()
    s = _load(results_dir, "exp1")
    assert s["all_bounds_hold"]
    for c in s["conditions"]:
        assert c["regularity_6_3_holds"] and c["min_abs_phi_ge_gap"]
    assert {c["branch"] for c in s["conditions"]} == {"up", "down"}
    for sol in s["solution"]:
        assert sol["max_rel_residual"] < 1e-12
        assert sol["J_strictly_decreasing"] and sol["utility_check_max_abs_err"] < 1e-9
    assert all(r["ratio"] <= r["lipschitz_constant_bound"] * (1 + 1e-9) for r in s["stability"])


def test_exp2_example_5_1_tilt_dependence(results_dir):
    exp2.main()
    s = _load(results_dir, "exp2")
    assert s["theta_0"] == pytest.approx(1.0) and s["theta_0_between"] and s["tilt_independence_5_1_fails"]
    assert s["J1_max_abs_diff_vs_stated"] < 1e-9
    assert all(c["regularity_3_2_holds"] for c in s["conditions"])
    for sol in s["solutions"].values():
        assert sol["max_rel_residual"] < 1e-12 and sol["strictly_decreasing"]
    assert s["max_scaled_diff_minus_epsD"] < 1e-5
    assert s["homogeneous_max_rel_D"] < 1e-12
    assert s["phi_theta0_at_xi_star"]["abs_phi"] < 1e-12
    assert s["max_abs_diff_J"] > 1.0


def test_exp3_black_scholes_regularisation(results_dir):
    exp3.main()
    s = _load(results_dir, "exp3")
    for run in s["runs"].values():
        assert run["inf_abs_phi_on_grid"] < 1e-30
        reg = run["regularisation"]
        assert reg["bounds_all_ok_4_7"] and reg["bounds_all_ok_4_8"]
        assert reg["reg_error_nondecreasing"] and reg["reg_error_bound_holds"]
        assert all(r["bound_holds"] for r in reg["rate_rows"])
        assert run["minimiser"]["all_candidates_worse"]
        assert run["full_iip"]["regularity_6_8_holds"] and run["full_iip"]["J_strictly_decreasing"]
        assert run["full_iip"]["utility_exact_J2_max_abs_err"] < 1e-6


def test_exp4_general_kernel(results_dir):
    exp4.main()
    s = _load(results_dir, "exp4")
    assert s["moments"]["inf_abs_phi_on_grid"] < 1e-6
    assert s["solution"]["max_rel_residual_quadrature_grid"] < 1e-10
    assert all(r["max_abs_diff_vs_first_grid"] < 1e-6 for r in s["uniqueness"])
    assert s["regularity"]["tau_2_below_tau_1"] and s["regularity"]["TJ_positive_everywhere"]
    assert s["regularity"]["scaled_rows"][-1]["J_strictly_decreasing"] is False
    assert s["picard_violation"]["picard_integral_log_slope"] == pytest.approx(
        s["picard_violation"]["predicted_slope_2c2"], rel=0.05)
    assert s["iip"]["max_abs_err_utility"] < 1e-9
