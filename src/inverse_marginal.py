"""Power-mixture components, inverse-marginal checks and utility recovery.

Implements eq. (2.6) (J1), tau_1 of (3.2), the utility formula (3.4), and the numerical
inversion of strictly decreasing functions that formula needs.
"""
import numpy as np
from scipy import optimize


def power_mixture(y, m: dict[float, float]) -> np.ndarray:
    """I1(y) = sum_gamma m({gamma}) y^(-1/gamma) (power-mixture inverse marginal, eq. (2.3))."""
    y = np.asarray(y, dtype=float)
    return sum(w * y ** (-1.0 / g) for g, w in m.items())


def J1(y, m: dict[float, float], kernel) -> np.ndarray:
    """Power-mixture component of the solution, eq. (2.6): y^(-1/g) / E[Z^(1-1/g)] per atom."""
    y = np.asarray(y, dtype=float)
    return sum(w * y ** (-1.0 / g) / kernel.moment(1.0 - 1.0 / g) for g, w in m.items())


def T_J1(y, m: dict[float, float], kernel) -> np.ndarray:
    """T J1(y) = -y J1'(y) = sum_g m_g y^(-1/g) / (g E[Z^(1-1/g)])."""
    y = np.asarray(y, dtype=float)
    return sum(w * y ** (-1.0 / g) / (g * kernel.moment(1.0 - 1.0 / g)) for g, w in m.items())


def tau_1(theta: float, m: dict[float, float], kernel, t_range: float = 80.0) -> float:
    """tau_1 = inf_{y>0} sum_g m_g y^(theta-1/g) / (g E[Z^(1-1/g)]) of (3.2).

    The function is a sum of exponentials in t = log y, hence convex when all terms are
    positive; the infimum is located on a coarse grid and polished by a bounded search.
    """
    coef = {g: w / (g * float(np.real(kernel.moment(1.0 - 1.0 / g)))) for g, w in m.items()}

    def f(t: float) -> float:
        return float(sum(c * np.exp((theta - 1.0 / g) * t) for g, c in coef.items()))

    grid = np.linspace(-t_range, t_range, 4001)
    vals = np.array([f(t) for t in grid])
    i = int(np.argmin(vals))
    lo, hi = grid[max(i - 1, 0)], grid[min(i + 1, len(grid) - 1)]
    res = optimize.minimize_scalar(f, bounds=(lo, hi), method="bounded", options={"xatol": 1e-12})
    return float(min(res.fun, vals[i]))


def invert_decreasing(f, s, lo: float = -90.0, hi: float = 90.0, iters: int = 120) -> np.ndarray:
    """Solve f(y) = s for strictly decreasing f by bisection on t = log y (vectorised in s)."""
    s = np.atleast_1d(np.asarray(s, dtype=float))
    a = np.full(s.shape, lo)
    b = np.full(s.shape, hi)
    if np.any(f(np.exp(a)) < s) or np.any(f(np.exp(b)) > s):
        raise ValueError("target values are not bracketed by the search interval")
    for _ in range(iters):
        mid = 0.5 * (a + b)
        above = f(np.exp(mid)) > s
        a = np.where(above, mid, a)
        b = np.where(above, b, mid)
    return np.exp(0.5 * (a + b))


_GL_X, _GL_W = np.polynomial.legendre.leggauss(32)


def integral_of_inverse(f, x0: float, x1, panels: int = 16) -> np.ndarray:
    """int_{x0}^{x1} f^{-1}(s) ds for strictly decreasing f.

    Substituting s = f(y) and integrating by parts gives
    x1 y1 - x0 y0 - int_{y0}^{y1} f(y) dy with y_i = f^{-1}(x_i); the last integral is
    evaluated by Gauss-Legendre in u = log y, so only one inversion per endpoint is needed.
    """
    x1 = np.atleast_1d(np.asarray(x1, dtype=float))
    y0 = float(invert_decreasing(f, x0)[0])
    y1 = invert_decreasing(f, x1)
    u0, u1 = np.log(y0), np.log(y1)
    total = np.zeros_like(x1)
    for k in range(panels):
        a = u0 + (u1 - u0) * k / panels
        b = u0 + (u1 - u0) * (k + 1) / panels
        u = 0.5 * (b - a)[:, None] * _GL_X[None, :] + 0.5 * (a + b)[:, None]
        y = np.exp(u)
        total += 0.5 * (b - a) * np.sum(_GL_W[None, :] * f(y) * y, axis=1)
    return x1 * y1 - x0 * y0 - total


def value_function(I, x, v_at_one: float = 0.0) -> np.ndarray:
    """V(x) = V(1) + int_1^x I^{-1}(s) ds, since V' = I^{-1}."""
    return v_at_one + integral_of_inverse(I, 1.0, x)


def marginal_value(I, x) -> np.ndarray:
    """V'(x) = I^{-1}(x)."""
    return invert_decreasing(I, x)


def utility(J, I, kernel, x, v_at_one: float = 0.0, n_nodes: int = 120) -> np.ndarray:
    """U(x) of (3.4): V(1) + E[ int_{J(V'(1) Z)}^{x} J^{-1}(s) ds ], E over the kernel Z."""
    z, pi = kernel.prob_weights(n_nodes)
    vp1 = float(marginal_value(I, 1.0)[0])
    anchors = J(vp1 * z)
    base = float(anchors[0])
    # int_a^x = int_base^x - int_base^a, so the kernel average needs one pass per anchor set
    phi_x = integral_of_inverse(J, base, np.atleast_1d(np.asarray(x, dtype=float)))
    phi_a = integral_of_inverse(J, base, anchors)
    return v_at_one + phi_x - float(np.sum(pi * phi_a))


def check_inverse_marginal_utility(J, I, kernel, x_points, v_at_one: float = 0.0, n_nodes: int = 120) -> dict:
    """Compare E[U(J(V'(x)Z))] with V(x) for each x (the identity of problem (IIP))."""
    z, pi = kernel.prob_weights(n_nodes)
    rows = []
    for x in x_points:
        vp = float(marginal_value(I, x)[0])
        x_star = J(vp * z)  # optimal terminal wealth X* = J(V'(x) Z)
        eu = float(np.sum(pi * utility(J, I, kernel, x_star, v_at_one, n_nodes)))
        v = float(value_function(I, x, v_at_one)[0])
        rows.append({"x": float(x), "E_U": eu, "V": v, "abs_err": abs(eu - v)})
    return {"rows": rows, "max_abs_err": max(r["abs_err"] for r in rows)}


def monotonicity_report(f, t_lo: float = -20.0, t_hi: float = 20.0, n: int = 40001) -> dict:
    """Strict decrease and limits of f on y in [e^t_lo, e^t_hi]: max of f' (finite differences in t)."""
    t = np.linspace(t_lo, t_hi, n)
    vals = f(np.exp(t))
    d_log = np.diff(vals)
    return {
        "max_increment": float(np.max(d_log)),
        "strictly_decreasing": bool(np.all(d_log < 0)),
        "value_at_left_end": float(vals[0]),
        "value_at_right_end": float(vals[-1]),
    }
