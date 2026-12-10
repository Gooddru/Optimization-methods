"""Second-order and quasi-Newton optimization methods for Lab 2.

The module exposes optimizer implementations and reproducible experiment
functions used by the companion notebook.
"""

from dataclasses import dataclass, field
from typing import Callable, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve, qr, solve, solve_triangular
from scipy.optimize import least_squares


MAX_ITER = 1000
REG_TOL = 1e-6
QUAD_TOL = 1e-10
ARMIJO_C1 = 1e-4
WOLFE_C2 = 0.9


class ResidualProblem:
    """Least-squares model with consistent residual/function/Jacobian counters."""

    def __init__(
        self,
        residual: Callable[[np.ndarray], np.ndarray],
        jacobian: Callable[[np.ndarray], np.ndarray],
        name: str = "least-squares",
    ):
        self._residual = residual
        self._jacobian = jacobian
        self.name = name
        self.reset_counters()

    def reset_counters(self) -> None:
        self.nfev = 0
        self.njev = 0

    def residual(self, x: np.ndarray) -> np.ndarray:
        self.nfev += 1
        return np.asarray(self._residual(np.asarray(x, dtype=float)), dtype=float)

    def fun(self, x: np.ndarray) -> float:
        r = self.residual(x)
        return float(0.5 * np.dot(r, r))

    def jacobian(self, x: np.ndarray) -> np.ndarray:
        self.njev += 1
        return np.asarray(self._jacobian(np.asarray(x, dtype=float)), dtype=float)

    def grad(self, x: np.ndarray) -> np.ndarray:
        r = self.residual(x)
        J = self.jacobian(x)
        return J.T @ r


@dataclass
class OptimizationResult:
    x: np.ndarray
    fun: float
    grad_norm: float
    nit: int
    nfev: int
    njev: int
    fun_history: list[float]
    x_history: list[np.ndarray]
    status: int
    skipped_updates: int = 0
    dropped_pairs: int = 0
    lambda_history: list[float] = field(default_factory=list)
    delta_history: list[float] = field(default_factory=list)
    rejected_steps: int = 0
    condition_history: list[dict] = field(default_factory=list)
    curvature_checks: list[bool] = field(default_factory=list)


def _finite(*arrays) -> bool:
    return all(np.all(np.isfinite(a)) for a in arrays)


def _result(
    problem: ResidualProblem,
    x: np.ndarray,
    f: float,
    g: np.ndarray,
    nit: int,
    fun_history: list[float],
    x_history: list[np.ndarray],
    status: int,
    **extra,
) -> OptimizationResult:
    return OptimizationResult(
        x=np.array(x, dtype=float),
        fun=float(f),
        grad_norm=float(np.linalg.norm(g)),
        nit=int(nit),
        nfev=problem.nfev,
        njev=problem.njev,
        fun_history=list(fun_history),
        x_history=[np.array(point, dtype=float) for point in x_history],
        status=status,
        **extra,
    )


def _qr_least_squares(A: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Solve min ||A p - b|| using a QR factorization, without normal equations."""
    Q, R = qr(A, mode="economic", check_finite=True)
    rhs = Q.T @ b
    return solve_triangular(R, rhs, lower=False, check_finite=True)


def gauss_newton(
    problem: ResidualProblem,
    x0: np.ndarray,
    tol: float = REG_TOL,
    max_iter: int = MAX_ITER,
    c1: float = ARMIJO_C1,
    beta: float = 0.5,
    max_backtracks: int = 60,
) -> OptimizationResult:
    problem.reset_counters()
    x = np.array(x0, dtype=float)
    f = problem.fun(x)
    g = problem.grad(x)
    fun_history, x_history = [f], [x.copy()]
    conditions = []
    nit = 0
    status = 2
    while nit < max_iter:
        if not _finite(x, np.array([f]), g):
            status = 4
            break
        if np.linalg.norm(g) <= tol:
            status = 1
            break
        r = problem.residual(x)
        J = problem.jacobian(x)
        try:
            p = _qr_least_squares(J, -r)
        except (ValueError, np.linalg.LinAlgError):
            status = 5
            break
        if not _finite(p):
            status = 4
            break
        slope = float(g @ p)
        if slope >= 0:
            status = 5
            break
        alpha = 1.0
        for _ in range(max_backtracks):
            trial = x + alpha * p
            trial_f = problem.fun(trial)
            if np.isfinite(trial_f) and trial_f <= f + c1 * alpha * slope:
                break
            alpha *= beta
        else:
            status = 5
            break
        step = alpha * p
        if not _finite(trial, np.array([trial_f])):
            status = 4
            break
        x, f = trial, trial_f
        g = problem.grad(x)
        nit += 1
        fun_history.append(f)
        x_history.append(x.copy())
        conditions.append({"iteration": nit, "cond_jtj": _condition(J.T @ J)})
        if np.linalg.norm(step) <= 1e-12 * (1.0 + np.linalg.norm(x)):
            status = 3
            break
    else:
        status = 2
    if status == 2 and np.linalg.norm(g) <= tol:
        status = 1
    return _result(
        problem, x, f, g, nit, fun_history, x_history, status,
        condition_history=conditions,
    )


def levenberg_marquardt(
    problem: ResidualProblem,
    x0: np.ndarray,
    tol: float = REG_TOL,
    max_iter: int = MAX_ITER,
    lambda0: float = 1e-2,
    nu: float = 10.0,
    max_inner: int = 20,
) -> OptimizationResult:
    problem.reset_counters()
    x = np.array(x0, dtype=float)
    f = problem.fun(x)
    g = problem.grad(x)
    lam = lambda0
    fun_history, x_history = [f], [x.copy()]
    lambda_history = [lam]
    conditions = []
    nit, rejected, status = 0, 0, 2
    while nit < max_iter:
        if not _finite(x, np.array([f]), g):
            status = 4
            break
        if np.linalg.norm(g) <= tol:
            status = 1
            break
        r = problem.residual(x)
        J = problem.jacobian(x)
        jtj = J.T @ J
        accepted = False
        lambda_used = lam
        for _ in range(max_inner):
            lambda_used = lam
            try:
                augmented = np.vstack((J, np.sqrt(lam) * np.eye(x.size)))
                rhs = np.concatenate((-r, np.zeros(x.size)))
                p = _qr_least_squares(augmented, rhs)
            except (ValueError, np.linalg.LinAlgError):
                status = 5
                break
            if not _finite(p):
                status = 4
                break
            trial = x + p
            trial_f = problem.fun(trial)
            if not np.isfinite(trial_f):
                status = 4
                break
            if trial_f < f:
                accepted = True
                break
            rejected += 1
            lam *= nu
            lambda_history.append(lam)
        if status in (4, 5):
            break
        if not accepted:
            status = 5
            break
        x, f = trial, trial_f
        g = problem.grad(x)
        nit += 1
        fun_history.append(f)
        x_history.append(x.copy())
        conditions.append(
            {
                "iteration": nit,
                "cond_jtj": _condition(jtj),
                "cond_damped": _condition(jtj + lambda_used * np.eye(x.size)),
            }
        )
        lam = max(lam / nu, 1e-12)
        lambda_history.append(lam)
        if np.linalg.norm(p) <= 1e-12 * (1.0 + np.linalg.norm(x)):
            status = 3
            break
    else:
        status = 2
    if status == 2 and np.linalg.norm(g) <= tol:
        status = 1
    return _result(
        problem, x, f, g, nit, fun_history, x_history, status,
        lambda_history=lambda_history, rejected_steps=rejected,
        condition_history=conditions,
    )


def _condition(A: np.ndarray) -> float:
    try:
        value = float(np.linalg.cond(A))
        return value if np.isfinite(value) else np.inf
    except np.linalg.LinAlgError:
        return np.inf


def dog_leg(
    problem: ResidualProblem,
    x0: np.ndarray,
    tol: float = REG_TOL,
    max_iter: int = MAX_ITER,
    delta0: float = 1.0,
    delta_max: float = 100.0,
    eta: float = 0.1,
    max_inner: int = 20,
) -> OptimizationResult:
    problem.reset_counters()
    x = np.array(x0, dtype=float)
    f = problem.fun(x)
    g = problem.grad(x)
    delta = delta0
    fun_history, x_history = [f], [x.copy()]
    delta_history = [delta]
    conditions = []
    nit, rejected, status = 0, 0, 2
    while nit < max_iter:
        if not _finite(x, np.array([f]), g):
            status = 4
            break
        if np.linalg.norm(g) <= tol:
            status = 1
            break
        r = problem.residual(x)
        J = problem.jacobian(x)
        jtj = J.T @ J
        try:
            p_gn = _qr_least_squares(J, -r)
        except (ValueError, np.linalg.LinAlgError):
            status = 5
            break
        gnorm = np.linalg.norm(g)
        jg = J @ g
        denom = float(jg @ jg)
        if denom <= np.finfo(float).tiny:
            status = 5
            break
        alpha = float((g @ g) / denom)
        p_sd = -alpha * g
        if np.linalg.norm(p_gn) <= delta:
            p = p_gn
        elif np.linalg.norm(p_sd) >= delta:
            p = delta * p_sd / np.linalg.norm(p_sd)
        else:
            diff = p_gn - p_sd
            aa = float(diff @ diff)
            bb = float(2.0 * p_sd @ diff)
            cc = float(p_sd @ p_sd - delta * delta)
            tau = (-bb + np.sqrt(max(bb * bb - 4.0 * aa * cc, 0.0))) / (2.0 * aa)
            p = p_sd + tau * diff
        if not _finite(p):
            status = 4
            break
        model_change = float(g @ p + 0.5 * np.dot(J @ p, J @ p))
        if model_change >= 0:
            status = 5
            break
        trial_f = problem.fun(x + p)
        if not np.isfinite(trial_f):
            status = 4
            break
        rho = (f - trial_f) / (-model_change)
        boundary = np.linalg.norm(p) >= 0.99 * delta
        if rho < 0.25:
            delta *= 0.25
        elif rho > 0.75 and boundary:
            delta = min(2.0 * delta, delta_max)
        delta_history.append(delta)
        if rho > eta:
            x = x + p
            f = trial_f
            g = problem.grad(x)
            nit += 1
            fun_history.append(f)
            x_history.append(x.copy())
            conditions.append({"iteration": nit, "cond_jtj": _condition(jtj)})
            if np.linalg.norm(p) <= 1e-12 * (1.0 + np.linalg.norm(x)):
                status = 3
                break
        else:
            rejected += 1
            if delta <= np.finfo(float).eps * (1.0 + np.linalg.norm(x)):
                status = 5
                break
            if rejected >= max_inner:
                status = 5
                break
    else:
        status = 2
    if status == 2 and np.linalg.norm(g) <= tol:
        status = 1
    return _result(
        problem, x, f, g, nit, fun_history, x_history, status,
        delta_history=delta_history, rejected_steps=rejected,
        condition_history=conditions,
    )


def _strong_wolfe(
    problem: ResidualProblem,
    x: np.ndarray,
    f0: float,
    g0: np.ndarray,
    p: np.ndarray,
    c1: float = ARMIJO_C1,
    c2: float = WOLFE_C2,
    max_iter: int = 30,
) -> Optional[tuple[float, float, np.ndarray]]:
    """Nocedal-Wright line search with bracketing and a safeguarded zoom phase."""
    derphi0 = float(g0 @ p)
    if derphi0 >= 0:
        return None

    def evaluate(alpha):
        x_trial = x + alpha * p
        f_trial = problem.fun(x_trial)
        g_trial = problem.grad(x_trial)
        return f_trial, g_trial

    def zoom(lo, hi, f_lo):
        for _ in range(max_iter):
            alpha = 0.5 * (lo + hi)
            f_alpha, g_alpha = evaluate(alpha)
            if not _finite(np.array([f_alpha]), g_alpha):
                hi = alpha
                continue
            if f_alpha > f0 + c1 * alpha * derphi0 or f_alpha >= f_lo:
                hi = alpha
            else:
                derphi = float(g_alpha @ p)
                if abs(derphi) <= -c2 * derphi0:
                    return alpha, f_alpha, g_alpha
                if derphi * (hi - lo) >= 0:
                    hi = lo
                lo, f_lo = alpha, f_alpha
            if abs(hi - lo) <= 1e-14 * max(1.0, abs(lo), abs(hi)):
                break
        return None

    alpha_prev, f_prev = 0.0, f0
    alpha = 1.0
    for i in range(max_iter):
        f_alpha, g_alpha = evaluate(alpha)
        if not _finite(np.array([f_alpha]), g_alpha):
            return zoom(alpha_prev, alpha, f_prev)
        if f_alpha > f0 + c1 * alpha * derphi0 or (i > 0 and f_alpha >= f_prev):
            return zoom(alpha_prev, alpha, f_prev)
        derphi = float(g_alpha @ p)
        if abs(derphi) <= -c2 * derphi0:
            return alpha, f_alpha, g_alpha
        if derphi >= 0:
            return zoom(alpha, alpha_prev, f_alpha)
        alpha_prev, f_prev = alpha, f_alpha
        alpha = min(2.0 * alpha, 64.0)
    return None


def bfgs(
    problem: ResidualProblem,
    x0: np.ndarray,
    tol: float = REG_TOL,
    max_iter: int = MAX_ITER,
) -> OptimizationResult:
    problem.reset_counters()
    x = np.array(x0, dtype=float)
    f = problem.fun(x)
    g = problem.grad(x)
    G = np.eye(x.size)
    fun_history, x_history = [f], [x.copy()]
    nit, skipped, status = 0, 0, 2
    checks = []
    while nit < max_iter:
        if not _finite(x, np.array([f]), g):
            status = 4
            break
        if np.linalg.norm(g) <= tol:
            status = 1
            break
        p = -(G @ g)
        if float(g @ p) >= -1e-14 * np.linalg.norm(g) * max(np.linalg.norm(p), 1.0):
            p = -g
            G = np.eye(x.size)
        line = _strong_wolfe(problem, x, f, g, p)
        if line is None:
            status = 5
            break
        alpha, f_new, g_new = line
        s = alpha * p
        y = g_new - g
        sy = float(s @ y)
        curvature_ok = sy > 1e-12 * np.linalg.norm(s) * np.linalg.norm(y)
        checks.append(curvature_ok)
        if curvature_ok:
            rho = 1.0 / sy
            identity = np.eye(x.size)
            left = identity - rho * np.outer(s, y)
            G = left @ G @ left.T + rho * np.outer(s, s)
        else:
            skipped += 1
        x, f, g = x + s, f_new, g_new
        nit += 1
        fun_history.append(f)
        x_history.append(x.copy())
        if np.linalg.norm(s) <= 1e-12 * (1.0 + np.linalg.norm(x)):
            status = 3
            break
    else:
        status = 2
    if status == 2 and np.linalg.norm(g) <= tol:
        status = 1
    return _result(
        problem, x, f, g, nit, fun_history, x_history, status,
        skipped_updates=skipped, curvature_checks=checks,
    )


def _lbfgs_direction(g: np.ndarray, pairs: list[tuple[np.ndarray, np.ndarray]]) -> np.ndarray:
    q = g.copy()
    alphas = []
    rhos = []
    for s, y in reversed(pairs):
        rho = 1.0 / float(s @ y)
        alpha = rho * float(s @ q)
        q -= alpha * y
        alphas.append(alpha)
        rhos.append(rho)
    if pairs:
        s_last, y_last = pairs[-1]
        gamma = float(s_last @ y_last) / float(y_last @ y_last)
    else:
        gamma = 1.0
    z = gamma * q
    for (s, y), alpha, rho in zip(pairs, reversed(alphas), reversed(rhos)):
        beta = rho * float(y @ z)
        z += s * (alpha - beta)
    return -z


def lbfgs(
    problem: ResidualProblem,
    x0: np.ndarray,
    memory: int = 3,
    tol: float = REG_TOL,
    max_iter: int = MAX_ITER,
) -> OptimizationResult:
    problem.reset_counters()
    x = np.array(x0, dtype=float)
    f = problem.fun(x)
    g = problem.grad(x)
    pairs: list[tuple[np.ndarray, np.ndarray]] = []
    fun_history, x_history = [f], [x.copy()]
    nit, dropped, status = 0, 0, 2
    checks = []
    while nit < max_iter:
        if not _finite(x, np.array([f]), g):
            status = 4
            break
        if np.linalg.norm(g) <= tol:
            status = 1
            break
        p = _lbfgs_direction(g, pairs)
        if float(g @ p) >= -1e-14 * np.linalg.norm(g) * max(np.linalg.norm(p), 1.0):
            pairs.clear()
            p = -g
        line = _strong_wolfe(problem, x, f, g, p)
        if line is None:
            status = 5
            break
        alpha, f_new, g_new = line
        s = alpha * p
        y = g_new - g
        sy = float(s @ y)
        curvature_ok = sy > 1e-12 * np.linalg.norm(s) * np.linalg.norm(y)
        checks.append(curvature_ok)
        if curvature_ok:
            pairs.append((s.copy(), y.copy()))
            if len(pairs) > memory:
                pairs.pop(0)
        else:
            dropped += 1
        x, f, g = x + s, f_new, g_new
        nit += 1
        fun_history.append(f)
        x_history.append(x.copy())
        if np.linalg.norm(s) <= 1e-12 * (1.0 + np.linalg.norm(x)):
            status = 3
            break
    else:
        status = 2
    if status == 2 and np.linalg.norm(g) <= tol:
        status = 1
    return _result(
        problem, x, f, g, nit, fun_history, x_history, status,
        dropped_pairs=dropped, curvature_checks=checks,
    )


def damped_oscillation(t: np.ndarray, x: np.ndarray) -> np.ndarray:
    a, decay, frequency, phase, offset = x
    return a * np.exp(-decay * t) * np.cos(frequency * t + phase) + offset


def oscillation_jacobian(t: np.ndarray, x: np.ndarray) -> np.ndarray:
    a, decay, frequency, phase, _ = x
    e = np.exp(-decay * t)
    angle = frequency * t + phase
    cosine, sine = np.cos(angle), np.sin(angle)
    return np.column_stack(
        (
            e * cosine,
            -a * t * e * cosine,
            -a * t * e * sine,
            -a * e * sine,
            np.ones_like(t),
        )
    )


def make_problem(t: np.ndarray, y: np.ndarray) -> ResidualProblem:
    return ResidualProblem(
        residual=lambda x: damped_oscillation(t, x) - y,
        jacobian=lambda x: oscillation_jacobian(t, x),
        name="damped oscillation regression",
    )


def finite_difference_jacobian(
    fun: Callable[[np.ndarray], np.ndarray], x: np.ndarray
) -> np.ndarray:
    eps = np.sqrt(np.finfo(float).eps)
    J = np.empty((fun(x).size, x.size))
    for j in range(x.size):
        h = eps * max(1.0, abs(x[j]))
        direction = np.zeros_like(x)
        direction[j] = h
        J[:, j] = (fun(x + direction) - fun(x - direction)) / (2.0 * h)
    return J


def check_jacobian(t: np.ndarray, rng: np.random.Generator) -> float:
    errors = []
    for _ in range(5):
        point = np.array(
            [
                rng.uniform(1.8, 3.2),
                rng.uniform(0.15, 0.6),
                rng.uniform(1.8, 2.6),
                rng.uniform(-0.2, 0.9),
                rng.uniform(0.3, 1.1),
            ]
        )
        analytical = oscillation_jacobian(t, point)
        numerical = finite_difference_jacobian(
            lambda x: damped_oscillation(t, x), point
        )
        errors.append(
            np.linalg.norm(analytical - numerical)
            / max(np.linalg.norm(analytical), np.linalg.norm(numerical), 1e-15)
        )
    return float(max(errors))


def quadratic_newton_experiment() -> None:
    print("\n" + "=" * 78 + "\nБЛОК 1. Метод Ньютона на квадратичных функциях\n")
    theta = np.pi / 6.0
    Q = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    x_star = np.array([1.0, -1.0])
    x0 = np.array([3.0, 2.0])
    rows = []
    for kappa in (10.0, 1e4, 1e8):
        A = Q.T @ np.diag([1.0, kappa]) @ Q
        b = A @ x_star
        x = x0.copy()
        grad0 = A @ x - b
        factor = cho_factor(A, lower=True)
        x -= cho_solve(factor, grad0)
        grad = A @ x - b
        rows.append(
            {
                "kappa": kappa,
                "cond(A)": np.linalg.cond(A),
                "x1": np.array2string(x, precision=12),
                "||x1-x*||": np.linalg.norm(x - x_star),
                "||grad(x1)||": np.linalg.norm(grad),
            }
        )
        if kappa == 1e4:
            A_plot, b_plot, x1_plot = A, b, x
    table = pd.DataFrame(rows)
    print(table.to_string(index=False))
    x_linear = solve(A_plot, b_plot)
    print(f"\nkappa=1e4: ||x1 - solve(A,b)|| = {np.linalg.norm(x1_plot - x_linear):.3e}")
    grid_x = np.linspace(-1.5, 3.5, 300)
    grid_y = np.linspace(-1.5, 2.5, 300)
    xx, yy = np.meshgrid(grid_x, grid_y)
    points = np.stack((xx, yy), axis=-1)
    F = 0.5 * np.einsum("...i,ij,...j->...", points, A_plot, points) - points @ b_plot
    plt.figure(figsize=(8, 6))
    levels = np.linspace(np.min(F), np.min(F) + 35.0, 18)
    plt.contour(xx, yy, F, levels=levels)
    plt.plot(*x0, "ro", label="$x_0$")
    plt.plot(*x1_plot, "bs", label="$x_1$")
    plt.plot(*x_star, "k*", markersize=12, label="$x_*$")
    plt.xlabel("$x_1$")
    plt.ylabel("$x_2$")
    plt.title("Линии уровня квадратичной функции, $\\kappa=10^4$")
    plt.legend()
    plt.tight_layout()
    plt.show()
    print(
        "\nВывод: для квадратичной функции градиент аффинен, а Гессиан равен A. "
        "Поэтому решение A p = -grad f(x0) дает p=x*-x0 и полный шаг достигает "
        "минимума за одну итерацию в точной арифметике. При большом cond(A) "
        "ошибки округления в решении системы и остатке сильнее усиливаются; "
        "поэтому ошибка точки и градиента в плавающей арифметике может быть ненулевой."
    )


def result_row(
    start_name: str,
    method: str,
    result: OptimizationResult,
    truth: np.ndarray,
    reference: np.ndarray,
) -> dict:
    row = {
        "start": start_name,
        "method": method,
        "x": np.array2string(result.x, precision=6),
        "f(x)": result.fun,
        "||grad||": result.grad_norm,
        "dist true": np.linalg.norm(result.x - truth),
        "dist ref": np.linalg.norm(result.x - reference),
        "nit": result.nit,
        "nfev": result.nfev,
        "njev": result.njev,
        "status": result.status,
    }
    if method == "BFGS":
        row["skipped_updates"] = result.skipped_updates
    elif method == "L-BFGS":
        row["dropped_pairs"] = result.dropped_pairs
    elif method in ("LM", "Dog Leg"):
        row["rejected_steps"] = result.rejected_steps
    return row


def regression_experiments() -> None:
    print("\n" + "=" * 78 + "\nБЛОК 2. Нелинейная регрессия и сравнение оптимизаторов\n")
    rng = np.random.default_rng(2026)
    t = np.linspace(0.0, 10.0, 150)
    truth = np.array([2.5, 0.35, 2.2, 0.4, 0.7])
    noise = rng.normal(0.0, 0.12, size=t.size)
    y = damped_oscillation(t, truth) + noise
    jac_error = check_jacobian(t, rng)
    print(f"Максимальная относительная ошибка Якобиана (5 случайных точек): {jac_error:.3e}")

    reference_fit = least_squares(
        lambda x: damped_oscillation(t, x) - y,
        truth.copy(),
        jac=lambda x: oscillation_jacobian(t, x),
        ftol=1e-12,
        xtol=1e-12,
        gtol=1e-12,
        max_nfev=10000,
    )
    reference = reference_fit.x
    starts = {
        "near": np.array([2.40, 0.37, 2.18, 0.43, 0.72]),
        "middle": np.array([2.90, 0.26, 2.00, 0.20, 0.90]),
        "far": np.array([1.50, 0.65, 2.60, 0.80, 0.20]),
    }
    start_table = pd.DataFrame(
        [
            {"start": name, "x0": np.array2string(x0, precision=4), "dist to true": np.linalg.norm(x0 - truth)}
            for name, x0 in starts.items()
        ]
    )
    print("\nНачальные точки:\n", start_table.to_string(index=False))
    print(f"\nОпорное решение least_squares: {np.array2string(reference, precision=8)}")

    methods = {
        "Gauss-Newton": lambda p, x: gauss_newton(p, x),
        "LM": lambda p, x: levenberg_marquardt(p, x),
        "Dog Leg": lambda p, x: dog_leg(p, x),
        "BFGS": lambda p, x: bfgs(p, x),
        "L-BFGS": lambda p, x: lbfgs(p, x, memory=3),
    }
    results: dict[tuple[str, str], OptimizationResult] = {}
    rows = []
    for start_name, x0 in starts.items():
        for method_name, optimizer in methods.items():
            problem = make_problem(t, y)
            result = optimizer(problem, x0)
            results[(start_name, method_name)] = result
            rows.append(result_row(start_name, method_name, result, truth, reference))
    summary = pd.DataFrame(rows)
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 220)
    print("\nСводная таблица методов:\n", summary.to_string(index=False, float_format=lambda x: f"{x:.3e}"))

    for start_name in starts:
        plt.figure(figsize=(8, 5))
        for method_name in methods:
            result = results[(start_name, method_name)]
            plt.semilogy(
                np.arange(len(result.fun_history)),
                np.maximum(result.fun_history, np.finfo(float).tiny),
                marker=".",
                label=method_name,
            )
        plt.xlabel("Номер попытки шага")
        plt.ylabel("$f(x_k)$")
        plt.title(f"Сходимость из начальной точки {start_name}")
        plt.grid(True, which="both", alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.show()

    plt.figure(figsize=(10, 6))
    plt.scatter(t, y, s=16, alpha=0.55, label="Зашумленные данные")
    plt.plot(t, damped_oscillation(t, truth), "k--", linewidth=2, label="Истинная кривая")
    plot_x = np.linspace(0.0, 10.0, 500)
    for (start_name, method_name), result in results.items():
        if result.status == 1:
            plt.plot(
                plot_x,
                damped_oscillation(plot_x, result.x),
                alpha=0.7,
                label=f"{method_name}, {start_name}",
            )
    plt.xlabel("t")
    plt.ylabel("y")
    plt.title("Восстановленные кривые успешно сошедшихся методов")
    plt.legend(fontsize=7, ncol=2)
    plt.tight_layout()
    plt.show()

    condition_rows = []
    for start_name in starts:
        for method_name in ("Gauss-Newton", "LM"):
            result = results[(start_name, method_name)]
            for item in result.condition_history[:5]:
                condition_rows.append({"start": start_name, "method": method_name, **item})
    condition_table = pd.DataFrame(condition_rows)
    print("\nОбусловленность на первых пяти принятых шагах:\n")
    if not condition_table.empty:
        print(condition_table.to_string(index=False, float_format=lambda x: f"{x:.3e}"))
        plt.figure(figsize=(9, 5))
        for (start_name, method_name), group in condition_table.groupby(["start", "method"]):
            col = "cond_damped" if method_name == "LM" else "cond_jtj"
            if col in group:
                plt.semilogy(group["iteration"], group[col], marker="o", label=f"{method_name}, {start_name}")
        plt.xlabel("Номер принятой итерации")
        plt.ylabel("Число обусловленности")
        plt.title("Обусловленность $J^T J$ и $J^T J+\\lambda I$")
        plt.grid(True, which="both", alpha=0.3)
        plt.legend(fontsize=8, ncol=2)
        plt.tight_layout()
        plt.show()

    plt.figure(figsize=(8, 5))
    for start_name in starts:
        result = results[(start_name, "Dog Leg")]
        plt.plot(np.arange(len(result.delta_history)), result.delta_history, marker="o", label=start_name)
    plt.xlabel("Номер принятой итерации")
    plt.ylabel("$\\Delta_k$")
    plt.title("Изменение радиуса доверительной области Dog Leg")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.show()
    for method_name in ("BFGS", "L-BFGS"):
        all_checks = [
            flag
            for start_name in starts
            for flag in results[(start_name, method_name)].curvature_checks
        ]
        print(
            f"{method_name}: проверка условия кривизны принятых пар "
            f"{sum(all_checks)}/{len(all_checks)} (пары, не прошедшие порог, не сохраняются)."
        )
    print(
        "\nВывод: Гаусс–Ньютон и LM используют структуру наименьших квадратов; LM "
        "дополнительно стабилизирует подзадачу регуляризацией, но отклоненные пробы "
        "увеличивают число вычислений. Dog Leg ограничивает длину шага радиусом. "
        "BFGS/L-BFGS могут иметь меньше внешних итераций, но сильные условия Вольфе "
        "требуют повторных вычислений f и градиента во время линейного поиска. "
        "Поэтому nit нельзя трактовать как стоимость без nfev/njev и счетчиков "
        "отклонений; кроме того, удаленные старты могут попадать в иные области "
        "притяжения нелинейной модели."
    )
    return t, truth, noise, starts, reference, results, y


def memory_experiment(t, truth, starts, reference, y):
    print("\n" + "=" * 78 + "\nБЛОК 3. Влияние глубины памяти L-BFGS\n")
    rows = []
    problem = make_problem(t, y)
    full_bfgs = bfgs(problem, starts["middle"])
    rows.append(
        {
            "method": "BFGS",
            "m_mem": "-",
            "nit": full_bfgs.nit,
            "nfev": full_bfgs.nfev,
            "njev": full_bfgs.njev,
            "||grad||": full_bfgs.grad_norm,
            "dist ref": np.linalg.norm(full_bfgs.x - reference),
            "stored scalars": truth.size**2,
        }
    )
    for memory in (1, 3, 5):
        result = lbfgs(make_problem(t, y), starts["middle"], memory=memory)
        rows.append(
            {
                "method": "L-BFGS",
                "m_mem": memory,
                "nit": result.nit,
                "nfev": result.nfev,
                "njev": result.njev,
                "||grad||": result.grad_norm,
                "dist ref": np.linalg.norm(result.x - reference),
                "stored scalars": 2 * memory * truth.size,
            }
        )
    print(pd.DataFrame(rows).to_string(index=False, float_format=lambda x: f"{x:.3e}"))
    print(
        "\nВывод: увеличение m_mem позволяет двухцикловой рекурсии использовать "
        "больше локальной информации о кривизне, что может ускорить сходимость, "
        "но требует линейно больше памяти и операций на итерацию. Для n параметров "
        "BFGS хранит n² скаляров, L-BFGS — примерно 2 m_mem n; выигрыш в памяти "
        "особенно важен при больших n. Фактическая скорость зависит от задачи, "
        "поэтому сравнивать следует также число вычислений и достигнутый градиент."
    )


def noise_experiment(t, truth, noise, x0, reference):
    print("\n" + "=" * 78 + "\nБЛОК 4. Влияние уровня шума\n")
    y_low = damped_oscillation(t, truth) + noise
    y_high = damped_oscillation(t, truth) + 5.0 * noise
    methods = {
        "Gauss-Newton": gauss_newton,
        "LM": levenberg_marquardt,
        "BFGS": bfgs,
    }
    results = {}
    rows = []
    for noise_name, y in (("sigma", y_low), ("5 sigma", y_high)):
        for method_name, optimizer in methods.items():
            result = optimizer(make_problem(t, y), x0)
            results[(noise_name, method_name)] = result
            rows.append(
                {
                    "noise": noise_name,
                    "method": method_name,
                    "x": np.array2string(result.x, precision=6),
                    "dist true": np.linalg.norm(result.x - truth),
                    "dist ref(low-noise)": np.linalg.norm(result.x - reference),
                    "f(x)": result.fun,
                    "||grad||": result.grad_norm,
                    "nit": result.nit,
                    "nfev": result.nfev,
                    "njev": result.njev,
                    "status": result.status,
                }
            )
    print(pd.DataFrame(rows).to_string(index=False, float_format=lambda x: f"{x:.3e}"))
    grid = np.linspace(0.0, 10.0, 500)
    for noise_name, y in (("sigma", y_low), ("5 sigma", y_high)):
        plt.figure(figsize=(9, 5))
        plt.scatter(t, y, s=16, alpha=0.5, label=f"Данные ({noise_name})")
        plt.plot(grid, damped_oscillation(grid, truth), "k--", linewidth=2, label="Истинная кривая")
        for method_name in methods:
            result = results[(noise_name, method_name)]
            if result.status == 1:
                plt.plot(grid, damped_oscillation(grid, result.x), label=method_name)
        plt.xlabel("t")
        plt.ylabel("y")
        plt.title(f"Подгонка модели: {noise_name}")
        plt.legend()
        plt.tight_layout()
        plt.show()
    print(
        "\nВывод: условие остановки по градиенту характеризует решение заданной "
        "оптимизационной задачи, а не близость оценки к истинным параметрам. При "
        "увеличении шума алгоритм может успешно найти минимум (малый ||grad||), "
        "но оценка параметров становится статистически менее точной и f(x) обычно "
        "растет. Сравнение оценок следует проводить относительно x_true, отдельно "
        "от критерия оптимальности."
    )


if __name__ == "__main__":
    quadratic_newton_experiment()
    t, truth, noise, starts, reference, results, y = regression_experiments()
    memory_experiment(t, truth, starts, reference, y)
    noise_experiment(t, truth, noise, starts["near"], reference)
