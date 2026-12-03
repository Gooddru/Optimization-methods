"""First-order optimization methods for the Optimization Methods lab."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

Array = np.ndarray
ScalarFunction = Callable[[Array], float]
GradientFunction = Callable[[Array], Array]


@dataclass
class OptimizationResult:
    x: Array
    value: float
    grad_norm: float
    iterations: int
    n_fev: int
    n_gev: int
    trajectory: Array
    status: str
    message: str
    restarts: int = 0
    line_search_trials: int = 0


class _Evaluator:
    def __init__(self, fun: ScalarFunction, grad: GradientFunction):
        self.fun = fun
        self.grad = grad
        self.n_fev = 0
        self.n_gev = 0

    def f(self, x: Array) -> float:
        self.n_fev += 1
        return float(self.fun(x))

    def g(self, x: Array) -> Array:
        self.n_gev += 1
        return np.asarray(self.grad(x), dtype=float)


def _result(
    x: Array,
    value: float,
    gradient: Array,
    iteration: int,
    evaluator: _Evaluator,
    trajectory: list[Array],
    status: str,
    message: str,
    restarts: int = 0,
    trials: int = 0,
) -> OptimizationResult:
    return OptimizationResult(
        x=np.array(x, dtype=float, copy=True),
        value=float(value),
        grad_norm=float(np.linalg.norm(gradient)),
        iterations=iteration,
        n_fev=evaluator.n_fev,
        n_gev=evaluator.n_gev,
        trajectory=np.asarray(trajectory, dtype=float),
        status=status,
        message=message,
        restarts=restarts,
        line_search_trials=trials,
    )


def _initial_state(
    evaluator: _Evaluator, x0: Array
) -> tuple[Array, float, Array, list[Array]]:
    x = np.asarray(x0, dtype=float).copy()
    value = evaluator.f(x)
    gradient = evaluator.g(x)
    return x, value, gradient, [x.copy()]


def _termination(
    x: Array,
    value: float,
    gradient: Array,
    iteration: int,
    evaluator: _Evaluator,
    trajectory: list[Array],
    tol: float,
    max_iter: int,
    value_tol: float | None = None,
    restarts: int = 0,
    trials: int = 0,
) -> OptimizationResult | None:
    grad_norm = np.linalg.norm(gradient)
    if not np.isfinite(value) or not np.isfinite(grad_norm) or not np.all(np.isfinite(x)):
        return _result(
            x, value, gradient, iteration, evaluator, trajectory,
            "diverged", "Non-finite objective, point, or gradient.",
            restarts, trials,
        )
    if np.linalg.norm(x) > 1e12 or grad_norm > 1e100 or abs(value) > 1e200:
        return _result(
            x, value, gradient, iteration, evaluator, trajectory,
            "diverged", "Point, objective, or gradient exceeded the safety bound.",
            restarts, trials,
        )
    if grad_norm <= tol:
        return _result(
            x, value, gradient, iteration, evaluator, trajectory,
            "converged", "Gradient norm reached the requested tolerance.",
            restarts, trials,
        )
    if value_tol is not None and value <= value_tol:
        return _result(
            x, value, gradient, iteration, evaluator, trajectory,
            "converged_value", "Objective reached the allowed value tolerance.",
            restarts, trials,
        )
    if iteration >= max_iter:
        return _result(
            x, value, gradient, iteration, evaluator, trajectory,
            "max_iter", "Maximum iteration count reached.",
            restarts, trials,
        )
    return None


def _finish_step(
    x_new: Array,
    evaluator: _Evaluator,
    trajectory: list[Array],
    iteration: int,
    tol: float,
    max_iter: int,
    value_tol: float | None,
    restarts: int = 0,
    trials: int = 0,
    cached_value: float | None = None,
) -> tuple[Array, float, Array, OptimizationResult | None]:
    value_new = evaluator.f(x_new) if cached_value is None else cached_value
    gradient_new = evaluator.g(x_new)
    trajectory.append(x_new.copy())
    stopped = _termination(
        x_new, value_new, gradient_new, iteration, evaluator, trajectory,
        tol, max_iter, value_tol, restarts, trials,
    )
    if stopped is None and np.linalg.norm(x_new - trajectory[-2]) <= 1e-14 * (
        1.0 + np.linalg.norm(x_new)
    ):
        stopped = _result(
            x_new, value_new, gradient_new, iteration, evaluator, trajectory,
            "stagnation", "The point stopped changing at a meaningful scale.",
            restarts, trials,
        )
    return value_new, gradient_new, stopped


def _armijo(
    evaluator: _Evaluator,
    x: Array,
    value: float,
    gradient: Array,
    direction: Array,
    alpha0: float,
    q: float,
    c: float,
) -> tuple[float | None, int, float | None]:
    directional_derivative = float(gradient @ direction)
    if not np.isfinite(directional_derivative) or directional_derivative >= 0:
        return None, 0, None
    alpha = alpha0
    trials = 0
    while alpha > np.finfo(float).tiny:
        candidate_value = evaluator.f(x + alpha * direction)
        trials += 1
        if np.isfinite(candidate_value) and candidate_value <= (
            value + c * alpha * directional_derivative
        ):
            return alpha, trials, candidate_value
        alpha *= q
    return None, trials, None


def gradient_descent(
    fun: ScalarFunction,
    grad: GradientFunction,
    x0: Array,
    *,
    alpha: float,
    tol: float = 1e-8,
    max_iter: int = 10_000,
    value_tol: float | None = None,
) -> OptimizationResult:
    evaluator = _Evaluator(fun, grad)
    x, value, gradient, trajectory = _initial_state(evaluator, x0)
    for iteration in range(max_iter + 1):
        stopped = _termination(
            x, value, gradient, iteration, evaluator, trajectory,
            tol, max_iter, value_tol,
        )
        if stopped is not None:
            return stopped
        x_new = x - alpha * gradient
        value, gradient, stopped = _finish_step(
            x_new, evaluator, trajectory, iteration + 1, tol, max_iter, value_tol
        )
        if stopped is not None:
            return stopped
        x = x_new
    raise RuntimeError("Unreachable termination state.")


def gradient_descent_armijo(
    fun: ScalarFunction,
    grad: GradientFunction,
    x0: Array,
    *,
    alpha0: float = 1.0,
    q: float = 0.5,
    c: float = 1e-4,
    tol: float = 1e-8,
    max_iter: int = 10_000,
    value_tol: float | None = None,
) -> OptimizationResult:
    evaluator = _Evaluator(fun, grad)
    x, value, gradient, trajectory = _initial_state(evaluator, x0)
    trials_total = 0
    for iteration in range(max_iter + 1):
        stopped = _termination(
            x, value, gradient, iteration, evaluator, trajectory,
            tol, max_iter, value_tol, trials=trials_total,
        )
        if stopped is not None:
            return stopped
        direction = -gradient
        alpha, trials, accepted_value = _armijo(
            evaluator, x, value, gradient, direction, alpha0, q, c
        )
        trials_total += trials
        if alpha is None:
            return _result(
                x, value, gradient, iteration, evaluator, trajectory,
                "line_search_failed", "Armijo backtracking found no acceptable step.",
                trials=trials_total,
            )
        x_new = x + alpha * direction
        value, gradient, stopped = _finish_step(
            x_new, evaluator, trajectory, iteration + 1, tol, max_iter,
            value_tol, trials=trials_total, cached_value=accepted_value,
        )
        if stopped is not None:
            return stopped
        x = x_new
    raise RuntimeError("Unreachable termination state.")


def steepest_descent(
    fun: ScalarFunction,
    grad: GradientFunction,
    x0: Array,
    *,
    hessian: Array | None = None,
    tol: float = 1e-8,
    max_iter: int = 10_000,
    value_tol: float | None = None,
    line_search_tol: float = 1e-8,
) -> OptimizationResult:
    evaluator = _Evaluator(fun, grad)
    x, value, gradient, trajectory = _initial_state(evaluator, x0)
    trials_total = 0
    for iteration in range(max_iter + 1):
        stopped = _termination(
            x, value, gradient, iteration, evaluator, trajectory,
            tol, max_iter, value_tol, trials=trials_total,
        )
        if stopped is not None:
            return stopped
        direction = -gradient
        if hessian is not None:
            denominator = float(gradient @ hessian @ gradient)
            if denominator <= 0 or not np.isfinite(denominator):
                return _result(
                    x, value, gradient, iteration, evaluator, trajectory,
                    "line_search_failed", "Exact quadratic step is not positive.",
                    trials=trials_total,
                )
            alpha = float(gradient @ gradient) / denominator
            value_trial = evaluator.f(x + alpha * direction)
            trials_total += 1
        else:
            from scipy.optimize import minimize_scalar

            def line_function(step: float) -> float:
                return evaluator.f(x + step * direction)

            search = minimize_scalar(
                line_function,
                method="brent",
                tol=line_search_tol,
                options={"maxiter": 500},
            )
            trials_total += int(search.nfev)
            if not search.success or not np.isfinite(search.fun) or search.x <= 0:
                return _result(
                    x, value, gradient, iteration, evaluator, trajectory,
                    "line_search_failed",
                    f"Brent line search failed: {search.message}",
                    trials=trials_total,
                )
            alpha = float(search.x)
            value_trial = float(search.fun)
        x_new = x + alpha * direction
        value, gradient, stopped = _finish_step(
            x_new, evaluator, trajectory, iteration + 1, tol, max_iter,
            value_tol, trials=trials_total, cached_value=value_trial,
        )
        if stopped is not None:
            return stopped
        x = x_new
    raise RuntimeError("Unreachable termination state.")


def conjugate_gradient_quadratic(
    fun: ScalarFunction,
    grad: GradientFunction,
    x0: Array,
    hessian: Array,
    *,
    tol: float = 1e-8,
    max_iter: int = 10_000,
) -> OptimizationResult:
    evaluator = _Evaluator(fun, grad)
    x, value, gradient, trajectory = _initial_state(evaluator, x0)
    direction = -gradient.copy()
    for iteration in range(max_iter + 1):
        stopped = _termination(
            x, value, gradient, iteration, evaluator, trajectory, tol, max_iter
        )
        if stopped is not None:
            return stopped
        denominator = float(direction @ hessian @ direction)
        if denominator <= 0 or not np.isfinite(denominator):
            return _result(
                x, value, gradient, iteration, evaluator, trajectory,
                "invalid_direction", "Quadratic CG requires a positive-definite Hessian.",
            )
        alpha = float(gradient @ gradient) / denominator
        x_new = x + alpha * direction
        value, gradient_new, stopped = _finish_step(
            x_new, evaluator, trajectory, iteration + 1, tol, max_iter, None
        )
        if stopped is not None:
            return stopped
        beta = float(gradient_new @ gradient_new) / float(gradient @ gradient)
        direction = -gradient_new + beta * direction
        x, gradient = x_new, gradient_new
    raise RuntimeError("Unreachable termination state.")


def nonlinear_conjugate_gradient(
    fun: ScalarFunction,
    grad: GradientFunction,
    x0: Array,
    *,
    alpha0: float = 1.0,
    q: float = 0.5,
    c: float = 1e-4,
    tol: float = 1e-6,
    max_iter: int = 10_000,
    value_tol: float | None = None,
) -> OptimizationResult:
    evaluator = _Evaluator(fun, grad)
    x, value, gradient, trajectory = _initial_state(evaluator, x0)
    direction = -gradient.copy()
    restarts = 0
    trials_total = 0
    for iteration in range(max_iter + 1):
        stopped = _termination(
            x, value, gradient, iteration, evaluator, trajectory,
            tol, max_iter, value_tol, restarts, trials_total,
        )
        if stopped is not None:
            return stopped
        if float(gradient @ direction) >= 0:
            direction = -gradient.copy()
            restarts += 1
        alpha, trials, accepted_value = _armijo(
            evaluator, x, value, gradient, direction, alpha0, q, c
        )
        trials_total += trials
        if alpha is None:
            return _result(
                x, value, gradient, iteration, evaluator, trajectory,
                "line_search_failed", "Armijo backtracking found no acceptable step.",
                restarts, trials_total,
            )
        x_new = x + alpha * direction
        value_new, gradient_new, stopped = _finish_step(
            x_new, evaluator, trajectory, iteration + 1, tol, max_iter,
            value_tol, restarts, trials_total, accepted_value,
        )
        if stopped is not None:
            return stopped
        denominator = float(gradient @ gradient)
        beta_pr = float(gradient_new @ (gradient_new - gradient)) / denominator
        beta_pr_plus = max(0.0, beta_pr)
        direction = -gradient_new + beta_pr_plus * direction
        x, value, gradient = x_new, value_new, gradient_new
    raise RuntimeError("Unreachable termination state.")


def momentum(
    fun: ScalarFunction,
    grad: GradientFunction,
    x0: Array,
    *,
    alpha: float,
    beta: float,
    tol: float = 1e-8,
    max_iter: int = 10_000,
    value_tol: float | None = None,
) -> OptimizationResult:
    evaluator = _Evaluator(fun, grad)
    x, value, gradient, trajectory = _initial_state(evaluator, x0)
    velocity = np.zeros_like(x)
    for iteration in range(max_iter + 1):
        stopped = _termination(
            x, value, gradient, iteration, evaluator, trajectory, tol, max_iter, value_tol
        )
        if stopped is not None:
            return stopped
        velocity = beta * velocity - alpha * gradient
        x_new = x + velocity
        value, gradient, stopped = _finish_step(
            x_new, evaluator, trajectory, iteration + 1, tol, max_iter, value_tol
        )
        if stopped is not None:
            return stopped
        x = x_new
    raise RuntimeError("Unreachable termination state.")
