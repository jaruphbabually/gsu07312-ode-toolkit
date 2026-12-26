"""Part D: 2nd-Order Constant-Coefficient IVP Solver via Laplace Transforms."""

from __future__ import annotations

from fractions import Fraction
import math
from typing import Any

import sympy as sp

from ai.io_helpers import (
    BackRequested,
    CancelRequested,
    format_number,
    format_second_order_ode,
    print_header,
    print_step,
    read_float,
    read_yes_no,
    style_error,
    style_math,
    style_muted,
    style_success,
    style_warning,
)
from ai.plotting import plot_curves

T_SYM: sp.Symbol = sp.Symbol("t", real=True, positive=True)
S_SYM: sp.Symbol = sp.Symbol("s")

DEFAULTS: dict[str, float] = {
    "a": 1.0,
    "b": 3.0,
    "c": 2.0,
    "d": 2.0,
    "y0": 0.0,
    "dy0": 0.0,
}


# ---------------------------------------------------------------------------
# Pure math functions (no input() or print())
# ---------------------------------------------------------------------------

def _to_sympy_num(val: float) -> sp.Expr:
    """Convert a Python float into an exact SymPy Integer/Rational when clean."""
    fval = float(val)
    if not math.isfinite(fval):
        raise ValueError("Numeric parameter must be finite.")
    if fval.is_integer():
        return sp.Integer(int(fval))
    frac = Fraction(str(fval)).limit_denominator(10000)
    if math.isclose(float(frac), fval, rel_tol=1e-12, abs_tol=1e-12):
        return sp.Rational(frac.numerator, frac.denominator)
    return sp.Float(fval)


def _finite_limit_value(expr: sp.Expr) -> float | None:
    """Return float value if expr is a finite real number, else None."""
    if expr.has(sp.oo, -sp.oo, sp.zoo, sp.nan, sp.AccumBounds):
        return None
    try:
        val = complex(expr.evalf())
    except (TypeError, ValueError):
        return None
    if abs(val.imag) > 1e-10 or not math.isfinite(val.real):
        return None
    return float(val.real)


def solve_laplace_ivp(
    a: float = 1.0,
    b: float = 3.0,
    c: float = 2.0,
    d: float = 2.0,
    y0: float = 0.0,
    dy0: float = 0.0,
) -> dict[str, Any]:
    """Solve a*y'' + b*y' + c*y = d with y(0)=y0, y'(0)=dy0 via Laplace transforms."""
    if a == 0.0:
        raise ValueError("Leading coefficient 'a' cannot be zero for a 2nd-order IVP.")

    t, s = T_SYM, S_SYM
    a_s = _to_sympy_num(a)
    b_s = _to_sympy_num(b)
    c_s = _to_sympy_num(c)
    d_s = _to_sympy_num(d)
    y0_s = _to_sympy_num(y0)
    dy0_s = _to_sympy_num(dy0)

    # (a*s^2 + b*s + c)*Y(s) - a*(s*y0 + dy0) - b*y0 = d / s
    char_poly = a_s * s**2 + b_s * s + c_s
    rhs_s = d_s / s + a_s * (s * y0_s + dy0_s) + b_s * y0_s
    Y_s: sp.Expr = sp.simplify(rhs_s / char_poly)
    Y_apart: sp.Expr = sp.apart(Y_s, s)

    inv_raw: Any = sp.inverse_laplace_transform(Y_apart, s, t)
    y_t: sp.Expr = sp.simplify(inv_raw.subs(sp.Heaviside(t), sp.S.One))
    y_inf: sp.Expr = sp.limit(y_t, t, sp.oo)

    raw_res = a_s * sp.diff(y_t, t, 2) + b_s * sp.diff(y_t, t) + c_s * y_t - d_s
    residual: sp.Expr = sp.simplify(raw_res)
    is_valid = bool(residual == sp.S.Zero or residual.equals(0))
    if is_valid:
        residual = sp.S.Zero

    return {
        "t": t,
        "s": s,
        "Y_s": Y_s,
        "Y_apart": Y_apart,
        "y_t": y_t,
        "y_inf": y_inf,
        "residual": residual,
        "is_valid": is_valid,
    }


def sample_solution(
    y_t: sp.Expr,
    t_sym: sp.Symbol,
    t_start: float = 0.0,
    t_end: float = 6.0,
    num_points: int = 240,
) -> tuple[list[float], list[float]]:
    """Evaluate y(t) on a uniform grid [t_start, t_end] as plain Python lists."""
    if num_points < 2:
        raise ValueError("num_points must be at least 2.")
    if t_end <= t_start:
        raise ValueError("t_end must be greater than t_start.")

    fn = sp.lambdify(t_sym, y_t, "math")
    dt = (t_end - t_start) / (num_points - 1)
    ts = [t_start + i * dt for i in range(num_points)]
    ys = [float(fn(tv)) for tv in ts]
    return ts, ys


# ---------------------------------------------------------------------------
# Interactive CLI (bottom half)
# ---------------------------------------------------------------------------

def run_cli() -> None:
    """Interactive CLI workflow for Part D (Laplace Transform 2nd-Order IVP)."""
    print_header("Part D: Laplace Transform IVP Solver")
    print("Model: a*y'' + b*y' + c*y = d   with  y(0) = y0,  y'(0) = dy0")

    try:
        use_defaults = read_yes_no(
            "Use default IVP (y'' + 3y' + 2y = 2, y(0)=0, y'(0)=0)?",
            default=True,
        )
        if use_defaults:
            a, b, c = DEFAULTS["a"], DEFAULTS["b"], DEFAULTS["c"]
            d, y0, dy0 = DEFAULTS["d"], DEFAULTS["y0"], DEFAULTS["dy0"]
        else:
            print(style_muted("  Example: for y'' + 3y' + 2y = 2 with y(0)=0, y'(0)=0, enter a=1, b=3, c=2, d=2, y0=0, dy0=0"))
            a = read_float("Coefficient a " + style_muted("(of y'', non-zero, e.g. 1)"), default=DEFAULTS["a"], allow_zero=False)
            b = read_float("Coefficient b " + style_muted("(of y', e.g. 3)"), default=DEFAULTS["b"])
            c = read_float("Coefficient c " + style_muted("(of y, e.g. 2)"), default=DEFAULTS["c"])
            d = read_float("Constant forcing term d " + style_muted("(RHS, e.g. 2)"), default=DEFAULTS["d"])
            y0 = read_float("Initial value y(0) " + style_muted("(e.g. 0)"), default=DEFAULTS["y0"])
            dy0 = read_float("Initial derivative y'(0) " + style_muted("(e.g. 0)"), default=DEFAULTS["dy0"])

        print()
        print(f"Equation: {format_second_order_ode(a, b, c, d)}")
        ic_text = f"y(0) = {format_number(y0)},  y'(0) = {format_number(dy0)}"
        print(f"Initial conditions: {style_math(ic_text)}")

        res = solve_laplace_ivp(a=a, b=b, c=c, d=d, y0=y0, dy0=dy0)
    except BackRequested:
        print("Returning to previous menu.")
        return
    except CancelRequested:
        print("Part D cancelled.")
        return
    except Exception as exc:
        print(style_error(f"Could not solve IVP: {exc}"))
        return

    print_step(1, "Laplace-Domain Solution Y(s)", f"Y(s) = {style_math(str(res['Y_s']))}")
    print_step(2, "Partial Fraction Decomposition", f"Y(s) = {style_math(str(res['Y_apart']))}")
    print_step(3, "Inverse Laplace Transform y(t)", f"y(t) = {style_math(str(res['y_t']))}")
    print_step(4, "Long-Term Behavior (t -> infinity)", f"lim_(t->oo) y(t) = {style_math(str(res['y_inf']))}")

    print_step(5, "Verification Check")
    if res["is_valid"]:
        print(style_success(f"    LHS - RHS = {res['residual']}  [VERIFIED: LHS - RHS == 0]"))
    else:
        print(style_warning(f"    LHS - RHS = {res['residual']}  [NOT ZERO]"))

    try:
        ts, ys = sample_solution(res["y_t"], res["t"], t_start=0.0, t_end=6.0, num_points=240)
        curves: list[dict[str, Any]] = [
            {"x": ts, "y": ys, "label": f"y(t) = {res['y_t']}", "linewidth": 2.0}
        ]
        asymp = _finite_limit_value(res["y_inf"])
        if asymp is not None:
            curves.append(
                {
                    "x": [ts[0], ts[-1]],
                    "y": [asymp, asymp],
                    "label": f"Asymptote y = {format_number(asymp)}",
                    "linestyle": "--",
                }
            )
        out_path = plot_curves(
            curves=curves,
            title="Laplace Transform IVP Solution y(t)",
            xlabel="Time t (s)",
            ylabel="Response y(t)",
            filename="outputs/part_d_laplace.png",
            show_grid=True,
        )
        print(f"Saved plot to {out_path}")
    except Exception as exc:
        print(style_error(f"Could not plot solution: {exc}"))


if __name__ == "__main__":
    run_cli()
