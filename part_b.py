"""Part B: 2nd-Order Constant-Coefficient ODE Solver (a*y'' + b*y' + c*y = f(x))."""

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
    print_table,
    read_choice,
    read_expr,
    read_float,
    read_yes_no,
    style_error,
    style_math,
    style_muted,
    style_success,
    style_warning,
)

X_SYM: sp.Symbol = sp.Symbol("x", real=True)

_CASE_LABELS: dict[str, str] = {
    "distinct_real": "Distinct Real Roots (D > 0)",
    "repeated_real": "Repeated Real Root (D = 0)",
    "complex_conjugate": "Complex Conjugate Roots (D < 0)",
}

PRESETS: list[dict[str, Any]] = [
    {
        "id": "1",
        "title": "Distinct real: y'' - 3y' + 2y = 0,  y(0) = 2, y'(0) = 3",
        "a": 1.0,
        "b": -3.0,
        "c": 2.0,
        "f_expr": sp.Integer(0),
        "x0": 0.0,
        "y0": 2.0,
        "dy0": 3.0,
    },
    {
        "id": "2",
        "title": "Repeated real: y'' + 4y' + 4y = 0,  y(0) = 1, y'(0) = 0",
        "a": 1.0,
        "b": 4.0,
        "c": 4.0,
        "f_expr": sp.Integer(0),
        "x0": 0.0,
        "y0": 1.0,
        "dy0": 0.0,
    },
    {
        "id": "3",
        "title": "Complex conjugate: y'' + 2y' + 5y = 10,  y(0) = 0, y'(0) = 0",
        "a": 1.0,
        "b": 2.0,
        "c": 5.0,
        "f_expr": sp.Integer(10),
        "x0": 0.0,
        "y0": 0.0,
        "dy0": 0.0,
    },
]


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


def classify_characteristic(a: float, b: float, c: float) -> dict[str, Any]:
    """Classify a*r^2 + b*r + c = 0 by discriminant D = b^2 - 4*a*c."""
    if a == 0.0:
        raise ValueError("Leading coefficient 'a' cannot be zero for a 2nd-order ODE.")

    discriminant = float(b**2 - 4.0 * a * c)
    a_s, b_s, c_s = _to_sympy_num(a), _to_sympy_num(b), _to_sympy_num(c)
    disc_s = b_s**2 - 4 * a_s * c_s

    if abs(discriminant) <= 1e-12:
        case = "repeated_real"
        root: Any = sp.simplify(-b_s / (2 * a_s))
        roots: list[sp.Expr] = [root, root]
    else:
        case = "distinct_real" if discriminant > 0.0 else "complex_conjugate"
        sqrt_d = sp.sqrt(disc_s)
        r1: Any = sp.simplify((-b_s + sqrt_d) / (2 * a_s))
        r2: Any = sp.simplify((-b_s - sqrt_d) / (2 * a_s))
        roots = [r1, r2]

    return {
        "a": float(a),
        "b": float(b),
        "c": float(c),
        "discriminant": discriminant,
        "case": case,
        "roots": roots,
    }


def check_substitution(
    a: float,
    b: float,
    c: float,
    f_expr: sp.Expr,
    sol_expr: sp.Expr,
    x: sp.Symbol,
) -> tuple[sp.Expr, bool]:
    """Substitute sol_expr into a*y'' + b*y' + c*y - f(x) and verify residual == 0."""
    a_s, b_s, c_s = _to_sympy_num(a), _to_sympy_num(b), _to_sympy_num(c)
    raw = a_s * sp.diff(sol_expr, x, 2) + b_s * sp.diff(sol_expr, x) + c_s * sol_expr - f_expr
    residual: sp.Expr = sp.simplify(raw)
    if residual == sp.S.Zero or residual.equals(0):
        return sp.S.Zero, True
    return residual, False


def solve_second_order(
    a: float,
    b: float,
    c: float,
    f_expr: sp.Expr,
    x0: float | None = None,
    y0: float | None = None,
    dy0: float | None = None,
) -> dict[str, Any]:
    """Solve a*y'' + b*y' + c*y = f(x) with optional IVP y(x0)=y0, y'(x0)=dy0."""
    if not isinstance(f_expr, sp.Expr):
        raise ValueError("Forcing term f_expr must be a SymPy expression.")
    unknown_syms = f_expr.free_symbols - {X_SYM}
    if unknown_syms:
        bad = ", ".join(sorted(str(s) for s in unknown_syms))
        raise ValueError(f"Forcing term f(x) contains unknown symbol(s): {bad}.")

    classification = classify_characteristic(a, b, c)
    a_s, b_s, c_s = _to_sympy_num(a), _to_sympy_num(b), _to_sympy_num(c)

    x = X_SYM
    y = sp.Function("y")
    y_x = y(x)
    ode: Any = sp.Eq(
        a_s * sp.diff(y_x, x, 2) + b_s * sp.diff(y_x, x) + c_s * y_x,
        f_expr,
        evaluate=False,
    )

    general_raw: Any = sp.dsolve(ode, y_x)
    general_sol: Any = general_raw[0] if isinstance(general_raw, list) else general_raw

    particular_sol: Any = None
    if x0 is not None and y0 is not None and dy0 is not None:
        x0_s, y0_s, dy0_s = _to_sympy_num(x0), _to_sympy_num(y0), _to_sympy_num(dy0)
        ics = {y(x0_s): y0_s, sp.diff(y_x, x).subs(x, x0_s): dy0_s}
        part_raw: Any = sp.dsolve(ode, y_x, ics=ics)
        particular_sol = part_raw[0] if isinstance(part_raw, list) else part_raw

    target_rhs = particular_sol.rhs if particular_sol is not None else general_sol.rhs
    residual, is_valid = check_substitution(a, b, c, f_expr, target_rhs, x)

    return {
        "classification": classification,
        "ode": ode,
        "general_sol": general_sol,
        "particular_sol": particular_sol,
        "residual": residual,
        "is_valid": is_valid,
    }


# ---------------------------------------------------------------------------
# Interactive CLI (bottom half)
# ---------------------------------------------------------------------------

def _display_solution(
    a: float,
    b: float,
    c: float,
    f_expr: sp.Expr,
    x0: float | None,
    y0: float | None,
    dy0: float | None,
    *,
    echo_eq: bool = True,
) -> None:
    """Solve and print characteristic analysis, solutions, and verification."""
    if echo_eq:
        print(f"Equation: {format_second_order_ode(a, b, c, f_expr)}")
    if x0 is not None and y0 is not None and dy0 is not None:
        x0_s, y0_s, dy0_s = format_number(x0), format_number(y0), format_number(dy0)
        ic_text = f"y({x0_s}) = {y0_s},  y'({x0_s}) = {dy0_s}"
        print(f"Initial conditions: {style_math(ic_text)}")

    res = solve_second_order(a, b, c, f_expr, x0=x0, y0=y0, dy0=dy0)
    cls = res["classification"]
    roots_str = ",  ".join(f"r{i} = {r}" for i, r in enumerate(cls["roots"], start=1))

    print_table(
        ["Property", "Value"],
        [
            ["Discriminant D = b^2 - 4ac", format_number(cls["discriminant"])],
            ["Classification", f"{_CASE_LABELS[cls['case']]} [{cls['case']}]"],
            ["Characteristic Roots", roots_str],
        ],
        title="Characteristic Equation Summary",
    )

    gen = res["general_sol"]
    sol_lines = [f"General solution:    {style_math(f'{gen.lhs} = {gen.rhs}')}"]
    if res["particular_sol"] is not None:
        part = res["particular_sol"]
        sol_lines.append(f"Particular solution: {style_math(f'{part.lhs} = {part.rhs}')}")
    print_step(1, "Solution", "\n".join(sol_lines))

    print_step(2, "Substitution Check")
    if res["is_valid"]:
        print(style_success(f"    LHS - RHS = {res['residual']}  [VERIFIED: LHS - RHS == 0]"))
    else:
        print(style_warning(f"    LHS - RHS = {res['residual']}  [NOT ZERO]"))


def run_cli() -> None:
    """Interactive CLI workflow for Part B (2nd-Order Constant-Coefficient ODEs)."""
    menu: dict[str, str] = {"0": "Enter custom ODE:  a*y'' + b*y' + c*y = f(x)"}
    for preset in PRESETS:
        menu[preset["id"]] = f"Preset — {preset['title']}"

    while True:
        print_header("Part B: 2nd-Order Constant-Coefficient ODE Solver")
        try:
            choice = read_choice("Select mode or preset (b=back, q=quit)", menu)
        except BackRequested:
            print("Returning to previous menu.")
            return
        except CancelRequested:
            print("Part B cancelled.")
            return

        try:
            if choice == "0":
                print(style_muted("  Example: for y'' - 3y' + 2y = 10, enter a=1, b=-3, c=2, f(x)=10 (use * and **)."))
                a = read_float("Coefficient a " + style_muted("(of y'', non-zero, e.g. 1)"), allow_zero=False)
                b = read_float("Coefficient b " + style_muted("(of y', e.g. -3)"), default=0.0)
                c = read_float("Coefficient c " + style_muted("(of y, e.g. 2)"), default=0.0)
                f_expr = read_expr(
                    "Forcing term f(x) " + style_muted("(e.g. 0, 10, exp(-x), or sin(x))"),
                    {"x": X_SYM},
                    default="0",
                )
                print(f"Equation: {format_second_order_ode(a, b, c, f_expr)}")

                x0: float | None = None
                y0: float | None = None
                dy0: float | None = None
                if read_yes_no("Apply initial conditions y(x0) and y'(x0)?", default=False):
                    print(style_muted("  Example: x0 = 0, y(0) = 2, y'(0) = 3"))
                    x0 = read_float("Initial point x0 " + style_muted("(e.g. 0)"), default=0.0)
                    x0_s = format_number(x0)
                    y0 = read_float(f"Initial value y({x0_s}) " + style_muted(f"(e.g. y({x0_s}) = 2)"))
                    dy0 = read_float(f"Initial derivative y'({x0_s}) " + style_muted(f"(e.g. y'({x0_s}) = 3)"))
                print()
                _display_solution(a, b, c, f_expr, x0, y0, dy0, echo_eq=False)
            else:
                preset = next(p for p in PRESETS if p["id"] == choice)
                print()
                _display_solution(
                    preset["a"],
                    preset["b"],
                    preset["c"],
                    preset["f_expr"],
                    preset["x0"],
                    preset["y0"],
                    preset["dy0"],
                    echo_eq=True,
                )
        except BackRequested:
            print("Returning to Part B menu.")
            continue
        except CancelRequested:
            print("Part B cancelled.")
            return
        except Exception as exc:
            print(style_error(f"Could not solve ODE: {exc}"))

        try:
            if not read_yes_no("Solve another Part B ODE?", default=False):
                return
        except (BackRequested, CancelRequested):
            return


if __name__ == "__main__":
    run_cli()
