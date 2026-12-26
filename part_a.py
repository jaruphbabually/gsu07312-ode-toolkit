"""Part A: First-Order ODE Solvers (Separable, Homogeneous, Exact, Linear)."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import sympy as sp

from ai.io_helpers import (
    BackRequested,
    CancelRequested,
    print_header,
    print_step,
    read_choice,
    read_expr,
    read_pair,
    read_yes_no,
    style_error,
    style_math,
    style_muted,
    style_success,
    style_warning,
)

X_SYM = sp.Symbol("x", real=True)
Y_SYM = sp.Symbol("y", real=True)

WORKED_EXAMPLES: List[Dict[str, Any]] = [
    {
        "id": "1",
        "kind": "separable",
        "title": "Separable: dy/dx = 2*x*y, y(0) = 1",
        "rhs": 2 * X_SYM * Y_SYM,
        "ics": (0, 1),
    },
    {
        "id": "2",
        "kind": "homogeneous",
        "title": "Homogeneous: dy/dx = (x + y)/x, y(1) = 2",
        "rhs": (X_SYM + Y_SYM) / X_SYM,
        "ics": (1, 2),
    },
    {
        "id": "3",
        "kind": "exact",
        "title": "Exact: (2*x*y + 3) dx + (x**2 + 4*y) dy = 0, y(1) = 1",
        "M": 2 * X_SYM * Y_SYM + 3,
        "N": X_SYM**2 + 4 * Y_SYM,
        "ics": (1, 1),
    },
    {
        "id": "4",
        "kind": "linear",
        "title": "Linear: dy/dx + 2*y = exp(-x), y(0) = 2",
        "P": sp.Integer(2),
        "Q": sp.exp(-X_SYM),
        "ics": (0, 2),
    },
]


# ---------------------------------------------------------------------------
# Pure SymPy solver functions (no input() or print())
# ---------------------------------------------------------------------------

def _to_sympy_val(val: Any) -> Any:
    """Convert numeric inputs cleanly to exact SymPy values when possible."""
    if isinstance(val, sp.Expr):
        return val
    if isinstance(val, float) and val.is_integer():
        return sp.Integer(int(val))
    return sp.nsimplify(val, rational=False)


def _is_zero(expr: Any) -> bool:
    """Safely check whether a SymPy expression simplifies to zero."""
    return bool(expr == 0 or (isinstance(expr, sp.Expr) and expr.equals(0)))


def _first_solution(sol: Any) -> Any:
    """Extract a single Eq from a dsolve return value (Eq or list of Eqs)."""
    if isinstance(sol, list):
        if not sol:
            raise ValueError("SymPy could not find a closed-form solution.")
        return sol[0]
    return sol


def check_substitution(
    ode_lhs: Any,
    ode_rhs: Any,
    y_func: Any,
    sol_expr: Any,
    x: sp.Symbol,
) -> Tuple[Any, bool]:
    """Substitute a candidate solution into LHS - RHS and check if residual == 0."""
    diff_eq = ode_lhs - ode_rhs

    if isinstance(sol_expr, sp.Eq):
        if sol_expr.lhs == y_func:
            candidate = sol_expr.rhs
            residual = sp.simplify(diff_eq.subs(y_func, candidate).doit())
        elif sol_expr.rhs == y_func:
            candidate = sol_expr.lhs
            residual = sp.simplify(diff_eq.subs(y_func, candidate).doit())
        else:
            # Implicit solution F(x, y) = C -> dy/dx = -(dF/dx) / (dF/dy)
            lhs_expr: Any = sol_expr.lhs
            rhs_expr: Any = sol_expr.rhs
            F_expr: Any = lhs_expr - rhs_expr
            tmp_y = sp.Dummy("y")
            if F_expr.has(y_func):
                F_sub = F_expr.subs(y_func, tmp_y)
            else:
                y_name = getattr(y_func.func, "__name__", "y")
                matches = [s for s in F_expr.free_symbols if str(s) == y_name]
                F_sub = F_expr.subs(matches[0], tmp_y) if matches else F_expr
            dF_dx = sp.diff(F_sub, x)
            dF_dy = sp.diff(F_sub, tmp_y)
            if _is_zero(dF_dy):
                return sp.nan, False
            dy_dx = (-dF_dx / dF_dy).subs(tmp_y, y_func)
            residual = sp.simplify(diff_eq.subs(sp.Derivative(y_func, x), dy_dx))
    else:
        residual = sp.simplify(diff_eq.subs(y_func, sol_expr).doit())

    is_valid = _is_zero(residual)
    if is_valid:
        residual = sp.Integer(0)
    return residual, is_valid


def solve_first_order(
    rhs_expr: sp.Expr,
    x: sp.Symbol,
    y_sym: sp.Symbol,
    ics: Optional[Tuple[Any, Any]] = None,
) -> Dict[str, Any]:
    """Solve dy/dx = rhs_expr via SymPy dsolve, with optional IVP and verification."""
    y_func = sp.Function(y_sym.name)(x)
    ode_lhs = sp.Derivative(y_func, x)
    ode_rhs = rhs_expr.subs(y_sym, y_func)
    ode = sp.Eq(ode_lhs, ode_rhs)

    hint: Optional[str] = None
    try:
        hints = sp.classify_ode(ode, y_func)
        if isinstance(hints, tuple) and hints:
            hint = str(hints[0])
    except Exception:
        hint = None

    general_sol: Any = _first_solution(sp.dsolve(ode, y_func))
    particular_sol: Any = None

    if ics is not None:
        x0, y0 = _to_sympy_val(ics[0]), _to_sympy_val(ics[1])
        try:
            particular_sol = _first_solution(
                sp.dsolve(ode, y_func, ics={y_func.subs(x, x0): y0})
            )
        except Exception:
            # Fallback: solve general solution constant directly from (x0, y0)
            c_syms = sorted(
                general_sol.free_symbols - {x} - rhs_expr.free_symbols,
                key=str,
            )
            if not c_syms:
                raise
            c_sym = c_syms[0]
            eq_ic = (general_sol.lhs - general_sol.rhs).subs({y_func: y0, x: x0})
            c_vals = sp.solve(eq_ic, c_sym)
            if not isinstance(c_vals, list) or not c_vals:
                raise ValueError(f"Could not satisfy initial condition y({x0}) = {y0}.")
            particular_sol = sp.Eq(
                sp.simplify(general_sol.lhs.subs(c_sym, c_vals[0])),
                sp.simplify(general_sol.rhs.subs(c_sym, c_vals[0])),
                evaluate=False,
            )

    target = particular_sol if particular_sol is not None else general_sol
    residual, is_valid = check_substitution(ode_lhs, ode_rhs, y_func, target, x)

    return {
        "ode": ode,
        "hint": hint,
        "y_func": y_func,
        "general": general_sol,
        "particular": particular_sol,
        "residual": residual,
        "is_valid": is_valid,
    }


def solve_exact(
    M: sp.Expr,
    N: sp.Expr,
    x: sp.Symbol,
    y_sym: sp.Symbol,
    ics: Optional[Tuple[Any, Any]] = None,
) -> Dict[str, Any]:
    """Solve an exact ODE M(x, y) dx + N(x, y) dy = 0 by potential integration."""
    dM_dy: Any = sp.simplify(sp.diff(M, y_sym))
    dN_dx: Any = sp.simplify(sp.diff(N, x))
    exact_diff = sp.simplify(dM_dy - dN_dx)
    is_exact = _is_zero(exact_diff)

    if not is_exact:
        return {
            "is_exact": False,
            "dM_dy": dM_dy,
            "dN_dx": dN_dx,
            "potential": None,
            "general": None,
            "particular": None,
            "c_value": None,
            "residual": None,
            "is_valid": False,
        }

    int_M: Any = sp.integrate(M, x)
    g_prime = sp.simplify(N - sp.diff(int_M, y_sym))
    g_y: Any = sp.integrate(g_prime, y_sym)
    potential: Any = sp.simplify(int_M + g_y)

    c_sym = sp.Symbol("C")
    general_sol: Any = sp.Eq(potential, c_sym, evaluate=False)
    particular_sol: Any = None
    c_val: Any = None

    if ics is not None:
        x0, y0 = _to_sympy_val(ics[0]), _to_sympy_val(ics[1])
        c_val = sp.simplify(potential.subs({x: x0, y_sym: y0}))
        particular_sol = sp.Eq(potential, c_val, evaluate=False)

    y_func = sp.Function(y_sym.name)(x)
    ode_lhs = sp.Add(
        M.subs(y_sym, y_func),
        sp.Mul(N.subs(y_sym, y_func), sp.Derivative(y_func, x)),
    )
    ode_rhs = sp.Integer(0)
    target = particular_sol if particular_sol is not None else general_sol
    residual, is_valid = check_substitution(ode_lhs, ode_rhs, y_func, target, x)

    return {
        "is_exact": True,
        "dM_dy": dM_dy,
        "dN_dx": dN_dx,
        "potential": potential,
        "general": general_sol,
        "particular": particular_sol,
        "c_value": c_val,
        "residual": residual,
        "is_valid": is_valid,
    }


def solve_linear_if(
    P: sp.Expr,
    Q: sp.Expr,
    x: sp.Symbol,
    y_sym: sp.Symbol,
    ics: Optional[Tuple[Any, Any]] = None,
) -> Dict[str, Any]:
    """Solve linear ODE dy/dx + P(x)*y = Q(x) via integrating factor mu(x)."""
    y_func = sp.Function(y_sym.name)(x)
    ode_lhs = sp.Derivative(y_func, x) + P * y_func
    ode_rhs = Q

    mu: Any = sp.simplify(sp.exp(sp.integrate(P, x)))
    c_sym = sp.Symbol("C")
    rhs_integral: Any = sp.integrate(mu * Q, x)
    gen_expr: Any = sp.simplify((rhs_integral + c_sym) / mu)
    general_sol: Any = sp.Eq(y_func, gen_expr, evaluate=False)

    particular_sol: Any = None
    c_val: Any = None
    target_expr: Any = gen_expr

    if ics is not None:
        x0, y0 = _to_sympy_val(ics[0]), _to_sympy_val(ics[1])
        c_solutions = sp.solve(gen_expr.subs(x, x0) - y0, c_sym)
        if not isinstance(c_solutions, list) or not c_solutions:
            raise ValueError(f"Could not solve for constant C with y({x0}) = {y0}.")
        c_val = sp.simplify(c_solutions[0])
        target_expr = sp.simplify(gen_expr.subs(c_sym, c_val))
        particular_sol = sp.Eq(y_func, target_expr, evaluate=False)

    residual, is_valid = check_substitution(ode_lhs, ode_rhs, y_func, target_expr, x)

    return {
        "ode": sp.Eq(ode_lhs, ode_rhs),
        "P": P,
        "Q": Q,
        "mu": mu,
        "general": general_sol,
        "particular": particular_sol,
        "c_value": c_val,
        "residual": residual,
        "is_valid": is_valid,
    }


# ---------------------------------------------------------------------------
# Interactive CLI (bottom half)
# ---------------------------------------------------------------------------

def _format_eq(eq: Any) -> str:
    """Format a SymPy Eq cleanly as 'lhs = rhs'."""
    if isinstance(eq, sp.Eq):
        return style_math(f"{eq.lhs} = {eq.rhs}")
    return style_math(str(eq))


def _prompt_optional_ics() -> Optional[Tuple[float, float]]:
    """Ask if the user wants to apply an initial condition y(x0) = y0."""
    if read_yes_no("Apply initial condition y(x0) = y0?", default=False):
        print(style_muted("  Example: for x0 = 0, y(0) = 1, enter 0, 1"))
        return read_pair("Enter (x0, y0) " + style_muted("(e.g. 0, 1)"))
    return None


def _print_check(residual: Any, is_valid: bool) -> None:
    """Display the substitution verification result."""
    if is_valid:
        print(style_success(f"    LHS - RHS = {residual}  [VERIFIED: LHS - RHS == 0]"))
    else:
        print(style_warning(f"    LHS - RHS = {residual}  [NOT ZERO]"))


def _display_first_order(
    label: str, rhs: sp.Expr, ics: Optional[Tuple[Any, Any]], *, echo_eq: bool = True
) -> None:
    if echo_eq:
        print(f"Equation: {style_math(f'dy/dx = {rhs}')}")
    if ics is not None:
        print(f"Initial condition: {style_math(f'y({ics[0]}) = {ics[1]}')}")

    res = solve_first_order(rhs, X_SYM, Y_SYM, ics=ics)
    hint_text = res["hint"] or "standard first-order"
    print_step(1, f"Classification ({label})", f"SymPy hint: {hint_text}")

    sol_lines = [f"General solution:    {_format_eq(res['general'])}"]
    if res["particular"] is not None:
        sol_lines.append(f"Particular solution: {_format_eq(res['particular'])}")
    print_step(2, "Solution", "\n".join(sol_lines))

    print_step(3, "Substitution Check")
    _print_check(res["residual"], res["is_valid"])


def _display_exact(
    M: sp.Expr, N: sp.Expr, ics: Optional[Tuple[Any, Any]], *, echo_eq: bool = True
) -> None:
    if echo_eq:
        print(f"Equation: {style_math(f'({M}) dx + ({N}) dy = 0')}")
    if ics is not None:
        print(f"Initial condition: {style_math(f'y({ics[0]}) = {ics[1]}')}")

    res = solve_exact(M, N, X_SYM, Y_SYM, ics=ics)
    status = "EXACT (dM/dy == dN/dx)" if res["is_exact"] else "NOT EXACT (dM/dy != dN/dx)"
    print_step(
        1,
        "Exactness Test",
        f"dM/dy = {res['dM_dy']}\ndN/dx = {res['dN_dx']}\nResult: {status}",
    )
    if not res["is_exact"]:
        print(style_warning("This ODE is not exact; an integrating factor is needed."))
        return

    print_step(2, "Potential Function F(x, y)", f"F(x, y) = {style_math(str(res['potential']))}")

    sol_lines = [f"General solution:    {_format_eq(res['general'])}"]
    if res["particular"] is not None:
        sol_lines.append(f"Particular solution: {_format_eq(res['particular'])}  (C = {res['c_value']})")
    print_step(3, "Solution", "\n".join(sol_lines))

    print_step(4, "Substitution Check")
    _print_check(res["residual"], res["is_valid"])


def _display_linear(
    P: sp.Expr, Q: sp.Expr, ics: Optional[Tuple[Any, Any]], *, echo_eq: bool = True
) -> None:
    if echo_eq:
        print(f"Equation: {style_math(f'dy/dx + ({P})*y = {Q}')}")
    if ics is not None:
        print(f"Initial condition: {style_math(f'y({ics[0]}) = {ics[1]}')}")

    res = solve_linear_if(P, Q, X_SYM, Y_SYM, ics=ics)
    print_step(1, "Standard Form", f"P(x) = {res['P']},  Q(x) = {res['Q']}")
    print_step(2, "Integrating Factor", f"mu(x) = exp(integral(P(x) dx)) = {style_math(str(res['mu']))}")

    sol_lines = [f"General solution:    {_format_eq(res['general'])}"]
    if res["particular"] is not None:
        sol_lines.append(f"Particular solution: {_format_eq(res['particular'])}  (C = {res['c_value']})")
    print_step(3, "Solution", "\n".join(sol_lines))

    print_step(4, "Substitution Check")
    _print_check(res["residual"], res["is_valid"])


def _run_worked_example() -> None:
    ex_menu = {ex["id"]: ex["title"] for ex in WORKED_EXAMPLES}
    pick = read_choice("Choose a lecture-note example (b=back, q=quit)", ex_menu)
    ex = next(item for item in WORKED_EXAMPLES if item["id"] == pick)
    print()
    if ex["kind"] == "separable":
        _display_first_order("Variable Separable", ex["rhs"], ex["ics"])
    elif ex["kind"] == "homogeneous":
        _display_first_order("Homogeneous", ex["rhs"], ex["ics"])
    elif ex["kind"] == "exact":
        _display_exact(ex["M"], ex["N"], ex["ics"])
    else:
        _display_linear(ex["P"], ex["Q"], ex["ics"])


def run_cli() -> None:
    """Interactive CLI workflow for Part A (First-Order ODEs)."""
    menu = {
        "1": "Variable separable:  dy/dx = f(x, y)",
        "2": "Homogeneous:         dy/dx = F(y/x)",
        "3": "Exact:               M(x, y) dx + N(x, y) dy = 0",
        "4": "Linear first-order:  dy/dx + P(x)*y = Q(x)",
        "5": "Run a pre-loaded lecture-note example (4 examples)",
    }
    xy_vars = {"x": X_SYM, "y": Y_SYM}
    x_vars = {"x": X_SYM}

    while True:
        print_header("Part A: First-Order ODE Solver")
        try:
            choice = read_choice("Select ODE type (b=back, q=quit)", menu)
        except BackRequested:
            print("Returning to previous menu.")
            return
        except CancelRequested:
            print("Part A cancelled.")
            return

        try:
            if choice == "1":
                print(style_muted("  Example: enter 2*x*y or (x + 1)/y**2 (use * for multiply, ** for powers)."))
                rhs = read_expr("Enter RHS f(x, y) for dy/dx = f(x, y)", xy_vars)
                print(f"Equation: {style_math(f'dy/dx = {rhs}')}")
                ics = _prompt_optional_ics()
                print()
                _display_first_order("Variable Separable", rhs, ics, echo_eq=False)
            elif choice == "2":
                print(style_muted("  Example: enter (x + y)/x or (x**2 + y**2)/(x*y) (use * for multiply, ** for powers)."))
                rhs = read_expr("Enter RHS F(y/x) for dy/dx = F(y/x)", xy_vars)
                print(f"Equation: {style_math(f'dy/dx = {rhs}')}")
                ics = _prompt_optional_ics()
                print()
                _display_first_order("Homogeneous", rhs, ics, echo_eq=False)
            elif choice == "3":
                print(style_muted("  Format: M(x, y) dx + N(x, y) dy = 0 (use * for multiply, ** for powers)."))
                M = read_expr("Enter M(x, y) " + style_muted("(dx term, e.g. 2*x*y + 3)"), xy_vars)
                N = read_expr("Enter N(x, y) " + style_muted("(dy term, e.g. x**2 + 4*y)"), xy_vars)
                print(f"Equation: {style_math(f'({M}) dx + ({N}) dy = 0')}")
                ics = _prompt_optional_ics()
                print()
                _display_exact(M, N, ics, echo_eq=False)
            elif choice == "4":
                print(style_muted("  Format: dy/dx + P(x)*y = Q(x)  (P(x) multiplies y; Q(x) is the RHS)."))
                P = read_expr("Enter P(x) " + style_muted("(coeff of y, e.g. 2 or 1/x)"), x_vars)
                Q = read_expr("Enter Q(x) " + style_muted("(RHS, e.g. exp(-x) or x**2)"), x_vars)
                print(f"Equation: {style_math(f'dy/dx + ({P})*y = {Q}')}")
                ics = _prompt_optional_ics()
                print()
                _display_linear(P, Q, ics, echo_eq=False)
            else:
                _run_worked_example()
        except BackRequested:
            print("Returning to Part A menu.")
            continue
        except CancelRequested:
            print("Part A cancelled.")
            return
        except Exception as exc:
            print(style_error(f"Could not solve ODE: {exc}"))

        try:
            if not read_yes_no("Solve another Part A ODE?", default=False):
                return
        except (BackRequested, CancelRequested):
            return


if __name__ == "__main__":
    run_cli()
