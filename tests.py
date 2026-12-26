"""Part E: Automated Verification Suite for GSU 07312 ODE Toolkit."""

from __future__ import annotations

from typing import Callable

import sympy as sp

from ai.io_helpers import (
    format_number,
    print_header,
    print_table,
    style_error,
    style_success,
)
import part_a
import part_b
import part_c
import part_d


# ---------------------------------------------------------------------------
# Individual test-case helpers (no input() or print())
# ---------------------------------------------------------------------------

def _test_part_a_separable() -> tuple[bool, str]:
    x, y = part_a.X_SYM, part_a.Y_SYM
    res = part_a.solve_first_order(2 * x * y, x, y, ics=(0, 1))
    part_sol = res["particular"]
    matches = part_sol is not None and sp.simplify(part_sol.rhs - sp.exp(x**2)) == 0
    ok = bool(res["is_valid"] and res["residual"] == 0 and matches)
    detail = f"y(x) = {part_sol.rhs}, LHS-RHS = {res['residual']}" if part_sol is not None else "no particular solution"
    return ok, detail


def _test_part_a_linear() -> tuple[bool, str]:
    x, y = part_a.X_SYM, part_a.Y_SYM
    res = part_a.solve_linear_if(sp.Integer(2), sp.exp(-x), x, y, ics=(0, 2))
    part_sol = res["particular"]
    expected = sp.exp(-x) + sp.exp(-2 * x)
    matches = part_sol is not None and sp.simplify(part_sol.rhs - expected) == 0
    ok = bool(res["is_valid"] and res["residual"] == 0 and matches)
    detail = f"y(x) = {part_sol.rhs}, LHS-RHS = {res['residual']}" if part_sol is not None else "no particular solution"
    return ok, detail


def _test_part_a_exact() -> tuple[bool, str]:
    x, y = part_a.X_SYM, part_a.Y_SYM
    M = 2 * x * y + 3
    N = x**2 + 4 * y
    res = part_a.solve_exact(M, N, x, y, ics=(1, 1))
    c_ok = sp.simplify(res["c_value"] - 6) == 0 if res["c_value"] is not None else False
    ok = bool(res["is_exact"] and c_ok and res["is_valid"])
    detail = f"dM/dy = dN/dx = {res['dM_dy']}, F(1,1) = {res['c_value']}"
    return ok, detail


def _test_part_b_distinct_real() -> tuple[bool, str]:
    res = part_b.solve_second_order(1.0, -3.0, 2.0, sp.Integer(0), x0=0.0, y0=2.0, dy0=3.0)
    case = res["classification"]["case"]
    ok = bool(case == "distinct_real" and res["is_valid"] and res["residual"] == 0)
    return ok, f"case={case}, LHS-RHS={res['residual']}"


def _test_part_b_repeated_real() -> tuple[bool, str]:
    res = part_b.solve_second_order(1.0, 4.0, 4.0, sp.Integer(0), x0=0.0, y0=1.0, dy0=0.0)
    case = res["classification"]["case"]
    ok = bool(case == "repeated_real" and res["is_valid"] and res["residual"] == 0)
    return ok, f"case={case}, LHS-RHS={res['residual']}"


def _test_part_b_complex_conjugate() -> tuple[bool, str]:
    res = part_b.solve_second_order(1.0, 2.0, 5.0, sp.Integer(10), x0=0.0, y0=0.0, dy0=0.0)
    case = res["classification"]["case"]
    ok = bool(case == "complex_conjugate" and res["is_valid"] and res["residual"] == 0)
    return ok, f"case={case}, LHS-RHS={res['residual']}"


def _test_part_c_cooling() -> tuple[bool, str]:
    res = part_c.solve_part_c()
    k = float(res["k"])
    t_end_val = float(res["exact_end"])
    runs = res["runs"]

    euler_by_h = {r["h"]: r["max_err"] for r in runs if r["method"] == "Euler"}
    rk4_by_h = {r["h"]: r["max_err"] for r in runs if r["method"] == "RK4"}
    rk4_beats_euler = all(rk4_by_h[h] < euler_by_h[h] for h in (res["h1"], res["h2"]))

    ok = (
        abs(k - 0.0619) < 1e-3
        and abs(t_end_val - 35.1) < 0.15
        and rk4_beats_euler
    )
    detail = f"k={format_number(k, 4)}, T(30)={format_number(t_end_val, 2)}, RK4<Euler"
    return ok, detail


def _test_part_d_laplace() -> tuple[bool, str]:
    res = part_d.solve_laplace_ivp()
    ok = bool(res["y_inf"] == 1 and res["is_valid"] and res["residual"] == 0)
    return ok, f"lim={res['y_inf']}, LHS-RHS={res['residual']}"


TEST_CASES: list[tuple[str, str, Callable[[], tuple[bool, str]]]] = [
    ("Part A", "Separable IVP: dy/dx = 2xy, y(0)=1", _test_part_a_separable),
    ("Part A", "Linear IVP: y' + 2y = e^(-x), y(0)=2", _test_part_a_linear),
    ("Part A", "Exact: (2xy+3)dx + (x^2+4y)dy = 0", _test_part_a_exact),
    ("Part B", "Distinct real: y'' - 3y' + 2y = 0", _test_part_b_distinct_real),
    ("Part B", "Repeated real: y'' + 4y' + 4y = 0", _test_part_b_repeated_real),
    ("Part B", "Complex conjugate: y'' + 2y' + 5y = 10", _test_part_b_complex_conjugate),
    ("Part C", "Newton cooling: T_env=25, T(0)=90, T(10)=60", _test_part_c_cooling),
    ("Part D", "Laplace IVP: y'' + 3y' + 2y = 2", _test_part_d_laplace),
]


# ---------------------------------------------------------------------------
# Suite runner & CLI entry point
# ---------------------------------------------------------------------------

def run_tests() -> bool:
    """Run all automated verification tests, print a table, and return True if all pass."""
    rows: list[list[str]] = []
    passed_count = 0

    for idx, (module_name, label, test_fn) in enumerate(TEST_CASES, start=1):
        try:
            passed, detail = test_fn()
        except Exception as exc:
            passed, detail = False, f"Error: {exc}"

        if passed:
            passed_count += 1
            status = style_success("PASS")
        else:
            status = style_error("FAIL")
        rows.append([str(idx), module_name, label, status, detail])

    print_table(
        ["#", "Module", "Test Case", "Status", "Detail"],
        rows,
        alignments=["r", "l", "l", "c", "l"],
        title="Automated Verification Results",
    )

    total = len(TEST_CASES)
    all_passed = passed_count == total
    summary = f"Summary: {passed_count}/{total} passed"
    print(style_success(summary) if all_passed else style_error(summary))
    return all_passed


def run_cli() -> bool:
    """CLI entry point for Part E verification suite."""
    print_header("Part E: Automated Verification Suite")
    return run_tests()


if __name__ == "__main__":
    run_cli()
