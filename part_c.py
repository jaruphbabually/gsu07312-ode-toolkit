"""Part C: Newton's Law of Cooling — analytical, Euler, and RK4 comparison."""

from __future__ import annotations

import math
from typing import Any, Callable, Dict, List, Sequence, Tuple

from ai.io_helpers import (
    BackRequested, CancelRequested, format_number, print_header,
    print_step, print_table, read_float, read_yes_no, style_muted,
)
from ai.plotting import plot_curves

DEFAULTS = dict(t0=0.0, T0=90.0, t1=10.0, T1=60.0, T_env=25.0, t_end=30.0, h1=2.0, h2=0.5)


def solve_cooling_rate(t0: float, T0: float, t1: float, T1: float, T_env: float) -> float:
    """Compute cooling constant k (min^-1) from two temperature readings."""
    if t1 <= t0:
        raise ValueError("Observation time t1 must be greater than t0.")
    d0, d1 = T0 - T_env, T1 - T_env
    if d0 == 0.0 or d1 == 0.0 or d0 * d1 <= 0.0:
        raise ValueError("T0 and T1 must lie strictly on the same side of T_env.")
    if abs(d1) >= abs(d0):
        raise ValueError("T1 must be closer to T_env than T0 so that k > 0.")
    return -math.log(d1 / d0) / (t1 - t0)


def exact_temperature(t: float, t0: float, T0: float, T_env: float, k: float) -> float:
    """Analytical solution T(t) = T_env + (T0 - T_env) * exp(-k * (t - t0))."""
    return T_env + (T0 - T_env) * math.exp(-k * (t - t0))


def cooling_rhs(T: float, T_env: float, k: float) -> float:
    """ODE right-hand side dT/dt = -k * (T - T_env)."""
    return -k * (T - T_env)


def _rk4_step(f: Callable[[float, float], float], t: float, y: float, h: float) -> float:
    k1 = f(t, y)
    k2 = f(t + 0.5 * h, y + 0.5 * h * k1)
    k3 = f(t + 0.5 * h, y + 0.5 * h * k2)
    k4 = f(t + h, y + h * k3)
    return y + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


def euler(f: Callable[[float, float], float], t0: float, y0: float, h: float, t_end: float) -> Tuple[List[float], List[float]]:
    """Explicit Euler solver using t_i = t0 + i * h to avoid float drift."""
    if h <= 0.0 or t_end < t0:
        raise ValueError("Require h > 0 and t_end >= t0.")
    n = int(math.floor((t_end - t0) / h + 1e-12))
    ts, ys, y = [t0], [y0], y0
    for i in range(n):
        y = y + h * f(t0 + i * h, y)
        ts.append(t0 + (i + 1) * h)
        ys.append(y)
    rem = t_end - ts[-1]
    if rem > 1e-9:
        ts.append(t_end)
        ys.append(y + rem * f(ts[-2], y))
    return ts, ys


def rk4(f: Callable[[float, float], float], t0: float, y0: float, h: float, t_end: float) -> Tuple[List[float], List[float]]:
    """Classical 4th-order Runge-Kutta solver using t_i = t0 + i * h."""
    if h <= 0.0 or t_end < t0:
        raise ValueError("Require h > 0 and t_end >= t0.")
    n = int(math.floor((t_end - t0) / h + 1e-12))
    ts, ys, y = [t0], [y0], y0
    for i in range(n):
        y = _rk4_step(f, t0 + i * h, y, h)
        ts.append(t0 + (i + 1) * h)
        ys.append(y)
    rem = t_end - ts[-1]
    if rem > 1e-9:
        ts.append(t_end)
        ys.append(_rk4_step(f, ts[-2], y, rem))
    return ts, ys


def max_abs_error(ts: Sequence[float], ys: Sequence[float], exact_fn: Callable[[float], float]) -> float:
    """Return max |y_num(t) - y_exact(t)| across all grid points."""
    return max(abs(y - exact_fn(t)) for t, y in zip(ts, ys))


def solve_part_c(
    t0: float = 0.0, T0: float = 90.0, t1: float = 10.0, T1: float = 60.0,
    T_env: float = 25.0, t_end: float = 30.0, h1: float = 2.0, h2: float = 0.5, exact_points: int = 200,
) -> Dict[str, Any]:
    """Run analytical, Euler, and RK4 solutions for step sizes h1 and h2."""
    if t_end <= t0:
        raise ValueError("Target time t_end must be greater than t0.")
    k = solve_cooling_rate(t0, T0, t1, T1, T_env)
    exact_fn = lambda t: exact_temperature(t, t0, T0, T_env, k)
    rhs_fn = lambda _t, T: cooling_rhs(T, T_env, k)
    dt = (t_end - t0) / max(exact_points - 1, 1)
    exact_ts = [t0 + i * dt for i in range(exact_points)]
    exact_ys = [exact_fn(t) for t in exact_ts]
    exact_end = exact_fn(t_end)

    runs = []
    for method, solver in (("Euler", euler), ("RK4", rk4)):
        for h in (h1, h2):
            ts, ys = solver(rhs_fn, t0, T0, h, t_end)
            runs.append({"method": method, "h": h, "ts": ts, "ys": ys, "end_val": ys[-1],
                         "end_err": abs(ys[-1] - exact_end), "max_err": max_abs_error(ts, ys, exact_fn)})
    return {"k": k, "t0": t0, "T0": T0, "t1": t1, "T1": T1, "T_env": T_env, "t_end": t_end,
            "h1": h1, "h2": h2, "exact_ts": exact_ts, "exact_ys": exact_ys, "exact_end": exact_end, "runs": runs}


def run_cli() -> None:
    """Interactive CLI workflow for Part C (Newton's Law of Cooling)."""
    print_header("Part C: Newton's Law of Cooling")
    print("Model: dT/dt = -k * (T - T_env)")
    print("Assumptions: constant ambient T_env, uniform object temperature, rate proportional to (T - T_env).")
    try:
        if read_yes_no("Use defaults (T_env=25°C, T(0)=90°C, T(10)=60°C, T(30), h=2.0 & 0.5)?", default=True):
            res = solve_part_c()
        else:
            print(style_muted("  Example: t0=0, T_env=25, T(0)=90, t1=10, T(10)=60, t_end=30, h1=2.0, h2=0.5"))
            t0 = read_float("Initial time t0 (min) " + style_muted("(e.g. 0)"), default=DEFAULTS["t0"])
            T_env = read_float("Ambient temperature T_env (°C) " + style_muted("(e.g. 25)"), default=DEFAULTS["T_env"])
            T0 = read_float(f"Initial temperature T({format_number(t0)}) (°C) " + style_muted("(e.g. 90)"), default=DEFAULTS["T0"])
            t1 = read_float("Calibration time t1 (min) " + style_muted("(e.g. 10)"), default=DEFAULTS["t1"], min_val=t0 + 1e-6)
            T1 = read_float(f"Calibration temperature T({format_number(t1)}) (°C) " + style_muted("(e.g. 60)"), default=DEFAULTS["T1"])
            t_end = read_float("Target time t_end (min) " + style_muted("(e.g. 30)"), default=DEFAULTS["t_end"], min_val=t0 + 1e-6)
            h1 = read_float("Coarse step size h1 (min) " + style_muted("(e.g. 2.0)"), default=DEFAULTS["h1"], min_val=1e-6)
            h2 = read_float("Fine step size h2 (min) " + style_muted("(e.g. 0.5)"), default=DEFAULTS["h2"], min_val=1e-6)
            res = solve_part_c(t0=t0, T0=T0, t1=t1, T1=T1, T_env=T_env, t_end=t_end, h1=h1, h2=h2)
    except (BackRequested, CancelRequested) as exc:
        print("Returning to previous menu." if isinstance(exc, BackRequested) else "Part C cancelled.")
        return
    except ValueError as exc:
        print(f"Input error: {exc}")
        return

    t_end_s = format_number(res["t_end"])
    print_step(1, "Analytical Solution", (
        f"k = {format_number(res['k'], 6)} min^-1\n"
        f"Exact T({t_end_s} min) = {format_number(res['exact_end'], 4, trim_zeros=False)} °C"
    ))
    rows = [[r["method"], format_number(r["h"]), format_number(r["end_val"], 4, trim_zeros=False),
             format_number(r["end_err"], 6), format_number(r["max_err"], 6)] for r in res["runs"]]
    print_table(["Method", "h (min)", f"T({t_end_s}) (°C)", "End |Err| (°C)", "Max |Err| (°C)"], rows, title="Numerical Comparison")

    verb = "cools" if res["T0"] > res["T_env"] else "warms"
    print(f"Interpretation: The object {verb} fastest initially and approaches T_env = {format_number(res['T_env'])} °C exponentially. "
          "Smaller h cuts Euler error ~linearly (O(h)), while RK4 (O(h^4)) stays near-exact even at larger h.")

    styles = [("--", "o"), (":", "s"), ("-.", "^"), ("--", "d")]
    curves: List[Dict[str, Any]] = [{"x": res["exact_ts"], "y": res["exact_ys"], "label": "Exact Analytical", "linewidth": 2.0}]
    for r, (ls, mk) in zip(res["runs"], styles):
        curves.append({"x": r["ts"], "y": r["ys"], "label": f"{r['method']} (h={format_number(r['h'])} min)",
                       "linestyle": ls, "marker": mk if len(r["ts"]) <= 25 else None})
    out_path = plot_curves(curves, "Newton's Law of Cooling: Exact vs Euler & RK4",
                           "Time t (min)", "Temperature T (°C)", "outputs/part_c_cooling.png", show_grid=True)
    print(f"Saved plot to {out_path}")


if __name__ == "__main__":
    run_cli()
