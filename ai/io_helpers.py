"""Shared CLI input, formatting, and table helpers for gsu07312-ode-toolkit.

Uses the Python standard library only, plus SymPy strictly for parsing
user-entered mathematical expressions in ``read_expr``.
"""

from __future__ import annotations

from fractions import Fraction
import math
import re
import sys
from typing import Mapping, Optional, Sequence, Tuple, Union

import sympy as sp
from sympy.parsing.sympy_parser import (
    convert_xor,
    implicit_multiplication_application,
    parse_expr,
    standard_transformations,
)

# ---------------------------------------------------------------------------
# Terminal capability & mode flags
# ---------------------------------------------------------------------------

def _detect_ascii_mode() -> bool:
    """Return True when stdout encoding is known to be non-UTF-8."""
    encoding = getattr(sys.stdout, "encoding", None)
    if not encoding:
        return False
    return "utf" not in encoding.lower()


ASCII_MODE: bool = _detect_ascii_mode()


def set_ascii_mode(enabled: bool) -> None:
    """Toggle plain-ASCII fallback mode for box drawing and symbols."""
    global ASCII_MODE
    ASCII_MODE = bool(enabled)


# ---------------------------------------------------------------------------
# Placeholder ANSI style helpers (to be themed in feat/ui-polish)
# ---------------------------------------------------------------------------

_ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;]*m")


def strip_ansi(text: str) -> str:
    """Remove ANSI escape sequences so display width calculations stay accurate."""
    return _ANSI_ESCAPE_RE.sub("", text)


def style_title(text: str) -> str:
    """Placeholder style for banner titles."""
    return str(text)


def style_heading(text: str) -> str:
    """Placeholder style for section headers."""
    return str(text)


def style_accent(text: str) -> str:
    """Placeholder style for highlighted labels or values."""
    return str(text)


def style_muted(text: str) -> str:
    """Placeholder style for secondary hints and subtitles."""
    return str(text)


def style_success(text: str) -> str:
    """Placeholder style for success messages."""
    return str(text)


def style_warning(text: str) -> str:
    """Placeholder style for warning messages."""
    return str(text)


def style_error(text: str) -> str:
    """Placeholder style for validation and runtime error messages."""
    return str(text)


def style_math(text: str) -> str:
    """Placeholder style for formatted equations and expressions."""
    return str(text)


# ---------------------------------------------------------------------------
# Navigation exceptions
# ---------------------------------------------------------------------------

class BackRequested(Exception):
    """Raised when the user enters 'b' to return to the previous menu."""


class CancelRequested(Exception):
    """Raised when the user enters 'q' (or sends EOF/Ctrl-C) to cancel/quit."""


# ---------------------------------------------------------------------------
# Internal input parsing helpers
# ---------------------------------------------------------------------------

_EXPR_TRANSFORMS = standard_transformations + (
    implicit_multiplication_application,
    convert_xor,
)

_PARSE_GLOBALS: dict[str, object] = {
    "__builtins__": {},
    "Symbol": sp.Symbol,
    "Integer": sp.Integer,
    "Float": sp.Float,
    "Rational": sp.Rational,
    "Function": sp.Function,
    "Number": sp.Number,
    "Add": sp.Add,
    "Mul": sp.Mul,
    "Pow": sp.Pow,
}

_SAFE_MATH_LOCALS: dict[str, object] = {
    "sin": sp.sin,
    "cos": sp.cos,
    "tan": sp.tan,
    "sec": sp.sec,
    "csc": sp.csc,
    "cot": sp.cot,
    "asin": sp.asin,
    "acos": sp.acos,
    "atan": sp.atan,
    "sinh": sp.sinh,
    "cosh": sp.cosh,
    "tanh": sp.tanh,
    "exp": sp.exp,
    "log": sp.log,
    "ln": sp.log,
    "sqrt": sp.sqrt,
    "abs": sp.Abs,
    "Abs": sp.Abs,
    "pi": sp.pi,
    "E": sp.E,
    "e": sp.E,
}


def _prompt_raw(
    prompt: str,
    *,
    allow_back: bool = True,
    allow_quit: bool = True,
) -> str:
    """Read a line from stdin, raising BackRequested ('b') or CancelRequested ('q')."""
    try:
        raw = input(prompt)
    except (EOFError, KeyboardInterrupt) as exc:
        raise CancelRequested() from exc

    text = raw.strip()
    lower = text.lower()
    if allow_back and lower == "b":
        raise BackRequested()
    if allow_quit and lower == "q":
        raise CancelRequested()
    return text


def _parse_float_token(token: str) -> float:
    """Parse a finite float or simple rational fraction such as '1/4'."""
    token = token.strip()
    try:
        value = float(token)
    except ValueError:
        if "/" in token:
            value = float(Fraction(token))
        else:
            raise
    if not math.isfinite(value):
        raise ValueError("Value must be a finite real number.")
    return value


def _format_prompt(prompt: str, hint: str = "") -> str:
    """Attach an optional default/options hint and trailing ': ' cleanly."""
    base = prompt.rstrip()
    if base.endswith(":"):
        base = base[:-1].rstrip()
    if hint:
        return f"{base} {hint}: "
    return f"{base}: "


# ---------------------------------------------------------------------------
# Validated CLI input helpers
# ---------------------------------------------------------------------------

def read_float(
    prompt: str,
    *,
    default: Optional[float] = None,
    min_val: Optional[float] = None,
    max_val: Optional[float] = None,
    allow_zero: bool = True,
    allow_back: bool = True,
    allow_quit: bool = True,
) -> float:
    """Prompt until the user enters a valid finite float (or simple fraction)."""
    hint = f"[{format_number(default)}]" if default is not None else ""
    full_prompt = _format_prompt(prompt, hint)

    while True:
        raw = _prompt_raw(full_prompt, allow_back=allow_back, allow_quit=allow_quit)
        if not raw:
            if default is not None:
                value = float(default)
            else:
                print(style_error("Input is required. Enter a real number."))
                continue
        else:
            try:
                value = _parse_float_token(raw)
            except (ValueError, ZeroDivisionError):
                print(style_error("Invalid number. Enter a real number (e.g. 2.5 or 1/4)."))
                continue

        if not allow_zero and value == 0.0:
            print(style_error("Value cannot be zero."))
            continue
        if min_val is not None and value < min_val:
            print(style_error(f"Value must be at least {format_number(min_val)}."))
            continue
        if max_val is not None and value > max_val:
            print(style_error(f"Value must be at most {format_number(max_val)}."))
            continue
        return value


def read_int(
    prompt: str,
    *,
    default: Optional[int] = None,
    min_val: Optional[int] = None,
    max_val: Optional[int] = None,
    allow_back: bool = True,
    allow_quit: bool = True,
) -> int:
    """Prompt until the user enters a valid integer within optional bounds."""
    hint = f"[{default}]" if default is not None else ""
    full_prompt = _format_prompt(prompt, hint)

    while True:
        raw = _prompt_raw(full_prompt, allow_back=allow_back, allow_quit=allow_quit)
        if not raw:
            if default is not None:
                value = int(default)
            else:
                print(style_error("Input is required. Enter an integer."))
                continue
        else:
            try:
                value = int(raw)
            except ValueError:
                print(style_error("Invalid integer. Please enter a whole number."))
                continue

        if min_val is not None and value < min_val:
            print(style_error(f"Value must be at least {min_val}."))
            continue
        if max_val is not None and value > max_val:
            print(style_error(f"Value must be at most {max_val}."))
            continue
        return value


def read_choice(
    prompt: str,
    choices: Union[Sequence[str], Mapping[str, str]],
    *,
    default: Optional[str] = None,
    show_options: Optional[bool] = None,
    allow_back: bool = True,
    allow_quit: bool = True,
) -> str:
    """Prompt the user to pick from a sequence of options or a key->label mapping."""
    if not choices:
        raise ValueError("choices must not be empty.")

    is_mapping = isinstance(choices, Mapping)
    should_show = is_mapping if show_options is None else show_options

    if is_mapping:
        keys = [str(k) for k in choices.keys()]
        if should_show:
            for key, label in choices.items():
                print(f"  [{style_accent(str(key))}] {label}")
    else:
        keys = [str(item) for item in choices]
        if should_show:
            for idx, item in enumerate(keys, start=1):
                print(f"  [{style_accent(str(idx))}] {item}")

    lower_to_key = {key.lower(): key for key in keys}
    # Avoid intercepting 'b' or 'q' if they are explicitly valid menu keys.
    eff_allow_back = allow_back and ("b" not in lower_to_key)
    eff_allow_quit = allow_quit and ("q" not in lower_to_key)

    # Allow 1-based numeric shortcuts for non-numeric sequence labels.
    allow_index_lookup = (not is_mapping) and not any(k.isdigit() for k in keys)

    hint = f"[{default}]" if default is not None else ""
    full_prompt = _format_prompt(prompt, hint)

    while True:
        raw = _prompt_raw(
            full_prompt,
            allow_back=eff_allow_back,
            allow_quit=eff_allow_quit,
        )
        if not raw:
            if default is not None and default.lower() in lower_to_key:
                return lower_to_key[default.lower()]
            print(style_error(f"Please choose one of: {', '.join(keys)}."))
            continue

        lower = raw.lower()
        if lower in lower_to_key:
            return lower_to_key[lower]

        if allow_index_lookup and raw.isdigit():
            idx = int(raw)
            if 1 <= idx <= len(keys):
                return keys[idx - 1]

        print(style_error(f"Invalid choice '{raw}'. Valid options: {', '.join(keys)}."))


def read_yes_no(
    prompt: str,
    *,
    default: Optional[bool] = None,
    allow_back: bool = True,
    allow_quit: bool = True,
) -> bool:
    """Prompt for a yes/no response and return True for yes, False for no."""
    if default is True:
        hint = "[Y/n]"
    elif default is False:
        hint = "[y/N]"
    else:
        hint = "[y/n]"

    full_prompt = _format_prompt(prompt, hint)

    while True:
        raw = _prompt_raw(full_prompt, allow_back=allow_back, allow_quit=allow_quit)
        if not raw:
            if default is not None:
                return default
            print(style_error("Please answer 'y' or 'n'."))
            continue

        lower = raw.lower()
        if lower in {"y", "yes"}:
            return True
        if lower in {"n", "no"}:
            return False
        print(style_error("Please enter 'y' (yes) or 'n' (no)."))


def read_pair(
    prompt: str,
    *,
    default: Optional[Tuple[float, float]] = None,
    sep: Optional[str] = None,
    min_val: Optional[float] = None,
    max_val: Optional[float] = None,
    allow_back: bool = True,
    allow_quit: bool = True,
) -> Tuple[float, float]:
    """Prompt for a pair of floats separated by comma or whitespace, e.g. '0, 1'."""
    if default is not None:
        hint = f"[{format_number(default[0])}, {format_number(default[1])}]"
    else:
        hint = ""
    full_prompt = _format_prompt(prompt, hint)

    while True:
        raw = _prompt_raw(full_prompt, allow_back=allow_back, allow_quit=allow_quit)
        if not raw:
            if default is not None:
                first, second = float(default[0]), float(default[1])
            else:
                print(style_error("Enter two numbers separated by a comma or space (e.g. 0, 1)."))
                continue
        else:
            cleaned = raw.strip()
            if (cleaned.startswith("(") and cleaned.endswith(")")) or (
                cleaned.startswith("[") and cleaned.endswith("]")
            ):
                cleaned = cleaned[1:-1].strip()

            if sep is not None:
                parts = [part.strip() for part in cleaned.split(sep) if part.strip()]
            else:
                parts = [part for part in re.split(r"[\s,]+", cleaned) if part]

            if len(parts) != 2:
                print(style_error("Please enter exactly two numbers (e.g. 0, 1)."))
                continue

            try:
                first = _parse_float_token(parts[0])
                second = _parse_float_token(parts[1])
            except (ValueError, ZeroDivisionError):
                print(style_error("Both entries must be valid real numbers (e.g. 0, 1.5)."))
                continue

        if min_val is not None and (first < min_val or second < min_val):
            print(style_error(f"Both values must be at least {format_number(min_val)}."))
            continue
        if max_val is not None and (first > max_val or second > max_val):
            print(style_error(f"Both values must be at most {format_number(max_val)}."))
            continue
        return (first, second)


def read_expr(
    prompt: str,
    variables: Union[Sequence[str], Mapping[str, sp.Symbol]] = ("x",),
    *,
    default: Optional[str] = None,
    allow_back: bool = True,
    allow_quit: bool = True,
) -> sp.Expr:
    """Prompt for a mathematical expression and parse it into a SymPy Expr."""
    if isinstance(variables, Mapping):
        var_map: dict[str, sp.Symbol] = dict(variables)
    else:
        var_map = {name: sp.Symbol(name, real=True) for name in variables}

    allowed_symbols = set(var_map.values())
    allowed_names = ", ".join(var_map.keys()) if var_map else "(constants only)"

    local_dict: dict[str, object] = dict(_SAFE_MATH_LOCALS)
    local_dict.update(var_map)

    hint = f"[{default}]" if default is not None else ""
    full_prompt = _format_prompt(prompt, hint)

    while True:
        raw = _prompt_raw(full_prompt, allow_back=allow_back, allow_quit=allow_quit)
        if not raw:
            if default is not None:
                raw = default
            else:
                print(style_error("Expression cannot be empty."))
                continue

        try:
            expr = parse_expr(
                raw,
                local_dict=local_dict,
                global_dict=_PARSE_GLOBALS,
                transformations=_EXPR_TRANSFORMS,
                evaluate=True,
            )
        except Exception as exc:
            print(style_error(f"Could not parse expression ({exc}). Try standard syntax like 2*x + sin(x)."))
            continue

        if not isinstance(expr, sp.Expr):
            print(style_error("Input must evaluate to a mathematical expression."))
            continue

        unexpected = expr.free_symbols - allowed_symbols
        if unexpected:
            bad = ", ".join(sorted(str(sym) for sym in unexpected))
            print(
                style_error(
                    f"Unknown variable(s): {bad}. Allowed variable(s): {allowed_names}."
                )
            )
            continue

        return expr


def confirm_action(
    prompt: str = "Proceed?",
    *,
    default: bool = False,
    allow_back: bool = True,
    allow_quit: bool = True,
) -> bool:
    """Ask the user to confirm an action before proceeding."""
    return read_yes_no(
        prompt,
        default=default,
        allow_back=allow_back,
        allow_quit=allow_quit,
    )


# ---------------------------------------------------------------------------
# Display & mathematical formatting helpers
# ---------------------------------------------------------------------------

def format_number(
    value: Union[float, int, sp.Basic],
    precision: int = 4,
    *,
    trim_zeros: bool = True,
) -> str:
    """Format a real number cleanly, avoiding '-0' and noisy trailing zeros."""
    if isinstance(value, bool):
        return str(int(value))

    if isinstance(value, int):
        return str(value)

    num = float(value)
    if math.isnan(num):
        return "nan"
    if math.isinf(num):
        return "inf" if num > 0 else "-inf"

    if num == 0.0:
        return "0"

    abs_num = abs(num)
    if abs_num >= 1e7 or (abs_num < 10 ** (-precision) and precision >= 0):
        return f"{num:.{precision}e}"

    formatted = f"{num:.{precision}f}"
    if trim_zeros and "." in formatted:
        formatted = formatted.rstrip("0").rstrip(".")

    if formatted in {"-0", "-0.0"}:
        return "0"
    return formatted


def format_term(
    coeff: Union[float, int, sp.Basic],
    var: str = "",
    *,
    first: bool = False,
    precision: int = 4,
) -> str:
    """Format one term of a linear expression or ODE, omitting zero terms."""
    num = float(coeff)
    if num == 0.0:
        return ""

    negative = num < 0
    abs_num = abs(num)

    if var and math.isclose(abs_num, 1.0, rel_tol=0.0, abs_tol=1e-12):
        magnitude = var
    else:
        magnitude = f"{format_number(abs_num, precision=precision)}{var}"

    if first:
        return f"-{magnitude}" if negative else magnitude
    return f"- {magnitude}" if negative else f"+ {magnitude}"


def format_second_order_ode(
    a: Union[float, int, sp.Basic],
    b: Union[float, int, sp.Basic],
    c: Union[float, int, sp.Basic],
    rhs: Union[str, float, int, sp.Basic] = "0",
    *,
    var: str = "y",
    precision: int = 4,
) -> str:
    """Format a constant-coefficient 2nd-order ODE: a*y'' + b*y' + c*y = rhs."""
    parts: list[str] = []
    for coeff, symbol in ((a, f"{var}''"), (b, f"{var}'"), (c, var)):
        term = format_term(coeff, symbol, first=not parts, precision=precision)
        if term:
            parts.append(term)

    lhs = " ".join(parts) if parts else "0"

    if isinstance(rhs, (int, float)):
        rhs_str = format_number(rhs, precision=precision)
    else:
        rhs_str = str(rhs).strip() or "0"

    return style_math(f"{lhs} = {rhs_str}")


def print_banner(title: str, subtitle: str = "", *, width: int = 64) -> None:
    """Print a framed title banner (Unicode double-border or plain ASCII)."""
    lines = [title]
    if subtitle:
        lines.append(subtitle)

    inner_width = max(width - 2, max(len(strip_ansi(line)) for line in lines) + 4)

    if ASCII_MODE:
        tl, tr, bl, br, horiz, vert = "+", "+", "+", "+", "=", "|"
    else:
        tl, tr, bl, br, horiz, vert = "╔", "╗", "╚", "╝", "═", "║"

    top = f"{tl}{horiz * inner_width}{tr}"
    bottom = f"{bl}{horiz * inner_width}{br}"

    print(top)
    for idx, line in enumerate(lines):
        styled = style_title(line) if idx == 0 else style_muted(line)
        pad_total = inner_width - len(strip_ansi(line))
        pad_left = pad_total // 2
        pad_right = pad_total - pad_left
        print(f"{vert}{' ' * pad_left}{styled}{' ' * pad_right}{vert}")
    print(bottom)


def print_header(title: str, *, width: int = 64) -> None:
    """Print a section heading with an underline rule."""
    rule_char = "-" if ASCII_MODE else "─"
    rule_width = max(width, len(strip_ansi(title)))
    print()
    print(style_heading(title))
    print(rule_char * rule_width)


def print_step(step_num: Union[int, str], title: str, detail: str = "") -> None:
    """Print a numbered derivation or calculation step."""
    arrow = ">" if ASCII_MODE else "▸"
    label = style_accent(f"Step {step_num}")
    print(f"{label} {arrow} {title}")
    if detail:
        for line in str(detail).splitlines():
            print(f"    {line}")


def _is_numeric_cell(text: str) -> bool:
    """Return True if a cell looks like a plain numeric value for auto-alignment."""
    cleaned = strip_ansi(text).strip().rstrip("%")
    if not cleaned:
        return False
    try:
        float(cleaned)
        return True
    except ValueError:
        return False


def _pad_cell(text: str, width: int, align: str) -> str:
    """Pad cell text to visible width while accounting for any ANSI escapes."""
    visible_len = len(strip_ansi(text))
    extra = max(0, width - visible_len)
    if align == "r":
        return (" " * extra) + text
    if align == "c":
        left = extra // 2
        return (" " * left) + text + (" " * (extra - left))
    return text + (" " * extra)


def print_table(
    headers: Sequence[str],
    rows: Sequence[Sequence[object]],
    *,
    alignments: Optional[Sequence[str]] = None,
    title: str = "",
) -> None:
    """Print a formatted table using Unicode box-drawing or ASCII fallback."""
    if not headers:
        raise ValueError("headers must not be empty.")

    col_count = len(headers)
    str_headers = [str(h) for h in headers]
    str_rows: list[list[str]] = []
    for row in rows:
        cells = [str(cell) for cell in row[:col_count]]
        if len(cells) < col_count:
            cells.extend([""] * (col_count - len(cells)))
        str_rows.append(cells)

    # Determine per-column alignment: explicit or numeric-right / text-left.
    col_aligns: list[str] = []
    for col_idx in range(col_count):
        if alignments is not None and col_idx < len(alignments):
            code = alignments[col_idx].lower()[:1]
            col_aligns.append(code if code in {"l", "r", "c"} else "l")
        elif str_rows and all(_is_numeric_cell(r[col_idx]) for r in str_rows if r[col_idx].strip()):
            col_aligns.append("r")
        else:
            col_aligns.append("l")

    widths = [len(strip_ansi(h)) for h in str_headers]
    for row in str_rows:
        for col_idx, cell in enumerate(row):
            widths[col_idx] = max(widths[col_idx], len(strip_ansi(cell)))

    if ASCII_MODE:
        h_ch, v_ch = "-", "|"
        tl, tm, tr = "+", "+", "+"
        ml, mm, mr = "+", "+", "+"
        bl, bm, br = "+", "+", "+"
    else:
        h_ch, v_ch = "─", "│"
        tl, tm, tr = "┌", "┬", "┐"
        ml, mm, mr = "├", "┼", "┤"
        bl, bm, br = "└", "┴", "┘"

    def _rule(left: str, mid: str, right: str) -> str:
        return left + mid.join(h_ch * (w + 2) for w in widths) + right

    def _row_line(cells: Sequence[str], aligns: Sequence[str]) -> str:
        padded = [
            f" {_pad_cell(cell, widths[i], aligns[i])} "
            for i, cell in enumerate(cells)
        ]
        return v_ch + v_ch.join(padded) + v_ch

    if title:
        print(style_heading(title))

    print(_rule(tl, tm, tr))
    print(_row_line([style_accent(h) for h in str_headers], ["c"] * col_count))
    print(_rule(ml, mm, mr))
    if str_rows:
        for row in str_rows:
            print(_row_line(row, col_aligns))
    else:
        empty_width = sum(w + 2 for w in widths) + (col_count - 1)
        print(f"{v_ch}{_pad_cell(style_muted('(no data)'), empty_width, 'c')}{v_ch}")
    print(_rule(bl, bm, br))
