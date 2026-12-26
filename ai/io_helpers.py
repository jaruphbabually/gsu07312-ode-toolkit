"""Shared CLI input, formatting, and table helpers for gsu07312-ode-toolkit.

Uses the Python standard library only, plus SymPy strictly for parsing
user-entered mathematical expressions in ``read_expr``.
"""

from __future__ import annotations

from fractions import Fraction
import math
import os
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
# ANSI color helpers (active only on UTF-8 TTY when NO_COLOR is unset)
# ---------------------------------------------------------------------------

_ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;]*m")
_ANSI_RESET = "\033[0m"
_ANSI_LIGHT_BLUE = "\033[1;96m"
_ANSI_BRIGHT_BLUE = "\033[1;94m"
_ANSI_GREEN = "\033[1;92m"
_ANSI_YELLOW = "\033[1;93m"
_ANSI_RED = "\033[1;91m"
_ANSI_CYAN = "\033[96m"
_ANSI_DIM = "\033[2m"

_LOGO_ODE: Tuple[str, ...] = (
    r"  ___  ____  _____ ",
    r" / _ \|  _ \| ____|",
    r"| | | | | | |  _|  ",
    r"| |_| | |_| | |___ ",
    r" \___/|____/|_____|",
)

_LOGO_SOLVER: Tuple[str, ...] = (
    r" ____   ___  _    __     __ _____ ____  ",
    r"/ ___| / _ \| |   \ \   / /| ____|  _ \ ",
    r"\___ \| | | | |    \ \ / / |  _| | |_) |",
    r" ___) | |_| | |___  \ V /  | |___|  _ < ",
    "|____/ \\___/|_____|  \\_/   |_____|_| \\_\\",
)


def _use_color() -> bool:
    """Return True when ANSI colors should be emitted to stdout."""
    if ASCII_MODE:
        return False
    if os.environ.get("NO_COLOR"):
        return False
    isatty = getattr(sys.stdout, "isatty", None)
    return bool(isatty and isatty())


def _wrap_ansi(text: str, code: str) -> str:
    """Wrap text in an ANSI escape code when color output is enabled."""
    s = str(text)
    if not s or not _use_color():
        return s
    return f"{code}{s}{_ANSI_RESET}"


def strip_ansi(text: str) -> str:
    """Remove ANSI escape sequences so display width calculations stay accurate."""
    return _ANSI_ESCAPE_RE.sub("", text)


def style_title(text: str) -> str:
    """Bold light blue / bright cyan for banner titles."""
    return _wrap_ansi(text, _ANSI_LIGHT_BLUE)


def style_heading(text: str) -> str:
    """Bold light blue / bright cyan for section headers."""
    return _wrap_ansi(text, _ANSI_LIGHT_BLUE)


def style_accent(text: str) -> str:
    """Bold bright blue for highlighted labels and menu keys."""
    return _wrap_ansi(text, _ANSI_BRIGHT_BLUE)


def style_muted(text: str) -> str:
    """Subtle dim styling for hints, subtitles, and borders."""
    return _wrap_ansi(text, _ANSI_DIM)


def style_success(text: str) -> str:
    """Bold bright green for PASS statuses and valid checks."""
    return _wrap_ansi(text, _ANSI_GREEN)


def style_warning(text: str) -> str:
    """Bold yellow for warnings and invalid input hints."""
    return _wrap_ansi(text, _ANSI_YELLOW)


def style_error(text: str) -> str:
    """Bold red for errors and FAIL statuses."""
    return _wrap_ansi(text, _ANSI_RED)


def style_math(text: str) -> str:
    """Bright cyan styling for formatted equations and expressions."""
    return _wrap_ansi(text, _ANSI_CYAN)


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
        return f"{base} {style_muted(hint)}: "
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
                print(style_warning("Input is required. Enter a real number."))
                continue
        else:
            try:
                value = _parse_float_token(raw)
            except (ValueError, ZeroDivisionError):
                print(style_warning("Invalid number. Enter a real number (e.g. 2.5 or 1/4)."))
                continue

        if not allow_zero and value == 0.0:
            print(style_warning("Value cannot be zero."))
            continue
        if min_val is not None and value < min_val:
            print(style_warning(f"Value must be at least {format_number(min_val)}."))
            continue
        if max_val is not None and value > max_val:
            print(style_warning(f"Value must be at most {format_number(max_val)}."))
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
                print(style_warning("Input is required. Enter an integer."))
                continue
        else:
            try:
                value = int(raw)
            except ValueError:
                print(style_warning("Invalid integer. Please enter a whole number."))
                continue

        if min_val is not None and value < min_val:
            print(style_warning(f"Value must be at least {min_val}."))
            continue
        if max_val is not None and value > max_val:
            print(style_warning(f"Value must be at most {max_val}."))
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
            print(style_warning(f"Please choose one of: {', '.join(keys)}."))
            continue

        lower = raw.lower()
        if lower in lower_to_key:
            return lower_to_key[lower]

        if allow_index_lookup and raw.isdigit():
            idx = int(raw)
            if 1 <= idx <= len(keys):
                return keys[idx - 1]

        print(style_warning(f"Invalid choice '{raw}'. Valid options: {', '.join(keys)}."))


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
            print(style_warning("Please answer 'y' or 'n'."))
            continue

        lower = raw.lower()
        if lower in {"y", "yes"}:
            return True
        if lower in {"n", "no"}:
            return False
        print(style_warning("Please enter 'y' (yes) or 'n' (no)."))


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
                print(style_warning("Enter two numbers separated by a comma or space (e.g. 0, 1)."))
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
                print(style_warning("Please enter exactly two numbers (e.g. 0, 1)."))
                continue

            try:
                first = _parse_float_token(parts[0])
                second = _parse_float_token(parts[1])
            except (ValueError, ZeroDivisionError):
                print(style_warning("Both entries must be valid real numbers (e.g. 0, 1.5)."))
                continue

        if min_val is not None and (first < min_val or second < min_val):
            print(style_warning(f"Both values must be at least {format_number(min_val)}."))
            continue
        if max_val is not None and (first > max_val or second > max_val):
            print(style_warning(f"Both values must be at most {format_number(max_val)}."))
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
                print(style_warning("Expression cannot be empty."))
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
            print(style_warning(f"Could not parse expression ({exc}). Try standard syntax like 2*x + sin(x)."))
            continue

        if not isinstance(expr, sp.Expr):
            print(style_warning("Input must evaluate to a mathematical expression."))
            continue

        unexpected = expr.free_symbols - allowed_symbols
        if unexpected:
            bad = ", ".join(sorted(str(sym) for sym in unexpected))
            print(
                style_warning(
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
    value: Union[float, int, sp.Expr],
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
    coeff: Union[float, int, sp.Expr],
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
    a: Union[float, int, sp.Expr],
    b: Union[float, int, sp.Expr],
    c: Union[float, int, sp.Expr],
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
    """Print a framed ODE SOLVER ASCII art banner with centered title and subtitle."""
    logo_lines = [
        f"{style_title(ode_part)}   {style_success(solver_part)}"
        for ode_part, solver_part in zip(_LOGO_ODE, _LOGO_SOLVER)
    ]
    text_lines = [style_title(title)]
    if subtitle:
        text_lines.append(style_muted(subtitle))

    content_widths = [len(strip_ansi(line)) for line in (*logo_lines, *text_lines)]
    inner_width = max(width - 2, max(content_widths) + 4)

    if ASCII_MODE:
        tl, tr, bl, br, horiz, vert = "+", "+", "+", "+", "=", "|"
        ml, mr, div_ch = "+", "+", "-"
    else:
        tl, tr, bl, br, horiz, vert = "╔", "╗", "╚", "╝", "═", "║"
        ml, mr, div_ch = "╟", "╢", "─"

    def _framed_center(styled_line: str) -> str:
        pad_total = inner_width - len(strip_ansi(styled_line))
        pad_left = pad_total // 2
        pad_right = pad_total - pad_left
        v = style_muted(vert)
        return f"{v}{' ' * pad_left}{styled_line}{' ' * pad_right}{v}"

    print(style_muted(f"{tl}{horiz * inner_width}{tr}"))
    for line in logo_lines:
        print(_framed_center(line))
    print(style_muted(f"{ml}{div_ch * inner_width}{mr}"))
    for line in text_lines:
        print(_framed_center(line))
    print(style_muted(f"{bl}{horiz * inner_width}{br}"))


def print_header(title: str, *, width: int = 64) -> None:
    """Print a framed section header (Unicode box or plain ASCII +, -, |)."""
    inner_width = max(width - 2, len(strip_ansi(title)) + 2)
    if ASCII_MODE:
        tl, tr, bl, br, horiz, vert = "+", "+", "+", "+", "-", "|"
    else:
        tl, tr, bl, br, horiz, vert = "┌", "┐", "└", "┘", "─", "│"

    pad_right = inner_width - len(strip_ansi(title)) - 1
    v = style_muted(vert)
    print()
    print(style_muted(f"{tl}{horiz * inner_width}{tr}"))
    print(f"{v} {style_heading(title)}{' ' * pad_right}{v}")
    print(style_muted(f"{bl}{horiz * inner_width}{br}"))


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
        cells: list[str] = []
        for raw_cell in row[:col_count]:
            text = str(raw_cell)
            plain = strip_ansi(text).strip()
            if "\x1b[" not in text:
                if plain == "PASS":
                    text = style_success(text)
                elif plain == "FAIL":
                    text = style_error(text)
            cells.append(text)
        if len(cells) < col_count:
            cells.extend([""] * (col_count - len(cells)))
        str_rows.append(cells)

    # Determine per-column alignment: explicit or numeric-right / text-left.
    col_aligns: list[str] = []
    for col_idx in range(col_count):
        if alignments is not None and col_idx < len(alignments):
            code = alignments[col_idx].lower()[:1]
            col_aligns.append(code if code in {"l", "r", "c"} else "l")
        elif str_rows and all(
            _is_numeric_cell(r[col_idx]) for r in str_rows if strip_ansi(r[col_idx]).strip()
        ):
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

    v_styled = style_muted(v_ch)

    def _rule(left: str, mid: str, right: str) -> str:
        return style_muted(left + mid.join(h_ch * (w + 2) for w in widths) + right)

    def _row_line(cells: Sequence[str], aligns: Sequence[str]) -> str:
        padded = [
            f" {_pad_cell(cell, widths[i], aligns[i])} "
            for i, cell in enumerate(cells)
        ]
        return v_styled + v_styled.join(padded) + v_styled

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
        print(f"{v_styled}{_pad_cell(style_muted('(no data)'), empty_width, 'c')}{v_styled}")
    print(_rule(bl, bm, br))
