# GSU 07312 ODE Solver Toolkit

A Python 3.9+ command-line toolkit for solving, verifying, and plotting ordinary differential equations. Built for the **Differential Equations (GSU 07312)** group assignment at **Arusha Technical College**.

| Field | Details |
| :--- | :--- |
| **Module** | Differential Equations (`GSU 07312`) |
| **Institution** | Arusha Technical College |
| **Lecturer** | Beatrice Michael |
| **Team Size** | 8-person student team |
| **Submission Deadline** | 8 January 2027 |
| **Language** | Python 3.9+ |

### Key Features
- **Part A — First-Order ODEs:** Variable separable, homogeneous, exact (potential function $F(x, y) = C$), and linear integrating-factor solvers with IVP support and symbolic substitution checks (`LHS - RHS == 0`).
- **Part B — Second-Order Constant-Coefficient ODEs:** Characteristic equation classification ($D > 0$, $D = 0$, $D < 0$), exact roots, general/particular solutions, and substitution verification.
- **Part C — Newton's Law of Cooling:** Analytical solution compared against custom Explicit Euler and classical RK4 solvers across two step sizes, with aligned error tables and a 5-curve Matplotlib comparison chart.
- **Part D — Laplace Transform IVP:** Step-by-step Laplace-domain $Y(s)$, partial fraction decomposition, inverse transform $y(t)$, long-term limit as $t \to \infty$, ODE verification, and response plot with horizontal asymptote.
- **Part E — Automated Verification Suite:** 8 automated pass/fail verification tests spanning Parts A–D in an aligned summary table.
- **Terminal-Friendly UI:** Compact light-blue & green `ODE SOLVER` ASCII logo, ANSI colors on UTF-8 TTYs, `NO_COLOR` support, and a plain `--ascii` fallback for older terminals.

---

## Setup & Running

### 1. Prerequisites
- **Python 3.9+** installed and available on `PATH`.

### 2. Create & Activate Virtual Environment

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

**Windows (PowerShell):**
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Only two packages are required (`requirements.txt`): `sympy` and `matplotlib`.

### 3. Run the Toolkit

```bash
# Full interactive CLI (colored Unicode UI on TTY)
python main.py

# Plain ASCII / no-color fallback (for non-UTF-8 terminals)
python main.py --ascii

# Disable ANSI colors while keeping Unicode borders
NO_COLOR=1 python main.py
```

### 4. Run Individual Modules or Tests Standalone

```bash
python part_a.py   # Part A: First-Order ODEs
python part_b.py   # Part B: 2nd-Order Constant-Coefficient ODEs
python part_c.py   # Part C: Newton's Law of Cooling (Euler & RK4)
python part_d.py   # Part D: Laplace Transform IVP
python tests.py    # Part E: Automated Verification Suite (8 tests)
```

---

## How to Input Equations (Syntax Guide)

Use standard SymPy-compatible syntax when typing expressions during the demo so every input parses cleanly on the first try:

| Operation | Correct Syntax | Avoid |
| :--- | :--- | :--- |
| Multiplication | `2*x*y` | `2xy` |
| Powers | `x**2` | `x^2` |
| Exponential & log | `exp(-x)`, `log(x)` | `e^-x` |
| Trig functions | `sin(x)`, `cos(x)`, `tan(x)` | `sin x` |
| Fractions | `(x + y)/x` | `x + y / x` |
| Number pairs `(x0, y0)` | `0, 1` or `(0, 1)` | `x0=0 y0=1` |

### Navigation Shortcuts
- `b` — go back to the previous menu
- `q` — quit / cancel the current prompt or menu
- `Enter` — accept the default shown in brackets (e.g., `[Y/n]` or `[25]`)

### Quick Example per Part
- **Part A (First-Order):** Choose `5` for all 4 pre-loaded lecture-note examples, or enter custom linear `P(x) = 2`, `Q(x) = exp(-x)` with `y(0) = 2` (`0, 2`).
- **Part B (Second-Order):** Choose presets `1`–`3` (distinct real, repeated real, complex conjugate), or enter custom `a=1`, `b=2`, `c=5`, `f(x)=10` with `x0=0`, `y(0)=0`, `y'(0)=0`.
- **Part C (Newton Cooling):** Press `Enter` to run the locked defaults (`T_env=25 °C`, `T(0)=90 °C`, `T(10)=60 °C`, target `T(30) ≈ 35.1 °C`, `h1=2.0`, `h2=0.5`), saving `outputs/part_c_cooling.png`.
- **Part D (Laplace IVP):** Press `Enter` to run the default `y'' + 3y' + 2y = 2`, `y(0)=0`, `y'(0)=0` ($y(t) = 1 - 2e^{-t} + e^{-2t}$, $\lim_{t\to\infty} y(t) = 1$), saving `outputs/part_d_laplace.png`.

---

## How Each File Works (Project Structure)

### Core Modules (Project Root)
- `main.py` — Top-level interactive CLI menu, `--ascii` flag parser, and safe error boundary dispatching Parts A–E.
- `part_a.py` — First-order ODE solvers (separable, homogeneous, exact, linear integrating factor), 4 worked lecture-note examples, and substitution verification.
- `part_b.py` — Constant-coefficient 2nd-order ODE solver with discriminant classification, 3 root-case presets, IVP support, and substitution verification.
- `part_c.py` — Newton's Law of Cooling analytical solution plus custom Explicit Euler and RK4 solvers, error comparison table, and plot export.
- `part_d.py` — Laplace-transform 2nd-order IVP solver showing $Y(s)$, partial fractions, inverse transform $y(t)$, long-term limit, and asymptote plot.
- `tests.py` — Part E automated verification suite running 8 regression tests across Parts A–D and printing an aligned pass/fail table.

### Supporting Utilities (`ai/`)
- `ai/__init__.py` — Empty package marker for the supporting utilities package.
- `ai/io_helpers.py` — Validated CLI prompts, SymPy expression parsing, equation/number formatting, box-drawing tables, ANSI theming, `ODE SOLVER` ASCII logo, and `--ascii` fallback.
- `ai/plotting.py` — Headless Matplotlib wrapper that ensures `outputs/` exists and saves clean, labeled PNG charts with units, gridlines, and legends.

### Config & Outputs
- `requirements.txt` — Minimal Python dependency list (`sympy`, `matplotlib`).
- `.gitignore` — Excludes local virtual environments, Python caches, OS metadata, and generated plot images from Git.
- `pyrightconfig.json` — Python 3.9 `standard` type-checking configuration for editor consistency.
- `outputs/` — Folder where generated PNG figures (`part_c_cooling.png`, `part_d_laplace.png`) are saved.

---

## Quick Live-Demo Checklist (10-Minute Presentation)
- **Activate `.venv` before starting** and launch `python main.py` (or `python main.py --ascii` if presenting on a projector/terminal without UTF-8 or ANSI color support).
- **Use the pre-loaded presets and defaults** (Part A option `5`, Part B presets `1`–`3`, Part C & Part D `Enter` defaults) to avoid live-typing delays while showing every required mathematical case.
- **Run Option `5` (`python tests.py`)** at the end of the CLI demo to display the `8/8 passed` Part E verification table live.
- **Keep `outputs/part_c_cooling.png` and `outputs/part_d_laplace.png` open** in an image viewer to walk through Euler vs. RK4 accuracy and Laplace steady-state behavior immediately after generating them.

---

## AI Assistance Note
Supporting CLI utilities (`ai/`), boilerplate scaffolding, and documentation were drafted with AI assistance, while all core mathematical models, derivations, numerical methods, and verification checks were reviewed and validated by the team.
