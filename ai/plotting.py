"""Thin Matplotlib plotting wrapper for gsu07312-ode-toolkit.

Ensures the ``outputs/`` directory exists and saves labeled PNG figures
with units, gridlines, and legends without requiring a GUI display.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence, Tuple, Union

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUTPUT_DIR = Path("outputs")

CurveSpec = Union[
    Mapping[str, Any],
    Tuple[Sequence[float], Sequence[float]],
    Tuple[Sequence[float], Sequence[float], str],
]


def _resolve_output_path(filename: Union[str, Path]) -> Path:
    """Ensure a .png suffix and place bare filenames inside outputs/."""
    path = Path(filename)
    if path.suffix.lower() != ".png":
        path = path.with_suffix(".png")

    if not path.is_absolute() and path.parent == Path("."):
        path = OUTPUT_DIR / path

    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _unpack_curve(
    curve: CurveSpec,
) -> Tuple[Sequence[float], Sequence[float], str, dict[str, Any]]:
    """Normalize a dict or (x, y[, label]) tuple into plotting arguments."""
    if isinstance(curve, Mapping):
        if "x" not in curve or "y" not in curve:
            raise ValueError("Each curve mapping must contain 'x' and 'y' keys.")
        xs = curve["x"]
        ys = curve["y"]
        label = str(curve.get("label", ""))
        kwargs: dict[str, Any] = {}
        if "style" in curve and "linestyle" not in curve:
            kwargs["linestyle"] = curve["style"]
        for opt in ("linestyle", "marker", "color", "linewidth", "alpha"):
            if opt in curve and curve[opt] is not None:
                kwargs[opt] = curve[opt]
        return xs, ys, label, kwargs

    if isinstance(curve, tuple) and len(curve) in (2, 3):
        xs, ys = curve[0], curve[1]
        label = str(curve[2]) if len(curve) == 3 else ""
        return xs, ys, label, {}

    raise ValueError(
        "Each curve must be a dict with 'x'/'y' keys or an (x, y[, label]) tuple."
    )


def plot_curves(
    curves: Sequence[CurveSpec],
    title: str,
    xlabel: str,
    ylabel: str,
    filename: Union[str, Path],
    show_grid: bool = True,
) -> Path:
    """Plot one or more curves and save a labeled PNG under ``outputs/``.

    Parameters
    ----------
    curves:
        Sequence of curve definitions. Each entry may be a dict with ``'x'``,
        ``'y'``, optional ``'label'``, and optional Matplotlib style keys
        (``'linestyle'``, ``'style'``, ``'marker'``, ``'color'``,
        ``'linewidth'``, ``'alpha'``), or a tuple ``(x, y)`` / ``(x, y, label)``.
    title:
        Chart title.
    xlabel:
        Horizontal axis label (include units, e.g. ``"Time t (min)"``).
    ylabel:
        Vertical axis label (include units, e.g. ``"Temperature T (°C)"``).
    filename:
        Output PNG filename (bare names are saved inside ``outputs/``).
    show_grid:
        Whether to draw background gridlines (default ``True``).

    Returns
    -------
    Path
        Path to the saved PNG image.
    """
    if not curves:
        raise ValueError("curves must contain at least one curve to plot.")

    out_path = _resolve_output_path(filename)
    fig, ax = plt.subplots(figsize=(8, 5))

    has_labels = False
    try:
        for curve in curves:
            xs, ys, label, kwargs = _unpack_curve(curve)
            if len(xs) != len(ys):
                raise ValueError(
                    f"Curve '{label or 'unnamed'}' has mismatched lengths: "
                    f"len(x)={len(xs)} != len(y)={len(ys)}."
                )
            if label:
                has_labels = True
                ax.plot(xs, ys, label=label, **kwargs)
            else:
                ax.plot(xs, ys, **kwargs)

        ax.set_title(title, fontsize=13, fontweight="bold", pad=12)
        ax.set_xlabel(xlabel, fontsize=11, labelpad=6)
        ax.set_ylabel(ylabel, fontsize=11, labelpad=6)
        ax.tick_params(labelsize=10)
        ax.margins(x=0.03, y=0.08)
        ax.spines["top"].set_alpha(0.3)
        ax.spines["right"].set_alpha(0.3)
        if show_grid:
            ax.set_axisbelow(True)
            ax.grid(True, linestyle="--", linewidth=0.7, alpha=0.4)
        if has_labels:
            ax.legend(fontsize=9.5, frameon=True, framealpha=0.92, edgecolor="#cccccc")

        fig.tight_layout(pad=1.2)
        fig.savefig(out_path, dpi=180, bbox_inches="tight")
    finally:
        plt.close(fig)

    return out_path
