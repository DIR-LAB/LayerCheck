"""Global plotting style conventions for LayerCheck.

Golden-ratio default figsize, bold fonts, PDF-first save format.
All plot functions in this package should:
    from ._style import apply_defaults, savefig, style_override
    from ._style import FIGSIZE, RCPARAMS, DEFAULT_COLORS
And expose these standard kwargs:
    figsize, title, colors, color, xlabel, ylabel, rc_overrides, save, show_plot
"""
from __future__ import annotations
from contextlib import contextmanager
from pathlib import Path
from typing import Optional, Union

import matplotlib as mpl
import matplotlib.pyplot as plt


PHI: float = 1.61803398875

# Default figsizes (notebook can pass an arbitrary (w, h) tuple to override)
FIGSIZE: dict[str, tuple[float, float]] = {
    "single":       (4.5, 4.5 / PHI),   # ≈ 4.5 × 2.78   single-column
    "double":       (7.0, 7.0 / PHI),   # ≈ 7.0 × 4.33   double-column
    "slide":        (8.0, 8.0 / PHI),   # ≈ 8.0 × 4.94   presentation
    "heatmap_tall": (7.0, 5.0),         # intentionally non-golden-ratio
}

# Global rcParams defaults (notebook can override per-call via rc_overrides).
# font.size is the master knob — all other text sizes are defined relative to
# it via matplotlib's "small"/"medium"/"large" strings, so `rc_overrides=
# {"font.size": 14}` scales every label, tick, legend, and title at once.
RCPARAMS: dict[str, object] = {
    "font.family":        "DejaVu Sans",
    "font.size":          10,            # master size
    "font.weight":        "bold",
    "axes.labelweight":   "bold",
    "axes.titleweight":   "bold",
    "axes.linewidth":     1.2,
    "xtick.major.width":  1.0,
    "ytick.major.width":  1.0,
    # Use relative sizes so they track font.size. Override any one absolutely
    # in rc_overrides if a specific plot needs a different ratio.
    "axes.labelsize":     "medium",      # = font.size
    "axes.titlesize":     "medium",      # = font.size
    "xtick.labelsize":    "small",       # ≈ 0.833 * font.size
    "ytick.labelsize":    "small",
    "legend.fontsize":    "small",
    # figsize is in inches (paper-accurate); figure.dpi controls on-screen
    # pixel size in notebooks. PDF/vector output ignores figure.dpi, so we
    # can boost it freely to make previews bigger without affecting papers.
    "figure.dpi":         140,           # ~40% bigger on screen than default 100
    "savefig.dpi":        "figure",      # PDF is vector -> DPI irrelevant
    "savefig.format":     "pdf",
    "savefig.bbox":       "tight",
    "pdf.fonttype":       42,  # TrueType -> editable text in Illustrator/Inkscape
    "ps.fonttype":        42,
}

# Default qualitative colour cycle
DEFAULT_COLORS: list[str] = [
    "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728",
    "#9467bd", "#8c564b", "#e377c2", "#7f7f7f",
]


def apply_defaults() -> None:
    """Install RCPARAMS globally. Call once at the top of a notebook."""
    mpl.rcParams.update(RCPARAMS)


@contextmanager
def style_override(rc_overrides: Optional[dict] = None):
    """Temporarily override rcParams for a block, then restore.

    Usage (notebook cell)::

        with style_override({"font.size": 14, "legend.fontsize": 12}):
            plot_loss_overlay(runs, labels, save=...)
    """
    if not rc_overrides:
        yield
        return
    saved = {k: mpl.rcParams[k] for k in rc_overrides if k in mpl.rcParams}
    try:
        mpl.rcParams.update(rc_overrides)
        yield
    finally:
        mpl.rcParams.update(saved)


def savefig(fig: plt.Figure, out: Optional[Union[str, Path]], also_png: bool = False) -> None:
    """Save `fig` to `out`. Default format is PDF (via RCPARAMS).

    If `out` is None, do nothing. Parent directory is created on demand.
    If `also_png=True`, also save a sibling PNG preview at the same stem.
    """
    if out is None:
        return
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, facecolor=fig.get_facecolor(), edgecolor='none')
    if also_png:
        fig.savefig(out.with_suffix(".png"), dpi=200,
                    facecolor=fig.get_facecolor(), edgecolor='none')


__all__ = [
    "PHI",
    "FIGSIZE",
    "RCPARAMS",
    "DEFAULT_COLORS",
    "apply_defaults",
    "style_override",
    "savefig",
]
