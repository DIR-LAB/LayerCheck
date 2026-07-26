"""
Plot module for visualization and analysis.

All plot functions share these standard kwargs:
    figsize, title, colors, color, xlabel, ylabel, rc_overrides, save, show_plot

Defaults (golden-ratio figsize, bold font, PDF save) are defined in `_style.py`.
Call `plot.apply_defaults()` once at the top of a notebook to install them.
"""
from ._style import (
    PHI,
    FIGSIZE,
    RCPARAMS,
    DEFAULT_COLORS,
    apply_defaults,
    style_override,
    savefig,
)

from .threshold_reset import plot_cumsum_with_new_threshold
from .report_layer_size import get_layer_sizes
from .staleness import calculate_staleness, plot_staleness
from .comparison import plot_loss_overlay
from .heatmap import plot_cumsum_heatmap


__all__ = [
    # Style
    "PHI", "FIGSIZE", "RCPARAMS", "DEFAULT_COLORS",
    "apply_defaults", "style_override", "savefig",
    # Per-layer cumulative update and the threshold that resets it
    "plot_cumsum_with_new_threshold",
    "plot_cumsum_heatmap",
    # Staleness
    "calculate_staleness",
    "plot_staleness",
    # Loss curves across runs
    "plot_loss_overlay",
    # Layer sizes
    "get_layer_sizes",
]
