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

# Existing modules (unchanged API; updated figsize defaults + save= kwarg).
from .relative_update import plot_relative_update
from .cumsum_plot import load_and_cumsum_plot
from .threshold_reset import (
    load_and_cumsum_with_threshold_reset,
    plot_cumsum_json_with_threshold,
    plot_cumsum_with_new_threshold,
    plot_per_step_delta,
)
from .statistical import (
    plot_training_time,
    plot_total_checkpoint_size,
    plot_avg_checkpoint_size,
    plot_recovery_time,
)
from .weight_analysis import (
    plot_layer_weight_max,
    plot_updates_cumsum_squared,
)
from .report_layer_size import get_layer_sizes
from .risk import (
    calculate_risk,
    plot_risk,
    threshold_risk_analysis,
    threshold_risk_analysis_from_cumsum,
    find_threshold_bounds,
    find_equivalent_frequent_interval,
    calculate_frequent_ckpt_risk,
    plot_multi_risk,
)

# New modules.
from .loss import plot_loss_curve
from .checkpoint import plot_checkpoint_flags_scatter, plot_per_layer_save_count
from .comparison import (
    plot_loss_overlay,
    plot_ckpt_count_vs_threshold,
    plot_ckpt_storage_vs_threshold,
)


__all__ = [
    # Style
    "PHI", "FIGSIZE", "RCPARAMS", "DEFAULT_COLORS",
    "apply_defaults", "style_override", "savefig",
    # Per-run layer / cumsum / threshold
    "plot_relative_update",
    "load_and_cumsum_plot",
    "load_and_cumsum_with_threshold_reset",
    "plot_cumsum_json_with_threshold",
    "plot_cumsum_with_new_threshold",
    "plot_per_step_delta",
    # Per-run weight / loss
    "plot_layer_weight_max",
    "plot_updates_cumsum_squared",
    "plot_loss_curve",
    # Per-run checkpoint
    "plot_checkpoint_flags_scatter",
    "plot_per_layer_save_count",
    # Risk
    "calculate_risk",
    "calculate_frequent_ckpt_risk",
    "find_equivalent_frequent_interval",
    "plot_risk",
    "plot_multi_risk",
    "threshold_risk_analysis",
    "threshold_risk_analysis_from_cumsum",
    "find_threshold_bounds",
    # Statistical / paper-figures
    "plot_training_time",
    "plot_total_checkpoint_size",
    "plot_avg_checkpoint_size",
    "plot_recovery_time",
    # Layer sizes
    "get_layer_sizes",
    # Cross-run ablation
    "plot_loss_overlay",
    "plot_ckpt_count_vs_threshold",
    "plot_ckpt_storage_vs_threshold",
]
