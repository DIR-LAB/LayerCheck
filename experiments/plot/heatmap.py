"""
Heatmap visualization of cumulative layer update magnitudes.
"""
import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from typing import Optional, Union

from ._style import FIGSIZE, apply_defaults, style_override, savefig


def _get_layer_labels(n_cols: int, num_of_layers: int, weight_tie: bool) -> list[str]:
    """Generate y-axis labels for each column in the jsonl."""
    labels = []
    for j in range(n_cols):
        if j == 0:
            labels.append("norm")
        elif 1 <= j <= num_of_layers:
            labels.append(f"layer {j-1}")
        elif j == num_of_layers + 1:
            if weight_tie:
                labels.append("embedding")
            else:
                labels.append("lm_head")
        elif j == num_of_layers + 2 and not weight_tie:
            labels.append("embedding")
        else:
            labels.append(f"col {j}")
    return labels


def _make_continuous(data: np.ndarray) -> np.ndarray:
    """Undo per-layer threshold resets to produce a monotonically increasing cumsum.

    When a column's value drops (reset), we carry forward the pre-reset value
    as an offset so the result is one continuous accumulation.
    """
    out = data.copy()
    offsets = np.zeros(data.shape[1])
    for i in range(1, data.shape[0]):
        drops = data[i] < data[i - 1]
        offsets[drops] += data[i - 1, drops]
        out[i] = data[i] + offsets
    return out


def _outlier_columns(num_of_layers: int, weight_tie: bool) -> list[int]:
    """Return column indices for embedding (and lm_head if untied)."""
    cols = [num_of_layers + 1]          # embedding (or lm_head if untied)
    if not weight_tie:
        cols.append(num_of_layers + 2)  # embedding when untied
    return cols


def plot_cumsum_heatmap(
    json_path: str,
    num_of_layers: int,
    weight_tie: bool = True,
    start_step: int = 0,
    vmax_limit: Optional[float] = None,
    exclude_outlier_from_vmax: bool = True,
    cmap: str = "Blues",
    figsize: tuple = FIGSIZE["heatmap_tall"],
    xlabel: str = "Steps",
    ylabel: str = "Layer number",
    title: Optional[str] = None,
    rc_overrides: Optional[dict] = None,
    save: Optional[Union[str, Path]] = None,
    show_plot: bool = True,
) -> np.ndarray:
    """
    Read layer_update_mag.jsonl (already cumulative, may contain per-layer
    threshold resets) and draw a continuous heatmap via pcolormesh.

    Args:
        json_path: Path to layer_update_mag.jsonl
        num_of_layers: Number of transformer layers
        weight_tie: Whether embedding and lm_head are tied
        start_step: First step to include (default 0)
        vmax_limit: Cap colorbar max value (None = auto from data)
        exclude_outlier_from_vmax: If True and vmax_limit is None, derive
            vmax from non-embedding layers so the colour scale reflects
            the majority of layers rather than the outlier.
        cmap: Matplotlib colormap name
        figsize: Figure size tuple
        xlabel / ylabel / title: Axis labels
        rc_overrides: Temporary rcParams overrides
        save: Output file path (None = don't save)
        show_plot: Whether to call plt.show()

    Returns:
        matrix (n_cols x n_steps_displayed), transposed for heatmap
    """
    apply_defaults()

    # --- Load jsonl ---
    rows = []
    with open(json_path, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            rows.append(json.loads(s))

    data = np.array(rows, dtype=np.float64)  # (n_steps, n_cols)
    n_steps, n_cols = data.shape
    print(f"Loaded {n_steps} steps x {n_cols} columns from {json_path}")

    # --- Undo threshold resets ---
    continuous = _make_continuous(data)

    # --- Slice & transpose ---
    sub = continuous[start_step:, :]  # (display_steps, n_cols)
    matrix = sub.T                    # (n_cols, display_steps)

    # --- Determine colour range ---
    vmin = matrix.min()
    if vmax_limit is not None:
        vmax = vmax_limit
    elif exclude_outlier_from_vmax:
        outlier_cols = _outlier_columns(num_of_layers, weight_tie)
        mask = np.ones(n_cols, dtype=bool)
        for c in outlier_cols:
            if c < n_cols:
                mask[c] = False
        vmax = matrix[mask].max()
        print(f"vmax from non-outlier layers: {vmax:.6f}  "
              f"(outlier max: {matrix[~mask].max():.6f})")
    else:
        vmax = matrix.max()

    # --- Plot ---
    with style_override(rc_overrides):
        fig, ax = plt.subplots(figsize=figsize)
        c = ax.pcolormesh(matrix, cmap=cmap, vmin=vmin, vmax=vmax)

        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        if title:
            ax.set_title(title)

        # Y-axis: label every row
        layer_labels = _get_layer_labels(n_cols, num_of_layers, weight_tie)
        ax.set_yticks(np.arange(n_cols) + 0.5)
        ax.set_yticklabels(layer_labels)
        ax.set_ylim(0, n_cols)

        # Colorbar
        cbar = fig.colorbar(c, ax=ax, orientation="vertical")
        cbar.set_label("Cumulative Update Magnitude")

        plt.tight_layout()
        savefig(fig, save)
        if show_plot:
            plt.show()

    return matrix
