"""
Weight analysis and plotting module.
"""
import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from typing import Optional, Union

from ._style import FIGSIZE, apply_defaults, savefig


def get_layer_label(j: int, num_of_layers: int, weight_tie: bool) -> str:
    """Generate layer label based on index."""
    if j == 0:
        return "norm"
    elif j == num_of_layers + 1:
        return "token_embedded"
    elif j == num_of_layers + 2 and not weight_tie:
        return "lm_head"
    else:
        return f"layer {j-1}"


def plot_layer_weight_max(
    file_path: str,
    num_of_layers: int,
    weight_tie: bool = True,
    figsize: tuple = FIGSIZE["double"],
    show_plot: bool = True,
    save: Optional[Union[str, Path]] = None,
):
    """
    Plot layer weight max values over steps.

    Args:
        file_path: Path to the layer_weight_max.jsonl file
        num_of_layers: Number of layers in the model
        weight_tie: Whether weight tying is used
        figsize: Figure size
        show_plot: Whether to display the plot
    """
    apply_defaults()
    with open(file_path, "r") as f:
        lines = f.readlines()

    data_rows = [json.loads(line) for line in lines]
    columns = list(zip(*data_rows))

    plt.figure(figsize=figsize)
    num_rows = len(data_rows)
    x_values = list(range(num_rows))

    for j, col_values in enumerate(columns[:-1]):
        lbl = get_layer_label(j, num_of_layers, weight_tie)
        plt.plot(x_values, col_values, alpha=0.5, linewidth=1.5, label=lbl)

    plt.xlabel("Steps")
    plt.ylabel("Value")
    plt.xticks()
    plt.yticks()
    plt.grid(True)

    plt.legend(
        loc="upper right",
        ncol=2,
        title="Legend",
        title_fontsize="large",
    )

    plt.tight_layout()

    savefig(plt.gcf(), save)
    if show_plot:
        plt.show()


def plot_updates_cumsum_squared(
    file_path: str,
    num_of_layers: int,
    weight_tie: bool = True,
    figsize: tuple = FIGSIZE["double"],
    show_plot: bool = True,
    save: Optional[Union[str, Path]] = None,
):
    """
    Plot cumulative sum of squared differences of updates.

    The first row becomes squared values, subsequent rows are cumulative sum
    of squared differences from previous row.

    Args:
        file_path: Path to the updates jsonl file
        num_of_layers: Number of layers in the model
        weight_tie: Whether weight tying is used
        figsize: Figure size
        show_plot: Whether to display the plot
    """
    apply_defaults()
    with open(file_path, "r") as f:
        lines = f.readlines()

    data_rows = [json.loads(line) for line in lines]

    # Convert to numpy array for calculation
    data_rows = np.array(data_rows, dtype=np.float64)
    n_rows, n_cols = data_rows.shape

    # Create new data array
    new_data_rows = np.zeros_like(data_rows)

    # First row: squared values
    new_data_rows[0, :] = data_rows[0, :] ** 2

    # Subsequent rows: cumulative sum of squared differences
    diffs = np.diff(data_rows, axis=0)  # shape: (n_rows-1, n_cols)
    diff_squared = diffs ** 2

    # Cumulative sum (independent for each column)
    cumsum_diff_squared = np.cumsum(diff_squared, axis=0)  # shape: (n_rows-1, n_cols)

    # Other rows = first row squared + cumulative squared diff
    new_data_rows[1:, :] = new_data_rows[0:1, :] + cumsum_diff_squared

    # Convert back to list format
    data_rows = new_data_rows.tolist()
    columns = list(zip(*data_rows))

    plt.figure(figsize=figsize)
    num_rows = len(data_rows)
    x_values = list(range(num_rows))

    for j, col_values in enumerate(columns[:-1]):
        lbl = get_layer_label(j, num_of_layers, weight_tie)
        plt.plot(x_values, col_values, alpha=0.5, linewidth=1.5, label=lbl)

    plt.xlabel("Steps")
    plt.ylabel("Value")
    plt.xticks()
    plt.yticks()
    plt.grid(True)

    plt.legend(
        loc="upper right",
        ncol=2,
        title="Legend",
        title_fontsize="large",
    )

    plt.tight_layout()

    savefig(plt.gcf(), save)
    if show_plot:
        plt.show()
