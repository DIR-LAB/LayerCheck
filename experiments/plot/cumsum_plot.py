"""
Cumulative sum plotting module.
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
    elif 1 <= j <= num_of_layers:
        return f"layer {j-1}"
    else:
        return f"col {j}"


def load_and_cumsum_plot(
    json_path: str,
    num_of_layers: int,
    weight_tie: bool = True,
    cumsum_json_out: Optional[str] = None,
    figsize: tuple = FIGSIZE["double"],
    show_plot: bool = True,
    save: Optional[Union[str, Path]] = None,
) -> np.ndarray:
    """
    Read JSON file, compute cumulative sum by step, plot and optionally save cumsum result.

    Args:
        json_path: Path to JSON file (one array per line)
        num_of_layers: Number of layers in the LLM
        weight_tie: Whether weight tying is used (False if has lm_head column)
        cumsum_json_out: If not None, save cumsum result to this file
        figsize: Figure size
        show_plot: Whether to display the plot

    Returns:
        cumsum_data: Cumulative sum data array
    """
    apply_defaults()
    # Read JSON file
    rows = []
    with open(json_path, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            rows.append(json.loads(s))

    # Convert to numpy array
    data = np.array(rows, dtype=np.float64)
    n_steps, n_cols = data.shape
    print(f"Data shape: {n_steps} steps x {n_cols} columns")

    # Compute cumulative sum by step
    cumsum_data = np.zeros_like(data)
    cumsum_data[0] = data[0]
    for i in range(1, n_steps):
        cumsum_data[i] = cumsum_data[i-1] + data[i]

    # Save cumsum to jsonl file
    if cumsum_json_out is not None:
        with open(cumsum_json_out, "w", encoding="utf-8") as fout:
            for row in cumsum_data.tolist():
                fout.write(json.dumps(row) + "\n")
        print(f"Cumsum data saved to: {cumsum_json_out}")

    # Plotting
    plt.figure(figsize=figsize)
    x_values = np.arange(n_steps)

    for j in range(n_cols):
        col_values = cumsum_data[:, j]
        lbl = get_layer_label(j, num_of_layers, weight_tie)
        plt.plot(x_values, col_values, alpha=0.5, linewidth=1.5, label=lbl)

    plt.xlabel("Steps")
    plt.ylabel("Cumulative Value")
    plt.xticks()
    plt.yticks()
    plt.ylim(bottom=0)
    plt.grid(True)

    plt.legend(
        loc="upper left",
        bbox_to_anchor=(1.02, 1),
        ncol=2,
        title="Legend",
        title_fontsize="large",
        borderaxespad=0,
        frameon=True,
    )

    plt.tight_layout()

    savefig(plt.gcf(), save)
    if show_plot:
        plt.show()

    return cumsum_data
