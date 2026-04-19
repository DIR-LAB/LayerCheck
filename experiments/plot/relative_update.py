"""
Per-step relative update plotting module.
"""
import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from typing import Optional, Union

from ._style import FIGSIZE, apply_defaults, style_override, savefig


def is_special_layer(j: int, num_of_layers: int, weight_tie: bool) -> bool:
    """Check if layer is special (embedding, norm, lm_head)."""
    if j == 0:  # embedding
        return True
    elif j == num_of_layers + 1:  # norm
        return True
    elif j == num_of_layers + 2 and not weight_tie:  # lm_head
        return True
    return False


def get_layer_label(j: int, num_of_layers: int, weight_tie: bool) -> str:
    """Generate layer label based on index."""
    if not weight_tie:
        if j == 0:
            return "norm"
        elif j == num_of_layers + 1:
            return "lm_head"
        elif j == num_of_layers + 2:
            return "embedding"
        else:
            return f"layer {j-1}"
    else:
        if j == 0:
            return "norm"
        elif j == num_of_layers + 1:
            return "embedding"
        else:
            return f"layer {j-1}"


def plot_relative_update(
    base_path: str,
    num_of_layers: int,
    weight_tie: bool = False,
    start_step: int = 1,
    save_output: bool = True,
    figsize: tuple = FIGSIZE["double"],
    show_plot: bool = True,
    plot_A: bool = False,
    plot_B: bool = False,
    threshold_path: Optional[str] = None,
    rc_overrides: Optional[dict] = None,
    save: Optional[Union[str, Path]] = None,
) -> np.ndarray:
    """
    Plot per-step relative update.

    Args:
        base_path: Base path for experiment data
        num_of_layers: Number of layers in the model
        weight_tie: Whether weight tying is used (False if has lm_head column)
        start_step: Start step for display (default 1)
        save_output: Whether to save the relative update to file
        figsize: Figure size
        show_plot: Whether to show the plot
        plot_A: Whether to also plot A (mean weights)
        plot_B: Whether to also plot B (per-step updates)
        threshold_path: Path to threshold JSONL file (optional)

    Returns:
        update: Per-step relative update array
    """
    apply_defaults()
    # Read JSON files
    update_path = f"{base_path}/logs/mean_weight.jsonl"
    weight_path = f"{base_path}/logs/layer_update_mag.jsonl"

    with open(update_path, "r") as f:
        lines = f.readlines()

    with open(weight_path, "r") as f:
        weight_lines = f.readlines()

    # Parse JSON
    A = np.array([json.loads(line) for line in lines])  # weights
    B_cumsum = np.array([json.loads(line) for line in weight_lines])  # cumulative updates

    # 如果是累积值，取消下面的注释来转换为每步增量
    # B = np.zeros_like(B_cumsum)
    # B[0] = B_cumsum[0]
    # B[1:] = np.diff(B_cumsum, axis=0)

    # 如果已经是每步的值，直接使用
    B = B_cumsum

    print(f"B_cumsum shape: {B_cumsum.shape}")
    print(f"B (per-step) shape: {B.shape}")
    print(f"avg per-step update: {np.mean(B)}")
    print(f"Verification: B sum equals B_cumsum last row: {np.allclose(np.sum(B, axis=0), B_cumsum[-1])}")

    # Calculate relative update = B / A
    update = B

    # Save update to file
    if save_output:
        output_path = f"{base_path}/logs/relative_update_perstep.jsonl"
        with open(output_path, "w") as f_update:
            for row in update.tolist():
                f_update.write(json.dumps(row) + "\n")
        print(f"Per-step relative update saved to: {output_path}")

    num_rows = update.shape[0]
    x_values = list(range(start_step, num_rows))

    # Plot A (mean weights)
    if plot_A:
        plt.figure(figsize=figsize)
        A_slice = A[start_step:, :]
        columns_A = list(zip(*A_slice))
        special_indices_A = []
        for j, col_values in enumerate(columns_A):
            lbl = get_layer_label(j, num_of_layers, weight_tie)
            is_special = is_special_layer(j, num_of_layers, weight_tie)
            lw = 3.0 if is_special else 1.5
            line, = plt.plot(x_values, col_values, alpha=0.5, linewidth=lw, label=lbl)
            if is_special:
                special_indices_A.append(j)
                # 在线条末端添加标注
                plt.annotate(
                    lbl,
                    xy=(x_values[-1], col_values[-1]),
                    xytext=(5, 0),
                    textcoords='offset points',
                    fontweight='bold',
                    color=line.get_color(),
                    va='center'
                )
        plt.xlabel("Steps")
        plt.ylabel("Mean Weight")
        plt.xticks()
        plt.yticks()
        plt.grid(True)
        leg_A = plt.legend(
            loc="center left",
            bbox_to_anchor=(1.02, 0.5),
            ncol=1,
            title="Legend",
            title_fontsize="large",
            frameon=True,
        )
        # 对特殊层的图例文字加粗
        for idx, text in enumerate(leg_A.get_texts()):
            if idx in special_indices_A:
                text.set_fontweight('bold')
        plt.tight_layout()
        if show_plot:
            plt.show()

    # Plotting relative update (B)
    plt.figure(figsize=figsize)

    update_slice = update[start_step:, :]
    columns_slice = list(zip(*update_slice))

    special_indices = []
    for j, col_values in enumerate(columns_slice):
        lbl = get_layer_label(j, num_of_layers, weight_tie)
        is_special = is_special_layer(j, num_of_layers, weight_tie)
        lw = 3.0 if is_special else 1.5
        line, = plt.plot(x_values, col_values, alpha=0.5, linewidth=lw, label=lbl)
        if is_special:
            special_indices.append(j)
            # 在线条末端添加标注
            plt.annotate(
                lbl,
                xy=(x_values[-1], col_values[-1]),
                xytext=(5, 0),
                textcoords='offset points',
                fontweight='bold',
                color=line.get_color(),
                va='center'
            )

    # Plot threshold line if provided
    if threshold_path is not None:
        with open(threshold_path, "r") as f:
            threshold_lines = f.readlines()
        threshold_values = [json.loads(line)["layers"] for line in threshold_lines]
        threshold_slice = threshold_values[start_step:]
        plt.plot(x_values, threshold_slice, color='red', linewidth=2.5,
                 linestyle='--', label='threshold (layers)', alpha=0.8)
        plt.annotate(
            'threshold',
            xy=(x_values[-1], threshold_slice[-1]),
            xytext=(5, 0),
            textcoords='offset points',
            fontweight='bold',
            color='red',
            va='center'
        )

    # 给y轴设置一个上限
    y_max = 0.01
    plt.ylim(top=y_max)
    plt.xlabel("Steps")
    plt.ylabel("Per-step Relative Update")
    plt.xticks()
    plt.yticks()
    plt.grid(True)

    leg = plt.legend(
        loc="center left",
        bbox_to_anchor=(1.02, 0.5),
        ncol=1,
        title="Legend",
        title_fontsize="large",
        frameon=True,
    )
    # 对特殊层的图例文字加粗
    for idx, text in enumerate(leg.get_texts()):
        if idx in special_indices:
            text.set_fontweight('bold')

    plt.tight_layout()

    savefig(plt.gcf(), save)
    if show_plot:
        plt.show()

    return update
