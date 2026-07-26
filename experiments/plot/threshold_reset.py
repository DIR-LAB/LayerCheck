"""
Threshold reset analysis and plotting module.
"""
import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from typing import List, Sequence, Tuple, Optional, Union

from ._style import FIGSIZE, apply_defaults, savefig


def is_special_layer(j: int, num_of_layers: int, weight_tie: bool) -> bool:
    """Check if layer is special (embedding, norm, lm_head)."""
    if j == 0:  # norm
        return True
    elif j == num_of_layers + 1:  # lm_head or embedding
        return True
    elif j == num_of_layers + 2 and not weight_tie:  # embedding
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






def _recover_delta_from_cumsum(data: np.ndarray) -> np.ndarray:
    """
    Recover original delta values from cumulative sum data with threshold resets.

    When cumsum[i] < cumsum[i-1], a reset occurred, so delta[i] = cumsum[i].
    Otherwise, delta[i] = cumsum[i] - cumsum[i-1].
    """
    n_steps, n_cols = data.shape
    delta = np.zeros_like(data)
    delta[0] = data[0]

    for i in range(1, n_steps):
        for j in range(n_cols):
            if data[i, j] >= data[i-1, j]:
                delta[i, j] = data[i, j] - data[i-1, j]
            else:
                delta[i, j] = data[i, j]

    return delta


def plot_cumsum_with_new_threshold(
    json_path: str,
    num_of_layers: int,
    new_threshold: Union[float, Sequence[float]],
    weight_tie: bool = True,
    figsize: tuple = FIGSIZE["double"],
    show_plot: bool = True,
    save: Optional[Union[str, Path]] = None,
    output_json_path: Optional[str] = None,
) -> Tuple[np.ndarray, np.ndarray, List[List[int]]]:
    """
    Read cumsum data (already with threshold resets), recover delta,
    then re-simulate with a new threshold.

    Args:
        json_path: Path to JSON file (cumsum data with resets)
        num_of_layers: Number of layers in the LLM
        new_threshold: Threshold to apply. AdamX uses ``checkpoint_threshold * lr``,
            so under a decaying lr this is a per-step schedule. Pass the list logged
            in ``logs/checkpoint_threshold.jsonl``, or a float for a constant lr.
        weight_tie: Whether weight tying is used
        figsize: Figure size
        show_plot: Whether to display the plot
        output_json_path: Optional path to save cumsum data as JSON

    Returns:
        U_data: New cumsum data with new threshold resets
        reset_count: Reset count for each column
        reset_steps: List of reset steps for each column
    """
    apply_defaults()
    # Read cumsum data
    rows = []
    with open(json_path, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            rows.append(json.loads(s))

    cumsum_data = np.array(rows, dtype=np.float64)
    n_steps, n_cols = cumsum_data.shape
    print(f"Data shape: {n_steps} steps x {n_cols} columns")

    # Broadcast a scalar threshold to a flat schedule; trim or pad a supplied one
    # to n_steps by repeating its last value.
    thr = np.atleast_1d(np.asarray(new_threshold, dtype=np.float64))
    if thr.size == 1:
        thr = np.full(n_steps, thr[0])
    elif thr.size < n_steps:
        thr = np.concatenate([thr, np.full(n_steps - thr.size, thr[-1])])
    else:
        thr = thr[:n_steps]
    print(f"Threshold: {thr[0]:.3g} -> {thr[-1]:.3g}")

    # Recover original delta
    delta_data = _recover_delta_from_cumsum(cumsum_data)

    # Re-simulate with new threshold
    U_data = np.zeros((n_steps, n_cols), dtype=np.float64)
    current_cumsum = np.zeros(n_cols, dtype=np.float64)
    reset_count = np.zeros(n_cols, dtype=int)
    reset_steps = [[] for _ in range(n_cols)]

    for i in range(n_steps):
        current_cumsum += delta_data[i]
        U_data[i] = current_cumsum.copy()

        for j in range(n_cols):
            if current_cumsum[j] > thr[i]:
                reset_count[j] += 1
                reset_steps[j].append(i)
                current_cumsum[j] = 0

    # Statistics
    total_threshold_exceeded = np.sum(reset_count)
    unique_steps = set()
    for steps_list in reset_steps:
        unique_steps.update(steps_list)
    num_unique_steps = len(unique_steps)

    unique_steps_list = sorted(unique_steps)
    if len(unique_steps_list) > 1:
        diff = np.diff(unique_steps_list)
        avg = np.mean(diff)
        std = np.std(diff)
    else:
        avg = 0
        std = 0

    print(f"\nTotal threshold exceeded points: {total_threshold_exceeded}")
    print(f"Occurred in {num_unique_steps} different steps, avg interval: {avg:.2f}, std: {std}")
    if num_unique_steps > 0:
        print(f"Average layers exceeded per step: {total_threshold_exceeded / num_unique_steps:.2f}")

    # Statistics excluding last two layers
    if n_cols > 2:
        filtered_reset_count = reset_count[:-2]
        filtered_total = np.sum(filtered_reset_count)
        filtered_reset_steps = reset_steps[:-2]
        filtered_unique = set()
        for steps_list in filtered_reset_steps:
            filtered_unique.update(steps_list)
        filtered_num_unique = len(filtered_unique)
        filtered_unique_list = sorted(filtered_unique)
        if len(filtered_unique_list) > 1:
            filtered_diff = np.diff(filtered_unique_list)
            filtered_avg = np.mean(filtered_diff)
            filtered_std = np.std(filtered_diff)
        else:
            filtered_avg = 0
            filtered_std = 0
        print("\n[Statistics excluding last two layers]")
        print(f"Total threshold exceeded points: {filtered_total}")
        print(f"Occurred in {filtered_num_unique} different steps, avg interval: {filtered_avg:.2f}, std: {filtered_std}")
        if filtered_num_unique > 0:
            print(f"Average layers exceeded per step: {filtered_total / filtered_num_unique:.2f}")

    # Plotting
    columns = list(zip(*U_data))

    plt.figure(figsize=figsize)
    x_values = list(range(n_steps))

    special_indices = []
    for j, col_values in enumerate(columns):
        lbl = get_layer_label(j, num_of_layers, weight_tie)
        is_special = is_special_layer(j, num_of_layers, weight_tie)
        lw = 3.0 if is_special else 1.5
        line, = plt.plot(x_values, col_values, alpha=0.5, linewidth=lw, label=lbl)
        if is_special:
            special_indices.append(j)
            # label the line at its right end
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
    plt.ylabel("U = cumsum (with Threshold Reset)")
    plt.xticks()
    plt.yticks()
    plt.grid(True)
    _thr_lbl = (f'Threshold={thr[0]:.3g}' if thr[0] == thr[-1]
                else f'Threshold={thr[0]:.3g}$\\to${thr[-1]:.3g}')
    plt.plot(x_values, thr, color='r', linestyle='--', linewidth=2, alpha=0.7, label=_thr_lbl)

    leg = plt.legend(
        loc="upper left",
        bbox_to_anchor=(1.02, 1),
        ncol=2,
        title="Legend",
        title_fontsize="large",
        borderaxespad=0,
        frameon=True,
    )
    # bold the legend entries for embed, lm_head and norm
    for idx, text in enumerate(leg.get_texts()):
        if idx in special_indices:
            text.set_fontweight('bold')

    plt.tight_layout()

    savefig(plt.gcf(), save)
    if show_plot:
        plt.show()

    # Output reset statistics
    print("\n" + "="*80)
    print("Threshold exceeded statistics by layer:")
    print("="*80)
    print(f"{'Layer':<20} {'Count':<12} {'Avg Interval':<20} {'Variance':<15}")
    print("-"*80)

    for j in range(n_cols):
        if reset_count[j] > 0:
            lbl = get_layer_label(j, num_of_layers, weight_tie)

            steps = reset_steps[j]
            if len(steps) > 1:
                intervals = np.diff(steps)
                avg_interval = np.mean(intervals)
                var_interval = np.var(intervals)
            elif len(steps) == 1:
                avg_interval = n_steps
                var_interval = 0
            else:
                avg_interval = 0
                var_interval = 0

            print(f"{lbl:<20} {reset_count[j]:<12} {avg_interval:<20.2f} {var_interval:<15.2f}")

    print("="*80)

    # Save cumsum data to JSON if output path is provided
    if output_json_path is not None:
        with open(output_json_path, "w", encoding="utf-8") as f:
            for row in U_data:
                f.write(json.dumps(row.tolist()) + "\n")
        print(f"\nCumsum data saved to: {output_json_path}")

    return U_data, reset_count, reset_steps


