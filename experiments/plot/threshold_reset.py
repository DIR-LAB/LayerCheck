"""
Threshold reset analysis and plotting module.
"""
import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from typing import List, Tuple, Optional, Union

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


def load_and_cumsum_with_threshold_reset(
    json_path: str,
    num_of_layers: int,
    threshold: float,
    weight_tie: bool = True,
    figsize: tuple = FIGSIZE["double"],
    show_plot: bool = True,
    save: Optional[Union[str, Path]] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[List[int]]]:
    """
    Read JSON file, compute cumulative sum with threshold reset.

    When U = cumsum exceeds threshold, reset cumsum to 0.

    Args:
        json_path: Path to JSON file (original data, not cumsum)
        num_of_layers: Number of layers in the LLM
        threshold: Threshold value, reset when U > threshold
        weight_tie: Whether weight tying is used (False if has lm_head column)
        figsize: Figure size
        show_plot: Whether to display the plot

    Returns:
        cumsum_data: Cumulative sum data
        U_data: U values (cumsum with resets)
        reset_count: Reset count for each column
        reset_steps: List of reset steps for each column
    """
    apply_defaults()
    # Read JSON file (original data)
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

    # Initialize
    cumsum_data = np.zeros((n_steps, n_cols), dtype=np.float64)
    U_data = np.zeros((n_steps, n_cols), dtype=np.float64)
    delta = np.ones(n_cols, dtype=np.int64)
    current_cumsum = np.zeros(n_cols, dtype=np.float64)
    reset_count = np.zeros(n_cols, dtype=int)
    reset_steps = [[] for _ in range(n_cols)]

    # Process step by step
    for i in range(n_steps):
        # Accumulate current step value
        current_cumsum += data[i]

        # Calculate U = cumsum
        U = current_cumsum

        # Save current state
        cumsum_data[i] = current_cumsum.copy()
        U_data[i] = U.copy()

        # Check if each column needs reset
        for j in range(n_cols):
            if U[j] > threshold:
                # Record reset info
                reset_count[j] += 1
                reset_steps[j].append(i)
                # Reset: cumsum to 0, delta to 1
                current_cumsum[j] = 0
                delta[j] = 0

        # Increase delta
        delta += 1

    # Statistics
    total_threshold_exceeded = np.sum(reset_count)

    unique_steps = set()
    for steps_list in reset_steps:
        unique_steps.update(steps_list)
    num_unique_steps = len(unique_steps)

    unique_steps = list(unique_steps)
    unique_steps.sort()
    if len(unique_steps) > 1:
        diff = np.diff(unique_steps)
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
        filtered_total_threshold_exceeded = np.sum(filtered_reset_count)
        filtered_reset_steps = reset_steps[:-2]
        filtered_unique_steps = set()
        for steps_list in filtered_reset_steps:
            filtered_unique_steps.update(steps_list)
        filtered_num_unique_steps = len(filtered_unique_steps)
        filtered_unique_steps = list(filtered_unique_steps)
        filtered_unique_steps.sort()
        if len(filtered_unique_steps) > 1:
            filtered_diff = np.diff(filtered_unique_steps)
            filtered_avg = np.mean(filtered_diff)
            filtered_std = np.std(filtered_diff)
        else:
            filtered_avg = 0
            filtered_std = 0
        print("\n[Statistics excluding last two layers]")
        print(f"Total threshold exceeded points: {filtered_total_threshold_exceeded}")
        print(f"Occurred in {filtered_num_unique_steps} different steps, avg interval: {filtered_avg:.2f}, std: {filtered_std}")
        if filtered_num_unique_steps > 0:
            print(f"Average layers exceeded per step: {filtered_total_threshold_exceeded / filtered_num_unique_steps:.2f}")

    # Plotting (using U_data)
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
    plt.ylabel("U = cumsum (with Threshold Reset)")
    plt.xticks()
    plt.yticks()
    plt.grid(True)
    plt.plot(x_values, [threshold]*len(x_values), color='r', linestyle='--', linewidth=2, alpha=0.7, label=f'Threshold={threshold}')

    leg = plt.legend(
        loc="upper left",
        bbox_to_anchor=(1.02, 1),
        ncol=2,
        title="Legend",
        title_fontsize="large",
        borderaxespad=0,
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

    return cumsum_data, U_data, reset_count, reset_steps


def plot_cumsum_json_with_threshold(
    json_path: str,
    num_of_layers: int,
    threshold: float,
    weight_tie: bool = True,
    figsize: tuple = FIGSIZE["double"],
    show_plot: bool = True,
    save: Optional[Union[str, Path]] = None,
) -> Tuple[np.ndarray, np.ndarray, List[List[int]]]:
    """
    Read JSON file with already processed cumsum data and plot directly.

    Data has already been processed with threshold reset, just plot with threshold line.
    Detect reset points from the data (where value drops significantly).

    Args:
        json_path: Path to JSON file (already processed cumsum data)
        num_of_layers: Number of layers in the LLM
        threshold: Threshold value for reference line
        weight_tie: Whether weight tying is used (False if has lm_head column)
        figsize: Figure size
        show_plot: Whether to display the plot

    Returns:
        data: The loaded data array
        reset_count: Reset count for each column
        reset_steps: List of reset steps for each column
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

    # Detect reset points (where value drops, i.e., current < previous)
    reset_count = np.zeros(n_cols, dtype=int)
    reset_steps = [[] for _ in range(n_cols)]

    for i in range(1, n_steps):
        for j in range(n_cols):
            # Reset detected when value drops (current < previous)
            if data[i, j] < data[i-1, j]:
                reset_count[j] += 1
                reset_steps[j].append(i)

    # Plotting
    columns = list(zip(*data))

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
    plt.ylabel("U = cumsum (with Threshold Reset)")
    plt.xticks()
    plt.yticks()
    plt.grid(True)
    plt.plot(x_values, [threshold]*len(x_values), color='r', linestyle='--', linewidth=2, alpha=0.7, label=f'Threshold={threshold}')

    leg = plt.legend(
        loc="upper left",
        bbox_to_anchor=(1.02, 1),
        ncol=2,
        title="Legend",
        title_fontsize="large",
        borderaxespad=0,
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

    return data, reset_count, reset_steps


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
    new_threshold: float,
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
        new_threshold: New threshold value to apply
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
            if current_cumsum[j] > new_threshold:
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
    plt.ylabel("U = cumsum (with Threshold Reset)")
    plt.xticks()
    plt.yticks()
    plt.grid(True)
    plt.plot(x_values, [new_threshold]*len(x_values), color='r', linestyle='--', linewidth=2, alpha=0.7, label=f'Threshold={new_threshold}')

    leg = plt.legend(
        loc="upper left",
        bbox_to_anchor=(1.02, 1),
        ncol=2,
        title="Legend",
        title_fontsize="large",
        borderaxespad=0,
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


def plot_per_step_delta(
    json_path: str,
    num_of_layers: int,
    weight_tie: bool = True,
    start_step: int = 0,
    figsize: tuple = FIGSIZE["double"],
    show_plot: bool = True,
    save: Optional[Union[str, Path]] = None,
) -> np.ndarray:
    """
    Plot per-step delta updates (recovered from cumsum with resets).

    Args:
        json_path: Path to JSON file (cumsum data with resets)
        num_of_layers: Number of layers
        weight_tie: Whether weight tying is used
        start_step: Start step for display
        figsize: Figure size
        show_plot: Whether to display

    Returns:
        delta_data: Recovered per-step delta
    """
    apply_defaults()
    # Load data
    rows = []
    with open(json_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line.strip()))
    data = np.array(rows, dtype=np.float64)
    n_steps, n_cols = data.shape

    # Recover delta from cumsum
    delta_data = _recover_delta_from_cumsum(data)
    print(f"Data shape: {n_steps} steps x {n_cols} columns")
    print(f"Mean delta: {np.mean(delta_data):.6f}")

    # Plotting
    plt.figure(figsize=figsize)
    x_values = list(range(start_step, n_steps))
    delta_slice = delta_data[start_step:, :]
    columns = list(zip(*delta_slice))

    special_indices = []
    for j, col_values in enumerate(columns):
        lbl = get_layer_label(j, num_of_layers, weight_tie)
        is_spec = is_special_layer(j, num_of_layers, weight_tie)
        lw = 3.0 if is_spec else 1.5
        line, = plt.plot(x_values, col_values, alpha=0.5, linewidth=lw, label=lbl)
        if is_spec:
            special_indices.append(j)
            plt.annotate(lbl, xy=(x_values[0], col_values[0]),
                        xytext=(5, 0), textcoords='offset points', fontweight='bold', color=line.get_color(), va='center')

    plt.xlabel("Steps")
    plt.ylabel("Per-step Delta Update")
    plt.xticks()
    plt.yticks()
    plt.grid(True)

    leg = plt.legend(loc="upper left", bbox_to_anchor=(1.02, 1), ncol=2,
                     title="Legend", title_fontsize="large", frameon=True)
    for idx, text in enumerate(leg.get_texts()):
        if idx in special_indices:
            text.set_fontweight('bold')

    plt.tight_layout()
    savefig(plt.gcf(), save)
    if show_plot:
        plt.show()

    return delta_data
