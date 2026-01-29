"""
Risk calculation module.
"""
import json
import numpy as np
from typing import Dict, List, Tuple, Optional
import matplotlib.pyplot as plt


def calculate_risk(
    reset_steps: List[List[int]],
    num_of_layers: int,
    total_steps: int,
    layer_weights: Optional[Dict[str, float]] = None,
    weight_tie: bool = True
) -> Tuple[np.ndarray, Dict]:
    """
    Calculate risk at each step based on weighted sum of (step_now - step_last_ckpt).

    Args:
        reset_steps: List of reset steps for each column (from threshold_reset)
        num_of_layers: Number of layers in the model
        total_steps: Total number of steps
        layer_weights: Dict with weights for each category:
            - "attention layer": weight for all transformer layers
            - "embeddings": weight for embeddings
            - "lm_head": weight for lm_head
            - "others": weight for others (norm, etc.)
            If None, uses equal weights.
        weight_tie: Whether weight tying is used

    Returns:
        risk_per_step: Array of risk values at each step
        info: Dict with additional information
    """
    n_cols = len(reset_steps)

    # Default weights (equal)
    if layer_weights is None:
        layer_weights = {
            "attention layer": 0.6 / num_of_layers,
            "embeddings": 0.2,
            "lm_head": 0.2,
            "norm": 0,
        }

    # Normalize weights
    total_weight = sum(layer_weights.values())
    layer_weights = {k: v / total_weight for k, v in layer_weights.items()}

    # Map column index to category
    def get_category(j: int) -> str:
        if j == 0:
            return "others"
        if not weight_tie:
            if j == num_of_layers + 1:
                return "lm_head"
            elif j == num_of_layers + 2:
                return "embeddings"
            else:
                return f"attention layer {j-1}"
        else:
            if j == num_of_layers + 1:
                return "embeddings"
            else:
                return f"attention layer {j-1}"

    # Calculate weight for each column
    # For attention layers, distribute the weight evenly
    attention_count = num_of_layers
    col_weights = np.zeros(n_cols)

    for j in range(n_cols):
        cat = get_category(j)
        if cat.startswith("attention layer"):
            col_weights[j] = layer_weights.get("attention layer", 0) / attention_count
        else:
            col_weights[j] = layer_weights.get(cat, 0)

    # Normalize column weights
    col_weights = col_weights / np.sum(col_weights)

    # Calculate last checkpoint step for each column at each step
    last_ckpt_step = np.zeros((total_steps, n_cols), dtype=int)

    for j in range(n_cols):
        steps = sorted(reset_steps[j]) if reset_steps[j] else []
        step_idx = 0
        for i in range(total_steps):
            # Find the last reset step before or at current step
            while step_idx < len(steps) and steps[step_idx] <= i:
                step_idx += 1
            if step_idx > 0:
                last_ckpt_step[i, j] = steps[step_idx - 1]
            else:
                last_ckpt_step[i, j] = 0  # No checkpoint yet

    # Calculate (step_now - step_last_ckpt) for each column
    step_indices = np.arange(total_steps).reshape(-1, 1)
    delta_steps = step_indices - last_ckpt_step

    # Calculate weighted risk at each step
    risk_per_step = np.sum(delta_steps * col_weights, axis=1) / total_steps

    info = {
        "col_weights": col_weights,
        "layer_weights": layer_weights,
        "delta_steps": delta_steps,
        "last_ckpt_step": last_ckpt_step,
    }

    return risk_per_step, info


def plot_risk(
    risk_per_step: np.ndarray,
    figsize: tuple = (20, 6),
    show_plot: bool = True,
    save_path: Optional[str] = None
):
    """
    Plot risk over steps.

    Args:
        risk_per_step: Array of risk values at each step
        figsize: Figure size
        show_plot: Whether to display the plot
        save_path: Path to save the figure (optional)
    """
    # Find max and valleys first for plotting
    max_risk = np.max(risk_per_step)
    max_step = np.argmax(risk_per_step)

    # Find local minima (valleys)
    valleys = []
    for i in range(1, len(risk_per_step) - 1):
        if risk_per_step[i] < risk_per_step[i-1] and risk_per_step[i] < risk_per_step[i+1]:
            valleys.append((i, risk_per_step[i]))

    plt.figure(figsize=figsize)

    x_values = np.arange(len(risk_per_step))
    plt.plot(x_values, risk_per_step, linewidth=1.5, color='red', alpha=0.8)
    plt.fill_between(x_values, risk_per_step, alpha=0.3, color='red')

    # Mark max point
    plt.scatter([max_step], [max_risk], color='darkred', s=100, zorder=5, label=f'Max: step {max_step}')

    # # Mark valleys (top 20 deepest)
    # if valleys:
    #     valleys_sorted = sorted(valleys, key=lambda x: x[1])[:20]
    #     valley_steps = [v[0] for v in valleys_sorted]
    #     valley_risks = [v[1] for v in valleys_sorted]
    #     plt.scatter(valley_steps, valley_risks, color='blue', s=80, zorder=5, marker='v', label='Valleys')

    # plt.xlabel("Steps", fontsize=20)
    # plt.ylabel("Risk (weighted avg steps since last ckpt)", fontsize=20)
    # plt.xticks(fontsize=16)
    # plt.yticks(fontsize=16)
    # plt.grid(True, alpha=0.5)
    # plt.legend(fontsize=14)
    # plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=200)

    if show_plot:
        plt.show()

    # Statistics
    print(f"Risk statistics:")
    print(f"  Mean: {np.mean(risk_per_step):.2f}")
    print(f"  Max: {max_risk:.2f} at step {max_step}")
    print(f"  Min: {np.min(risk_per_step):.2f}")
    print(f"  Std: {np.std(risk_per_step):.2f}")

    print(f"\nValleys (local minima): {len(valleys)} found")
    if valleys:
        valleys_sorted = sorted(valleys, key=lambda x: x[1])
        print("  Top 20 deepest valleys:")
        for step, risk in valleys_sorted[:20]:
            print(f"    Step {step}: risk = {risk:.2f}")


def _simulate_threshold_reset(data: np.ndarray, threshold: float) -> List[List[int]]:
    """
    Simulate threshold reset for given data and threshold.
    Returns reset_steps for each column.
    """
    n_steps, n_cols = data.shape
    reset_steps = [[] for _ in range(n_cols)]
    current_cumsum = np.zeros(n_cols, dtype=np.float64)

    for i in range(n_steps):
        current_cumsum += data[i]
        for j in range(n_cols):
            if current_cumsum[j] > threshold:
                reset_steps[j].append(i)
                current_cumsum[j] = 0

    return reset_steps


def _recover_delta_from_cumsum(data: np.ndarray) -> np.ndarray:
    """
    Recover original delta values from cumulative sum data with threshold resets.

    When cumsum[i] < cumsum[i-1], a reset occurred, so delta[i] = cumsum[i].
    Otherwise, delta[i] = cumsum[i] - cumsum[i-1].

    Args:
        data: Array of shape (n_steps, n_cols) with cumulative sums that have been reset

    Returns:
        delta: Array of shape (n_steps, n_cols) with recovered delta values
    """
    n_steps, n_cols = data.shape
    delta = np.zeros_like(data)

    # First step: delta is the cumsum value itself
    delta[0] = data[0]

    for i in range(1, n_steps):
        for j in range(n_cols):
            if data[i, j] >= data[i-1, j]:
                # Normal accumulation
                delta[i, j] = data[i, j] - data[i-1, j]
            else:
                # Reset occurred, current value is the delta after reset
                delta[i, j] = data[i, j]

    return delta


def threshold_risk_analysis(
    json_path: str,
    num_of_layers: int,
    threshold_min: float,
    threshold_max: float,
    num_points: int = 50,
    log_scale: bool = True,
    metric: str = "max",  # "max" or "mean"
    layer_weights: Optional[Dict[str, float]] = None,
    weight_tie: bool = True,
    figsize: tuple = (14, 8),
    show_plot: bool = True,
    save_path: Optional[str] = None
) -> Dict:
    """
    Analyze risk across different threshold values.

    Args:
        json_path: Path to relative_update_perstep.jsonl
        num_of_layers: Number of layers in the model
        threshold_min: Minimum threshold value
        threshold_max: Maximum threshold value
        num_points: Number of threshold points to evaluate
        log_scale: Whether to use log scale for threshold values
        metric: "max" for max risk, "mean" for mean risk
        layer_weights: Weights for each layer category
        weight_tie: Whether weight tying is used
        figsize: Figure size
        show_plot: Whether to display the plot
        save_path: Path to save the figure

    Returns:
        Dict with analysis results
    """
    # Load data
    rows = []
    with open(json_path, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            rows.append(json.loads(s))
    data = np.array(rows, dtype=np.float64)
    total_steps = data.shape[0]

    # Generate threshold values
    if log_scale:
        thresholds = np.logspace(np.log10(threshold_min), np.log10(threshold_max), num_points)
    else:
        thresholds = np.linspace(threshold_min, threshold_max, num_points)

    # Calculate risk for each threshold
    max_risks = []
    mean_risks = []
    max_risk_steps = []

    for thr in thresholds:
        reset_steps = _simulate_threshold_reset(data, thr)
        risk_per_step, _ = calculate_risk(
            reset_steps=reset_steps,
            num_of_layers=num_of_layers,
            total_steps=total_steps,
            layer_weights=layer_weights,
            weight_tie=weight_tie
        )
        max_risks.append(np.max(risk_per_step))
        mean_risks.append(np.mean(risk_per_step))
        max_risk_steps.append(np.argmax(risk_per_step))

    max_risks = np.array(max_risks)
    mean_risks = np.array(mean_risks)
    max_risk_steps = np.array(max_risk_steps)

    # Choose metric
    if metric == "max":
        y_values = max_risks
        y_label = "Max Risk"
    else:
        y_values = mean_risks
        y_label = "Mean Risk"

    # Normalize for knee detection (max-min normalization)
    y_min, y_max = y_values.min(), y_values.max()
    if y_max > y_min:
        y_normalized = (y_values - y_min) / (y_max - y_min)
    else:
        y_normalized = np.zeros_like(y_values)

    # Also normalize x (thresholds)
    if log_scale:
        x_for_knee = np.log10(thresholds)
    else:
        x_for_knee = thresholds
    x_min, x_max = x_for_knee.min(), x_for_knee.max()
    if x_max > x_min:
        x_normalized = (x_for_knee - x_min) / (x_max - x_min)
    else:
        x_normalized = np.zeros_like(x_for_knee)

    # Find knee point using perpendicular distance method
    # Line from first point to last point
    p1 = np.array([x_normalized[0], y_normalized[0]])
    p2 = np.array([x_normalized[-1], y_normalized[-1]])
    line_vec = p2 - p1
    line_len = np.linalg.norm(line_vec)

    if line_len > 0:
        line_unit = line_vec / line_len
        distances = []
        for i in range(len(x_normalized)):
            p = np.array([x_normalized[i], y_normalized[i]])
            v = p - p1
            # Perpendicular distance
            dist = np.abs(np.cross(line_unit, v))
            distances.append(dist)
        knee_idx = np.argmax(distances)
    else:
        knee_idx = len(thresholds) // 2

    knee_threshold = thresholds[knee_idx]
    knee_risk = y_values[knee_idx]

    # Find step closest to mean risk (for the chosen metric)
    if metric == "mean":
        # For mean metric, find threshold where mean is closest to overall mean
        overall_mean = np.mean(y_values)
        closest_idx = np.argmin(np.abs(y_values - overall_mean))
        closest_threshold = thresholds[closest_idx]
        closest_risk = y_values[closest_idx]
    else:
        closest_idx = None
        closest_threshold = None
        closest_risk = None

    # Plotting
    fig, ax1 = plt.subplots(figsize=figsize)

    # Main curve with all points marked
    if log_scale:
        ax1.semilogx(thresholds, y_values, 'b-', linewidth=2, label=y_label)
    else:
        ax1.plot(thresholds, y_values, 'b-', linewidth=2, label=y_label)

    # Mark all num_points
    ax1.scatter(thresholds, y_values, color='blue', s=50, zorder=4, alpha=0.8,
                edgecolors='darkblue', linewidths=0.5, label=f'Sample points (n={len(thresholds)})')

    # Annotate each point with threshold and risk value
    for i, (thr, risk) in enumerate(zip(thresholds, y_values)):
        ax1.annotate(f'thr={thr:.2f}\nrisk={risk:.2f}',
                     xy=(thr, risk),
                     xytext=(5, 5),
                     textcoords='offset points',
                     fontsize=8,
                     alpha=0.7)

    # Mark knee point (larger, different color)
    ax1.scatter([knee_threshold], [knee_risk], color='red', s=200, zorder=6,
                marker='o', edgecolors='darkred', linewidths=2,
                label=f'Knee: thr={knee_threshold:.2f}, {y_label.lower()}={knee_risk:.2f}')

    # Mark max point
    max_idx = np.argmax(y_values)

    # Mark min point
    min_idx = np.argmin(y_values)

    ax1.set_xlabel("Threshold", fontsize=18)
    ax1.set_ylabel(y_label, fontsize=18, color='b')
    ax1.tick_params(axis='both', labelsize=14)
    ax1.tick_params(axis='y', labelcolor='b')
    ax1.grid(True, alpha=0.5)

    # Secondary y-axis: checkpoint count (approximation)
    ax2 = ax1.twinx()
    # Estimate total checkpoints for each threshold
    ckpt_counts = []
    for thr in thresholds:
        reset_steps = _simulate_threshold_reset(data, thr)
        total_ckpts = sum(len(s) for s in reset_steps)
        ckpt_counts.append(total_ckpts)
    ckpt_counts = np.array(ckpt_counts)

    if log_scale:
        ax2.semilogx(thresholds, ckpt_counts, 'g--', linewidth=1.5, alpha=0.7, label='Total Checkpoints')
    else:
        ax2.plot(thresholds, ckpt_counts, 'g--', linewidth=1.5, alpha=0.7, label='Total Checkpoints')
    ax2.set_ylabel("Total Checkpoints", fontsize=18, color='g')
    ax2.tick_params(axis='y', labelcolor='g', labelsize=14)

    # Combined legend
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper right', fontsize=12)

    plt.title(f"Threshold vs {y_label} Analysis", fontsize=20)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=200)

    if show_plot:
        plt.show()

    # Print results
    print("=" * 70)
    print("Threshold Risk Analysis Results")
    print("=" * 70)
    print(f"Threshold range: [{threshold_min:.2f}, {threshold_max:.2f}]")
    print(f"Number of points: {num_points} ({'log' if log_scale else 'linear'} scale)")
    print(f"Metric: {metric}")
    print()
    print(f"Knee point:")
    print(f"  Threshold: {knee_threshold:.4f}")
    print(f"  {y_label}: {knee_risk:.4f}")
    print(f"  Checkpoint count: {ckpt_counts[knee_idx]}")
    print()
    print(f"Max {y_label}:")
    print(f"  Threshold: {thresholds[max_idx]:.4f}")
    print(f"  {y_label}: {y_values[max_idx]:.4f}")
    print(f"  Max risk step: {max_risk_steps[max_idx]}")
    print()
    print(f"Min {y_label}:")
    print(f"  Threshold: {thresholds[min_idx]:.4f}")
    print(f"  {y_label}: {y_values[min_idx]:.4f}")
    print("=" * 70)

    return {
        "thresholds": thresholds,
        "max_risks": max_risks,
        "mean_risks": mean_risks,
        "max_risk_steps": max_risk_steps,
        "ckpt_counts": ckpt_counts,
        "knee_idx": knee_idx,
        "knee_threshold": knee_threshold,
        "knee_risk": knee_risk,
        "y_normalized": y_normalized,
    }


def threshold_risk_analysis_from_cumsum(
    json_path: str,
    num_of_layers: int,
    threshold_min: float,
    threshold_max: float,
    num_points: int = 50,
    log_scale: bool = True,
    metric: str = "max",
    layer_weights: Optional[Dict[str, float]] = None,
    weight_tie: bool = True,
    figsize: tuple = (14, 8),
    show_plot: bool = True,
    save_path: Optional[str] = None
) -> Dict:
    """
    Analyze risk across different threshold values from cumsum data with resets.

    This function is for data that is already cumulative sum with threshold resets.
    It first recovers the original delta values, then performs threshold analysis.

    Args:
        json_path: Path to jsonl file with cumsum data (already accumulated with resets)
        num_of_layers: Number of layers in the model
        threshold_min: Minimum threshold value
        threshold_max: Maximum threshold value
        num_points: Number of threshold points to evaluate
        log_scale: Whether to use log scale for threshold values
        metric: "max" for max risk, "mean" for mean risk
        layer_weights: Weights for each layer category
        weight_tie: Whether weight tying is used
        figsize: Figure size
        show_plot: Whether to display the plot
        save_path: Path to save the figure

    Returns:
        Dict with analysis results
    """
    # Load cumsum data
    rows = []
    with open(json_path, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            rows.append(json.loads(s))
    cumsum_data = np.array(rows, dtype=np.float64)

    # Recover original delta values
    delta_data = _recover_delta_from_cumsum(cumsum_data)
    total_steps = delta_data.shape[0]

    # Generate threshold values
    if log_scale:
        thresholds = np.logspace(np.log10(threshold_min), np.log10(threshold_max), num_points)
    else:
        thresholds = np.linspace(threshold_min, threshold_max, num_points)

    # Calculate risk for each threshold
    max_risks = []
    mean_risks = []
    max_risk_steps = []

    for thr in thresholds:
        reset_steps = _simulate_threshold_reset(delta_data, thr)
        risk_per_step, _ = calculate_risk(
            reset_steps=reset_steps,
            num_of_layers=num_of_layers,
            total_steps=total_steps,
            layer_weights=layer_weights,
            weight_tie=weight_tie
        )
        max_risks.append(np.max(risk_per_step))
        mean_risks.append(np.mean(risk_per_step))
        max_risk_steps.append(np.argmax(risk_per_step))

    max_risks = np.array(max_risks)
    mean_risks = np.array(mean_risks)
    max_risk_steps = np.array(max_risk_steps)

    # Choose metric
    if metric == "max":
        y_values = max_risks
        y_label = "Max Risk"
    else:
        y_values = mean_risks
        y_label = "Mean Risk"

    # Normalize for knee detection
    y_min, y_max = y_values.min(), y_values.max()
    if y_max > y_min:
        y_normalized = (y_values - y_min) / (y_max - y_min)
    else:
        y_normalized = np.zeros_like(y_values)

    if log_scale:
        x_for_knee = np.log10(thresholds)
    else:
        x_for_knee = thresholds
    x_min, x_max = x_for_knee.min(), x_for_knee.max()
    if x_max > x_min:
        x_normalized = (x_for_knee - x_min) / (x_max - x_min)
    else:
        x_normalized = np.zeros_like(x_for_knee)

    # Find knee point
    p1 = np.array([x_normalized[0], y_normalized[0]])
    p2 = np.array([x_normalized[-1], y_normalized[-1]])
    line_vec = p2 - p1
    line_len = np.linalg.norm(line_vec)

    if line_len > 0:
        line_unit = line_vec / line_len
        distances = []
        for i in range(len(x_normalized)):
            p = np.array([x_normalized[i], y_normalized[i]])
            v = p - p1
            dist = np.abs(np.cross(line_unit, v))
            distances.append(dist)
        knee_idx = np.argmax(distances)
    else:
        knee_idx = len(thresholds) // 2

    knee_threshold = thresholds[knee_idx]
    knee_risk = y_values[knee_idx]

    # Plotting
    fig, ax1 = plt.subplots(figsize=figsize)

    if log_scale:
        ax1.semilogx(thresholds, y_values, 'b-', linewidth=2, label=y_label)
    else:
        ax1.plot(thresholds, y_values, 'b-', linewidth=2, label=y_label)

    ax1.scatter(thresholds, y_values, color='blue', s=50, zorder=4, alpha=0.8,
                edgecolors='darkblue', linewidths=0.5, label=f'Sample points (n={len(thresholds)})')

    for i, (thr, risk) in enumerate(zip(thresholds, y_values)):
        ax1.annotate(f'thr={thr:.2f}\nrisk={risk:.2f}',
                     xy=(thr, risk),
                     xytext=(5, 5),
                     textcoords='offset points',
                     fontsize=8,
                     alpha=0.7)

    ax1.scatter([knee_threshold], [knee_risk], color='red', s=200, zorder=6,
                marker='o', edgecolors='darkred', linewidths=2,
                label=f'Knee: thr={knee_threshold:.2f}, {y_label.lower()}={knee_risk:.2f}')

    max_idx = np.argmax(y_values)
    min_idx = np.argmin(y_values)

    ax1.set_xlabel("Threshold", fontsize=18)
    ax1.set_ylabel(y_label, fontsize=18, color='b')
    ax1.tick_params(axis='both', labelsize=14)
    ax1.tick_params(axis='y', labelcolor='b')
    ax1.grid(True, alpha=0.5)

    # Secondary y-axis: checkpoint count
    ax2 = ax1.twinx()
    ckpt_counts = []
    for thr in thresholds:
        reset_steps = _simulate_threshold_reset(delta_data, thr)
        total_ckpts = sum(len(s) for s in reset_steps)
        ckpt_counts.append(total_ckpts)
    ckpt_counts = np.array(ckpt_counts)

    if log_scale:
        ax2.semilogx(thresholds, ckpt_counts, 'g--', linewidth=1.5, alpha=0.7, label='Total Checkpoints')
    else:
        ax2.plot(thresholds, ckpt_counts, 'g--', linewidth=1.5, alpha=0.7, label='Total Checkpoints')
    ax2.set_ylabel("Total Checkpoints", fontsize=18, color='g')
    ax2.tick_params(axis='y', labelcolor='g', labelsize=14)

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper right', fontsize=12)

    plt.title(f"Threshold vs {y_label} Analysis (from cumsum)", fontsize=20)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=200)

    if show_plot:
        plt.show()

    # Print results
    print("=" * 70)
    print("Threshold Risk Analysis Results (from cumsum data)")
    print("=" * 70)
    print(f"Threshold range: [{threshold_min:.2f}, {threshold_max:.2f}]")
    print(f"Number of points: {num_points} ({'log' if log_scale else 'linear'} scale)")
    print(f"Metric: {metric}")
    print()
    print(f"Knee point:")
    print(f"  Threshold: {knee_threshold:.4f}")
    print(f"  {y_label}: {knee_risk:.4f}")
    print(f"  Checkpoint count: {ckpt_counts[knee_idx]}")
    print()
    print(f"Max {y_label}:")
    print(f"  Threshold: {thresholds[max_idx]:.4f}")
    print(f"  {y_label}: {y_values[max_idx]:.4f}")
    print(f"  Max risk step: {max_risk_steps[max_idx]}")
    print()
    print(f"Min {y_label}:")
    print(f"  Threshold: {thresholds[min_idx]:.4f}")
    print(f"  {y_label}: {y_values[min_idx]:.4f}")
    print("=" * 70)

    return {
        "thresholds": thresholds,
        "max_risks": max_risks,
        "mean_risks": mean_risks,
        "max_risk_steps": max_risk_steps,
        "ckpt_counts": ckpt_counts,
        "knee_idx": knee_idx,
        "knee_threshold": knee_threshold,
        "knee_risk": knee_risk,
        "y_normalized": y_normalized,
        "delta_data": delta_data,  # Also return recovered delta for inspection
    }


def find_threshold_bounds(
    json_path: str,
    num_of_layers: int,
    weight_tie: bool = True,
    is_cumsum: bool = True
) -> Dict:
    """
    Find threshold bounds:
    1. no_ckpt_threshold: threshold >= this => no checkpoint
    2. max_ckpt_threshold: threshold <= this => every step saves all layers
    """
    rows = []
    with open(json_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line.strip()))
    data = np.array(rows, dtype=np.float64)
    n_steps, n_cols = data.shape

    delta_data = _recover_delta_from_cumsum(data) if is_cumsum else data

    # No-ckpt: max cumsum without any reset
    cumsum_no_reset = np.cumsum(delta_data, axis=0)
    no_ckpt_threshold = np.max(cumsum_no_reset[-1, :])
    no_ckpt_col = np.argmax(cumsum_no_reset[-1, :])

    # Max-ckpt: min single-step delta (if threshold < this, every step triggers)
    min_deltas = []
    for j in range(n_cols):
        pos = delta_data[:, j][delta_data[:, j] > 0]
        min_deltas.append(np.min(pos) if len(pos) > 0 else np.inf)
    min_deltas = np.array(min_deltas)
    max_ckpt_threshold = np.min(min_deltas[min_deltas < np.inf])
    max_ckpt_col = np.argmin(min_deltas)

    def get_label(j):
        if j == 0: return "norm"
        if not weight_tie:
            if j == num_of_layers + 1:
                return "lm_head"
            elif j == num_of_layers + 2:
                return "embedding"
        else:
            if j == num_of_layers + 1:
                return "embedding"
        return f"layer {j-1}"

    print("=" * 60)
    print(f"NO-CKPT THRESHOLD:  >= {no_ckpt_threshold:.6f}")
    print(f"  (determined by {get_label(no_ckpt_col)})")
    print(f"MAX-CKPT THRESHOLD: <= {max_ckpt_threshold:.6e}")
    print(f"  (determined by {get_label(max_ckpt_col)})")
    print("=" * 60)

    return {
        'no_ckpt_threshold': no_ckpt_threshold,
        'max_ckpt_threshold': max_ckpt_threshold,
        'no_ckpt_col': no_ckpt_col,
        'max_ckpt_col': max_ckpt_col,
        'no_ckpt_layer': get_label(no_ckpt_col),
        'max_ckpt_layer': get_label(max_ckpt_col),
    }
