"""
Staleness calculation module.
"""
import json
import numpy as np
from typing import Dict, Tuple, Optional
import matplotlib.pyplot as plt

from ._style import FIGSIZE, apply_defaults, savefig, style_override


def calculate_staleness(
    checkpoint_path: str,
    num_of_layers: int,
    total_steps: int,
    layer_weights: Optional[Dict[str, float]] = None,
    weight_tie: bool = True,
    full_ckpt_interval: int = 100
) -> Tuple[np.ndarray, Dict]:
    """
    Calculate staleness at each step based on weighted sum of (step_now - step_last_ckpt).

    Args:
        checkpoint_path: Path to checkpoint JSONL file with format:
            {"flag": [col_indices], "step": step_number}
        num_of_layers: Number of layers in the model
        total_steps: Total number of steps
        layer_weights: Dict with weights for each category:
            - "attention layer": weight for all transformer layers
            - "embeddings": weight for embeddings
            - "lm_head": weight for lm_head
            - "others": weight for others (norm, etc.)
            If None, uses equal weights.
        weight_tie: Whether weight tying is used
        full_ckpt_interval: Step number for a single full checkpoint (all layers), default 100. Set to 0 to disable.

    Returns:
        staleness_per_step: Array of staleness values at each step
        info: Dict with additional information
    """
    # Calculate n_cols based on model structure
    # norm + layers + embedding (+ lm_head if not weight_tie)
    n_cols = 1 + num_of_layers + 1 + (0 if weight_tie else 1)

    # Parse checkpoint JSONL to build reset_steps
    reset_steps = [[] for _ in range(n_cols)]
    with open(checkpoint_path, "r") as f:
        for line in f:
            if line.strip():
                record = json.loads(line.strip())
                step = record["step"]
                flags = record["flag"]
                for col_idx in flags:
                    if col_idx < n_cols:
                        reset_steps[col_idx].append(step)

    # Add full checkpoint at specific step (e.g., step 100)
    if full_ckpt_interval > 0 and full_ckpt_interval < total_steps:
        for j in range(n_cols):
            reset_steps[j].append(full_ckpt_interval)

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

    # Calculate weighted staleness at each step
    staleness_per_step = np.sum(delta_steps * col_weights, axis=1)

    info = {
        "col_weights": col_weights,
        "layer_weights": layer_weights,
        "delta_steps": delta_steps,
        "last_ckpt_step": last_ckpt_step,
    }

    return staleness_per_step, info






def plot_staleness(
    staleness_per_step: np.ndarray,
    info: Optional[Dict] = None,
    figsize: tuple = FIGSIZE["double"],
    show_plot: bool = True,
    save_path: Optional[str] = None,
    rc_overrides: Optional[Dict] = None,
    save: Optional[str] = None,
):
    """
    Plot staleness over steps.

    Two curves:
      - Red:  weighted average staleness (staleness_per_step)
      - Blue: max staleness across all layers (derived from info["delta_steps"])

    Args:
        staleness_per_step: Array of weighted-avg staleness at each step
        info: Dict returned by calculate_staleness (must contain "delta_steps")
        figsize: Figure size
        show_plot: Whether to display the plot
        save_path: Path to save the figure (optional, legacy)
        rc_overrides: Temporary rcParams overrides
        save: Path to save the figure (preferred over save_path)
    """
    apply_defaults()
    out = save or save_path

    # Compute max staleness per step from delta_steps
    max_staleness = None
    if info is not None and "delta_steps" in info:
        max_staleness = np.max(info["delta_steps"], axis=1)

    x_values = np.arange(len(staleness_per_step))

    with style_override(rc_overrides):
        fig, ax = plt.subplots(figsize=figsize)

        # Weighted avg (red)
        ax.plot(x_values, staleness_per_step, linewidth=1.5, color='red', alpha=0.8,
                label='weighted avg staleness')
        ax.fill_between(x_values, staleness_per_step, alpha=0.2, color='red')

        # Max staleness (blue)
        if max_staleness is not None:
            ax.plot(x_values, max_staleness, linewidth=1.0, color='#1f77b4', alpha=0.4,
                    label='max staleness')

        # Mark max point of weighted avg. Keep this out of `max_staleness`, which holds the
        # per-step max across layers used above and in the statistics below.
        peak_value = np.max(staleness_per_step)
        max_step = np.argmax(staleness_per_step)
        ax.scatter([max_step], [peak_value], color='darkred', s=350, zorder=5,
                   marker='*', edgecolors='white', linewidths=2)
        ax.annotate(
            f'Max weighted avg: ({max_step}, {peak_value:.2f})',
            xy=(max_step, peak_value), xytext=(15, 15),
            textcoords='offset points', fontweight='bold', color='darkred',
            bbox=dict(boxstyle='round,pad=0.3', facecolor='#FFFACD', alpha=0.9,
                      edgecolor='red', linewidth=1.5),
        )

        ax.set_xlabel("Steps")
        ax.set_ylabel("Staleness")
        ax.grid(True, alpha=0.4, linestyle='--')
        ax.legend(loc='upper right')

        plt.tight_layout()
        savefig(fig, out)
        if show_plot:
            plt.show()

    # Statistics
    print(f"Staleness statistics (weighted avg):")
    print(f"  Mean: {np.mean(staleness_per_step):.2f}")
    print(f"  Max:  {peak_value:.2f} at step {max_step}")
    print(f"  Min:  {np.min(staleness_per_step):.2f}")
    if max_staleness is not None:
        print(f"Staleness statistics (max across layers):")
        print(f"  Mean: {np.mean(max_staleness):.2f}")
        print(f"  Max:  {np.max(max_staleness):.2f} at step {np.argmax(max_staleness)}")
        print(f"  Min:  {np.min(max_staleness):.2f}")












