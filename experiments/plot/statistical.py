"""
Statistical plotting module for training time and checkpoint size comparisons.
"""
import numpy as np
import matplotlib.pyplot as plt
from typing import Dict, Optional, List


def plot_training_time(
    labels: List[str],
    data: Dict[str, np.ndarray],
    bar_colors: Optional[Dict[str, str]] = None,
    hatches: Optional[Dict[str, str]] = None,
    y_cap: float = 100,
    figsize: tuple = (14, 7),
    save_path: Optional[str] = None,
    show_plot: bool = True
):
    """
    Plot training time comparison bar chart.

    Args:
        labels: Model labels (x-axis)
        data: Dictionary of method name -> numpy array of values
        bar_colors: Dictionary of method name -> color
        hatches: Dictionary of method name -> hatch pattern
        y_cap: Y-axis cap value (values above will be truncated visually)
        figsize: Figure size
        save_path: Path to save the figure (optional)
        show_plot: Whether to display the plot
    """
    if bar_colors is None:
        bar_colors = {
            "Net Training Time": "gray",
            "DeepSpeed": "#1b9e77",
            "GEMINI": "violet",
            "LowDiff": "pink",
            "LayerCheck": "red",
        }

    if hatches is None:
        hatches = {
            "Net Training Time": "",
            "DeepSpeed": "\\\\",
            "GEMINI": "//",
            "LowDiff": "--",
            "LayerCheck": "",
        }

    series_names = list(data.keys())
    n_series = len(series_names)
    x = np.arange(len(labels))
    width = 0.13
    spacing = 1.15
    offsets = (np.arange(n_series) - (n_series - 1) / 2.0) * width * spacing

    all_vals = np.concatenate([v for v in data.values()])
    ymax = y_cap if y_cap is not None else np.max(all_vals) * 1.15

    fig, ax = plt.subplots(figsize=figsize)

    for name, dx in zip(series_names, offsets):
        values = data[name]
        display_vals = np.minimum(values, ymax)

        bars = ax.bar(
            x + dx,
            display_vals,
            width,
            color=bar_colors.get(name, None),
            edgecolor="black",
            hatch=hatches.get(name, ""),
            label=name,
        )

        y_off = ymax * 0.02
        for rect, v, disp in zip(bars, values, display_vals):
            ax.text(
                rect.get_x() + rect.get_width() / 2.0,
                (ymax if v > ymax else disp) + y_off,
                f"{v:.1f}",
                ha="center",
                va="bottom",
                fontsize=19,
                weight="bold"
            )

    ax.set_ylabel("Training Time (minutes)", fontsize=22)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=22)
    ax.set_ylim(0, ymax)
    ax.tick_params(axis="y", labelsize=18)
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    ax.legend(
        ncol=2, fontsize=18,
        handlelength=1.2, handleheight=0.8,
        borderpad=0.3, labelspacing=0.3,
        columnspacing=0.8, loc="upper left"
    )

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=200)

    if show_plot:
        plt.show()


def plot_total_checkpoint_size(
    models: List[str],
    series: Dict[str, np.ndarray],
    colors: Optional[Dict[str, str]] = None,
    ymax: float = 5000,
    figsize: tuple = (10, 5),
    save_path: Optional[str] = None,
    show_plot: bool = True
):
    """
    Plot total checkpoint size comparison bar chart.

    Args:
        models: Model names (x-axis)
        series: Dictionary of method name -> numpy array of values
        colors: Dictionary of method name -> color
        ymax: Y-axis maximum value
        figsize: Figure size
        save_path: Path to save the figure (optional)
        show_plot: Whether to display the plot
    """
    if colors is None:
        colors = {
            "Default": "#4f81bd",
            "LowDiff": "purple",
            "LayerCheck": "orange",
        }

    x = np.arange(len(models))
    width = 0.25
    offsets = [-width, 0.0, width]

    fig, ax = plt.subplots(figsize=figsize)

    for (name, values), dx in zip(series.items(), offsets):
        display_vals = np.minimum(values, ymax)
        bars = ax.bar(
            x + dx,
            display_vals,
            width,
            color=colors.get(name, None),
            label=name,
            edgecolor="black"
        )

        for rect, v, disp in zip(bars, values, display_vals):
            if v > ymax:
                ax.text(
                    rect.get_x() + rect.get_width() / 2,
                    ymax + 100,
                    f"{v:.0f}",
                    ha="center",
                    va="bottom",
                    fontsize=16,
                    weight="bold"
                )
            else:
                ax.text(
                    rect.get_x() + rect.get_width() / 2,
                    disp + 50,
                    f"{v:.0f}",
                    ha="center",
                    va="bottom",
                    fontsize=16,
                    weight="bold"
                )

    ax.set_ylim(0, ymax)
    ax.set_ylabel("Total Checkpoint Size (GB)", fontsize=20)
    ax.set_xlabel("Model", fontsize=20)
    ax.set_xticks(x)
    ax.set_xticklabels(models, fontsize=20)
    ax.tick_params(axis="y", labelsize=16)
    ax.legend(
        loc="upper right",
        fontsize=13,
        handlelength=1.2,
        handleheight=0.8,
        borderpad=0.3,
        labelspacing=0.3,
    )

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=200)

    if show_plot:
        plt.show()


def plot_avg_checkpoint_size(
    models: List[str],
    series: Dict[str, np.ndarray],
    colors: Optional[Dict[str, str]] = None,
    ymax: float = 20,
    figsize: tuple = (10, 5),
    save_path: Optional[str] = None,
    show_plot: bool = True
):
    """
    Plot average single checkpoint size comparison bar chart.

    Args:
        models: Model names (x-axis)
        series: Dictionary of method name -> numpy array of values
        colors: Dictionary of method name -> color
        ymax: Y-axis maximum value
        figsize: Figure size
        save_path: Path to save the figure (optional)
        show_plot: Whether to display the plot
    """
    if colors is None:
        colors = {
            "Default": "#4f81bd",
            "LowDiff": "purple",
            "LayerCheck": "orange",
        }

    x = np.arange(len(models))
    width = 0.25
    offsets = [-width, 0.0, width]

    fig, ax = plt.subplots(figsize=figsize)

    for (name, values), dx in zip(series.items(), offsets):
        display_vals = np.minimum(values, ymax)
        bars = ax.bar(
            x + dx, display_vals, width,
            color=colors.get(name, None), edgecolor="black",
            label=name
        )

        for rect, v, disp in zip(bars, values, display_vals):
            if v > ymax:
                ax.text(
                    rect.get_x() + rect.get_width()/2.,
                    ymax + 0.3, f"{v:.2f}",
                    ha="center", va="bottom",
                    fontsize=16,
                    weight="bold"
                )
            else:
                ax.text(
                    rect.get_x() + rect.get_width()/2.,
                    disp + 0.3, f"{v:.2f}",
                    ha="center", va="bottom", fontsize=16,
                    weight="bold"
                )

    ax.set_ylim(0, ymax)
    ax.set_ylabel("Average Single Checkpoint Size (GB)", fontsize=17)
    ax.set_xlabel("Model", fontsize=20)
    ax.set_xticks(x)
    ax.set_xticklabels(models, fontsize=20)
    ax.tick_params(axis="y", labelsize=16)

    ax.legend(
        loc="upper right",
        fontsize=13,
        handlelength=1.2,
        handleheight=0.8,
        borderpad=0.3,
        labelspacing=0.3,
    )

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=200)

    if show_plot:
        plt.show()


def plot_recovery_time(
    methods: List[str],
    t_extra: np.ndarray,
    t_loading: np.ndarray,
    t_retrain: np.ndarray,
    figsize: tuple = (6, 3.6),
    save_path: Optional[str] = None,
    show_plot: bool = True
):
    """
    Plot recovery time decomposition stacked bar chart.

    Args:
        methods: Method names
        t_extra: Extra/decompress time for each method
        t_loading: Loading time for each method
        t_retrain: Retraining time for each method
        figsize: Figure size
        save_path: Path to save the figure (optional)
        show_plot: Whether to display the plot
    """
    x = np.arange(len(methods))
    width = 0.6

    fig, ax = plt.subplots(figsize=figsize)

    bar1 = ax.bar(x, t_extra, width, label=r"$t_{\mathrm{extra}}$",
                  edgecolor="black", linewidth=0.8, hatch="///")
    bar2 = ax.bar(x, t_loading, width, bottom=t_extra, label=r"$t_{\mathrm{loading}}$ (est.)",
                  edgecolor="black", linewidth=0.8, hatch="\\\\\\")
    bar3 = ax.bar(x, t_retrain, width, bottom=t_extra+t_loading, label=r"$t_{\mathrm{retraining}}$ (est.)",
                  edgecolor="black", linewidth=0.8, hatch="xxx")

    totals = t_extra + t_loading + t_retrain
    for xi, total in zip(x, totals):
        ax.text(xi, total + max(1e-6, 0.01*totals.max() if totals.max() > 0 else 0.1),
                f"{total:.1f}s", ha="center", va="bottom", fontsize=9)

    ax.set_xticks(x)
    ax.set_xticklabels(methods)
    ax.set_ylabel("Recovery time (s)")
    ax.set_title("Recovery time decomposition on Qwen2.5-7B")
    ax.set_ylim(0, (totals.max()*1.15 if totals.max() > 0 else 1.0))

    leg = ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.18), frameon=False, fontsize=9)

    ax.grid(axis="y", linestyle="--", linewidth=0.6, alpha=0.6)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, bbox_inches="tight", dpi=300)

    if show_plot:
        plt.show()
