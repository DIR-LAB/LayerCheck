"""Cross-run (ablation) comparison plots.

All functions take a list of run directories and produce a single aggregate
figure. Typical use: sweep threshold / model / dataset across a set of runs
and contrast the key metrics on one panel.
"""
from __future__ import annotations
import json
from pathlib import Path
from typing import Optional, Sequence, Union

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

from ._style import (
    FIGSIZE, DEFAULT_COLORS,
    apply_defaults, style_override, savefig,
)


# ---------- shared helpers ----------

def _load_loss(run_path: Union[str, Path]) -> tuple[list[int], list[float]]:
    p = Path(run_path) / "logs" / "loss_curve.jsonl"
    rows = [json.loads(x) for x in p.read_text().splitlines() if x.strip()]
    return [r["step"] for r in rows], [r["loss"] for r in rows]


def _load_flag_count(run_path: Union[str, Path]) -> int:
    p = Path(run_path) / "logs" / "checkpoint_flags.jsonl"
    if not p.exists():
        return 0
    return sum(1 for x in p.read_text().splitlines() if x.strip())


def _load_flag_layer_events(run_path: Union[str, Path]) -> int:
    """Sum of (layers saved in each event). Ie cumulative layer-save count."""
    p = Path(run_path) / "logs" / "checkpoint_flags.jsonl"
    if not p.exists():
        return 0
    total = 0
    for line in p.read_text().splitlines():
        if not line.strip():
            continue
        obj = json.loads(line)
        total += len(obj.get("flag", []))
    return total


# ---------- plot functions ----------

def plot_loss_overlay(
    run_paths: Sequence[Union[str, Path]],
    labels: Sequence[str],
    *,
    figsize: tuple[float, float] = FIGSIZE["single"],
    title: Optional[str] = None,
    colors: Sequence[str] = DEFAULT_COLORS,
    xlabel: str = "Step",
    ylabel: str = "Loss",
    ylim: Optional[tuple[float, float]] = None,
    rc_overrides: Optional[dict] = None,
    save: Optional[Union[str, Path]] = None,
    show_plot: bool = True,
) -> plt.Figure:
    """Overlay loss curves from multiple runs. Ablation quality-preservation figure."""
    apply_defaults()
    if len(run_paths) != len(labels):
        raise ValueError("run_paths and labels must have the same length")

    with style_override(rc_overrides):
        fig, ax = plt.subplots(figsize=figsize)
        for i, (rp, lab) in enumerate(zip(run_paths, labels)):
            steps, losses = _load_loss(rp)
            ax.plot(steps, losses, color=colors[i % len(colors)],
                    linewidth=0.7, label=lab)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        if ylim is not None:
            ax.set_ylim(ylim)
        ax.yaxis.set_major_locator(mticker.MultipleLocator(0.02))
        ax.grid(True, linewidth=0.4, alpha=0.5)
        if title:
            ax.set_title(title)
        ax.legend(frameon=False, loc="best")
        fig.tight_layout()
        savefig(fig, save)
        if show_plot:
            plt.show()
    return fig


def plot_ckpt_count_vs_threshold(
    run_paths: Sequence[Union[str, Path]],
    thresholds: Sequence[float],
    *,
    figsize: tuple[float, float] = FIGSIZE["single"],
    title: Optional[str] = None,
    color: str = DEFAULT_COLORS[0],
    xlabel: str = "Threshold",
    ylabel: str = "Checkpoint triggers",
    log_x: bool = True,
    rc_overrides: Optional[dict] = None,
    save: Optional[Union[str, Path]] = None,
    show_plot: bool = True,
) -> plt.Figure:
    """Total checkpoint-trigger count vs threshold. Expect monotonic decrease."""
    apply_defaults()
    if len(run_paths) != len(thresholds):
        raise ValueError("run_paths and thresholds must have the same length")
    counts = [_load_flag_count(p) for p in run_paths]

    with style_override(rc_overrides):
        fig, ax = plt.subplots(figsize=figsize)
        ax.plot(thresholds, counts, marker="o", linewidth=1.5, color=color)
        if log_x:
            ax.set_xscale("log")
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        if title:
            ax.set_title(title)
        fig.tight_layout()
        savefig(fig, save)
        if show_plot:
            plt.show()
    return fig


def plot_ckpt_storage_vs_threshold(
    run_paths: Sequence[Union[str, Path]],
    thresholds: Sequence[float],
    *,
    layer_size_bytes: Optional[float] = None,
    full_ckpt_bytes: Optional[float] = None,
    baseline_trigger_count: Optional[int] = None,
    figsize: tuple[float, float] = FIGSIZE["single"],
    title: Optional[str] = None,
    color: str = DEFAULT_COLORS[0],
    baseline_color: str = DEFAULT_COLORS[3],
    xlabel: str = "Threshold",
    ylabel: str = "Cumulative checkpoint size (MB)",
    log_x: bool = True,
    rc_overrides: Optional[dict] = None,
    save: Optional[Union[str, Path]] = None,
    show_plot: bool = True,
) -> plt.Figure:
    """Approximate cumulative ckpt storage vs threshold.

    Storage is estimated as (# layer-save events) * layer_size_bytes.
    If `full_ckpt_bytes` is also supplied, a horizontal baseline line
    (full_ckpt_bytes * baseline_trigger_count) is drawn for comparison.

    If `layer_size_bytes` is None, the y-axis uses normalized "layer-events"
    (count of saved-layers summed across all triggers).
    """
    apply_defaults()
    if len(run_paths) != len(thresholds):
        raise ValueError("run_paths and thresholds must have the same length")
    events = [_load_flag_layer_events(p) for p in run_paths]
    if layer_size_bytes is not None:
        y = [e * layer_size_bytes / (1024 ** 2) for e in events]
    else:
        y = events
        ylabel = "Layer-save events (count)"

    with style_override(rc_overrides):
        fig, ax = plt.subplots(figsize=figsize)
        ax.plot(thresholds, y, marker="s", linewidth=1.5, color=color,
                label="streaming")
        if full_ckpt_bytes is not None and baseline_trigger_count is not None:
            baseline = full_ckpt_bytes * baseline_trigger_count / (1024 ** 2)
            ax.axhline(baseline, color=baseline_color, linestyle="--",
                       linewidth=1.2, label="full ckpt × N")
            ax.legend(frameon=False, loc="best")
        if log_x:
            ax.set_xscale("log")
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        if title:
            ax.set_title(title)
        fig.tight_layout()
        savefig(fig, save)
        if show_plot:
            plt.show()
    return fig


__all__ = [
    "plot_loss_overlay",
    "plot_ckpt_count_vs_threshold",
    "plot_ckpt_storage_vs_threshold",
]
