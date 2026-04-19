"""Checkpoint-trigger visualizations from checkpoint_flags.jsonl."""
from __future__ import annotations
import json
from collections import Counter
from pathlib import Path
from typing import Optional, Union

import matplotlib.pyplot as plt

from ._style import (
    FIGSIZE, DEFAULT_COLORS,
    apply_defaults, style_override, savefig,
)


def _read_flags(base_path: Union[str, Path]) -> list[dict]:
    """Return list of `{"flag": [layer_ids], "step": N}` entries."""
    path = Path(base_path) / "logs" / "checkpoint_flags.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"checkpoint_flags.jsonl not found under {base_path}/logs/")
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _infer_num_layers(base_path: Union[str, Path]) -> Optional[int]:
    """Parse `layer_num:` from experiment_info.txt if present."""
    info = Path(base_path) / "meta" / "experiment_info.txt"
    if not info.exists():
        return None
    for line in info.read_text().splitlines():
        if line.strip().startswith("layer_num:"):
            try:
                return int(line.split(":", 1)[1].strip())
            except (ValueError, IndexError):
                return None
    return None


def plot_checkpoint_flags_scatter(
    base_path: Union[str, Path],
    *,
    num_of_layers: Optional[int] = None,
    figsize: tuple[float, float] = FIGSIZE["double"],
    title: Optional[str] = None,
    color: str = DEFAULT_COLORS[3],
    xlabel: str = "Step",
    ylabel: str = "Layer index",
    marker: str = "s",
    marker_size: float = 12.0,
    rc_overrides: Optional[dict] = None,
    save: Optional[Union[str, Path]] = None,
    show_plot: bool = True,
) -> plt.Figure:
    """Sparse scatter: x=step, y=layer, point = that layer saved at that step.

    Shows checkpoint trigger distribution over (step, layer) plane.
    """
    apply_defaults()
    rows = _read_flags(base_path)
    if num_of_layers is None:
        num_of_layers = _infer_num_layers(base_path)

    xs, ys = [], []
    for r in rows:
        step = r["step"]
        for lid in r.get("flag", []):
            xs.append(step)
            ys.append(lid)

    with style_override(rc_overrides):
        fig, ax = plt.subplots(figsize=figsize)
        ax.scatter(xs, ys, s=marker_size, marker=marker, color=color,
                   alpha=0.75, edgecolors="none")
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        if num_of_layers is not None:
            # +2 for embed / norm / (lm_head if untied) beyond the main layers.
            ax.set_ylim(-1, num_of_layers + 3)
        if title:
            ax.set_title(title)
        else:
            ax.set_title(f"Checkpoint triggers  (N={len(xs)})")
        fig.tight_layout()
        savefig(fig, save)
        if show_plot:
            plt.show()
    return fig


def plot_per_layer_save_count(
    base_path: Union[str, Path],
    *,
    num_of_layers: Optional[int] = None,
    figsize: tuple[float, float] = FIGSIZE["single"],
    title: Optional[str] = None,
    color: str = DEFAULT_COLORS[0],
    xlabel: str = "Layer index",
    ylabel: str = "Save count",
    rc_overrides: Optional[dict] = None,
    save: Optional[Union[str, Path]] = None,
    show_plot: bool = True,
) -> plt.Figure:
    """Bar chart: per-layer total save count across the whole run.

    Reads {base_path}/logs/checkpoint_flags.jsonl.
    """
    apply_defaults()
    rows = _read_flags(base_path)
    if num_of_layers is None:
        num_of_layers = _infer_num_layers(base_path)

    counter: Counter[int] = Counter()
    for r in rows:
        for lid in r.get("flag", []):
            counter[lid] += 1
    if counter:
        max_layer = max(counter.keys())
    else:
        max_layer = (num_of_layers or 0) + 2
    x = list(range(max_layer + 1))
    y = [counter.get(i, 0) for i in x]

    with style_override(rc_overrides):
        fig, ax = plt.subplots(figsize=figsize)
        ax.bar(x, y, color=color, edgecolor="none")
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        if title:
            ax.set_title(title)
        fig.tight_layout()
        savefig(fig, save)
        if show_plot:
            plt.show()
    return fig


__all__ = ["plot_checkpoint_flags_scatter", "plot_per_layer_save_count"]
