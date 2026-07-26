"""Cross-run (ablation) comparison plots.

All functions take a list of run directories and produce a single aggregate
figure. Typical use: sweep threshold / model / dataset across a set of runs
and contrast the key metrics on one panel.
"""
from __future__ import annotations
import json
import re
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


def _load_loss_from_trainer_state(json_path: Union[str, Path]) -> tuple[list[int], list[float]]:
    """Extract (steps, losses) from a HF trainer_state.json log_history."""
    with open(json_path) as f:
        data = json.load(f)
    steps, losses = [], []
    for entry in data.get("log_history", []):
        if "loss" in entry and "step" in entry:
            steps.append(entry["step"])
            losses.append(entry["loss"])
    return steps, losses


def _load_loss_from_log(log_path: Union[str, Path]) -> tuple[list[int], list[float]]:
    """Parse a HuggingFace-style loss.log and return (steps, losses).

    Loss entries look like: ``2026-02-03 05:44:02 {'loss': 0.974, ...}``
    Step-timer lines:       ``... [step-timer] step=10 | ...``

    We infer ``logging_steps`` from step-timer intervals and the number of
    loss entries between them, then assign a step to each loss entry.
    """
    text = Path(log_path).read_text()
    lines = text.splitlines()

    # Collect loss values and step-timer steps in order of appearance
    loss_re = re.compile(r"\{.*'loss':\s*([\d.]+)")
    timer_re = re.compile(r"\[step-timer\]\s*step=(\d+)")

    losses: list[float] = []
    # (index_in_losses_before_this_timer, step_value)
    timer_marks: list[tuple[int, int]] = []

    for line in lines:
        m_loss = loss_re.search(line)
        if m_loss:
            losses.append(float(m_loss.group(1)))
            continue
        m_timer = timer_re.search(line)
        if m_timer:
            timer_marks.append((len(losses), int(m_timer.group(1))))

    if not losses:
        return [], []

    # Infer logging_steps from timer marks
    logging_steps = 1
    if len(timer_marks) >= 2:
        # Use consecutive timer pairs to estimate
        (idx0, s0), (idx1, s1) = timer_marks[0], timer_marks[1]
        n_between = idx1 - idx0
        if n_between > 0:
            logging_steps = (s1 - s0) // n_between

    if logging_steps < 1:
        logging_steps = 1

    # First step: if we have a timer mark, back-calculate; otherwise assume logging_steps
    if timer_marks:
        first_timer_idx, first_timer_step = timer_marks[0]
        first_step = first_timer_step - first_timer_idx * logging_steps
        if first_step < logging_steps:
            first_step = logging_steps
    else:
        first_step = logging_steps

    steps = [first_step + i * logging_steps for i in range(len(losses))]
    return steps, losses






# ---------- plot functions ----------

def plot_loss_overlay(
    run_paths: Sequence[Union[str, Path]],
    labels: Sequence[str],
    *,
    step_offsets: Optional[Sequence[int]] = None,
    smooth_steps: int = 1,
    figsize: tuple[float, float] = FIGSIZE["single"],
    title: Optional[str] = None,
    colors: Sequence[str] = DEFAULT_COLORS,
    xlabel: str = "Step",
    ylabel: str = "Loss",
    xlim: Optional[tuple[Optional[float], Optional[float]]] = None,
    ylim: Optional[tuple[Optional[float], Optional[float]]] = None,
    show_final_loss: bool = True,
    show_legend: bool = True,
    rc_overrides: Optional[dict] = None,
    save: Optional[Union[str, Path]] = None,
    show_plot: bool = True,
) -> plt.Figure:
    """Overlay loss curves from multiple runs. Ablation quality-preservation figure.

    Each entry in *run_paths* can be:
    - a run directory (loads ``logs/loss_curve.jsonl``)
    - a path to a ``.log`` file (parses HF-style training log for loss entries)
    - a path to a ``trainer_state.json`` file (parses HF trainer state)

    *step_offsets*: optional per-run start step. Steps before this value
    are skipped (not plotted). Use to trim the early portion of a curve.

    *smooth_steps*: average the loss over blocks of this many steps before
    plotting. With ``logging_steps: 1`` a per-step curve is noisy, and 5 gives
    the readable curve at the cost of hiding single-step spikes.
    """
    apply_defaults()
    if len(run_paths) != len(labels):
        raise ValueError("run_paths and labels must have the same length")
    if step_offsets is not None and len(step_offsets) != len(run_paths):
        raise ValueError("step_offsets must have the same length as run_paths")

    with style_override(rc_overrides):
        fig, ax = plt.subplots(figsize=figsize)
        for i, (rp, lab) in enumerate(zip(run_paths, labels)):
            rp = Path(rp)
            if rp.is_file() and rp.suffix == ".json":
                steps, losses = _load_loss_from_trainer_state(rp)
            elif rp.is_file() and rp.suffix == ".log":
                steps, losses = _load_loss_from_log(rp)
            else:
                steps, losses = _load_loss(rp)
            if step_offsets is not None and step_offsets[i] > 0:
                pairs = [(s, l) for s, l in zip(steps, losses) if s >= step_offsets[i]]
                if pairs:
                    steps, losses = zip(*pairs)
                else:
                    steps, losses = [], []
            if steps and smooth_steps > 1:
                # Block mean, labelled by the last step in each block. A trailing
                # partial block is dropped so every point averages the same count.
                n = (len(steps) // smooth_steps) * smooth_steps
                steps = [steps[k + smooth_steps - 1] for k in range(0, n, smooth_steps)]
                losses = [sum(losses[k:k + smooth_steps]) / smooth_steps
                          for k in range(0, n, smooth_steps)]
            if steps and show_final_loss:
                # Find loss at step 1690, or use the last step
                target_losses = [l for s, l in zip(steps, losses) if s == 1690]
                if target_losses:
                    lab = f"{lab} (1690: {target_losses[-1]:.4f})"
                else:
                    lab = f"{lab} ({steps[-1]}: {losses[-1]:.4f})"
            ax.plot(steps, losses, color=colors[i % len(colors)],
                    linewidth=0.7, label=lab)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        if xlim is not None:
            ax.set_xlim(xlim)
        if ylim is not None:
            ax.set_ylim(ylim)
        # Tick count adapts to the data range instead of a fixed 0.05 spacing,
        # which crowded the axis on runs whose loss barely moves.
        ax.yaxis.set_major_locator(mticker.MaxNLocator(nbins=6, steps=[1, 2, 2.5, 5, 10]))
        ax.grid(True, linewidth=0.4, alpha=0.5)
        if title:
            ax.set_title(title)
        if show_legend:
            ax.legend(frameon=False, loc="upper left")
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
