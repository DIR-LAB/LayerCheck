"""Training-health plots: loss / grad-norm / lr curves from loss_curve.jsonl."""
from __future__ import annotations
import json
from pathlib import Path
from typing import Optional, Union

import matplotlib.pyplot as plt

from ._style import (
    FIGSIZE, DEFAULT_COLORS,
    apply_defaults, style_override, savefig,
)


def _read_loss_curve(base_path: Union[str, Path]) -> list[dict]:
    path = Path(base_path) / "logs" / "loss_curve.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"loss_curve.jsonl not found under {base_path}/logs/")
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def plot_loss_curve(
    base_path: Union[str, Path],
    *,
    figsize: tuple[float, float] = FIGSIZE["single"],
    title: Optional[str] = None,
    color: str = DEFAULT_COLORS[0],
    xlabel: str = "Step",
    ylabel: str = "Loss",
    include_grad_norm: bool = True,
    include_lr: bool = False,
    rc_overrides: Optional[dict] = None,
    save: Optional[Union[str, Path]] = None,
    show_plot: bool = True,
) -> plt.Figure:
    """Plot loss vs step from `{base_path}/logs/loss_curve.jsonl`.

    Optionally overlay grad_norm (right Y axis) and/or lr (twin right axis further offset).
    Returns the Figure so caller can further tweak or save.
    """
    apply_defaults()
    rows = _read_loss_curve(base_path)
    steps = [r["step"] for r in rows]
    losses = [r["loss"] for r in rows]

    with style_override(rc_overrides):
        fig, ax = plt.subplots(figsize=figsize)
        ax.plot(steps, losses, color=color, linewidth=1.6, label="loss")
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel, color=color)
        ax.tick_params(axis="y", labelcolor=color)

        handles, labels = [ax.lines[0]], ["loss"]

        if include_grad_norm and any(r.get("grad_norm") is not None for r in rows):
            gn = [r.get("grad_norm") for r in rows]
            ax2 = ax.twinx()
            gn_color = DEFAULT_COLORS[1]
            line2, = ax2.plot(steps, gn, color=gn_color, linewidth=1.0,
                              linestyle="--", label="grad_norm")
            ax2.set_ylabel("grad_norm", color=gn_color)
            ax2.tick_params(axis="y", labelcolor=gn_color)
            handles.append(line2); labels.append("grad_norm")

        if include_lr and any(r.get("lr") is not None for r in rows):
            lr = [r.get("lr") for r in rows]
            ax3 = ax.twinx()
            ax3.spines["right"].set_position(("outward", 40))
            lr_color = DEFAULT_COLORS[2]
            line3, = ax3.plot(steps, lr, color=lr_color, linewidth=1.0,
                              linestyle=":", label="lr")
            ax3.set_ylabel("lr", color=lr_color)
            ax3.tick_params(axis="y", labelcolor=lr_color)
            handles.append(line3); labels.append("lr")

        if title:
            ax.set_title(title)
        ax.legend(handles, labels, loc="best", frameon=False)
        fig.tight_layout()
        savefig(fig, save)
        if show_plot:
            plt.show()
    return fig


__all__ = ["plot_loss_curve"]
