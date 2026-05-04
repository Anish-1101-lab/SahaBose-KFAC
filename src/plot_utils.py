"""
Shared plotting utilities for SABER-KFAC experiment scripts.

Provides two helpers used by ag_news.py, snli.py, and squad.py:
  - extract_loss_history  : pulls per-step train/eval losses from a HuggingFace
                            Trainer log_history list into a plain dict of lists.
  - plot_loss_histories   : renders a two-panel train/eval loss comparison figure
                            for all optimizers and saves it to disk.
"""

from __future__ import annotations

import os
from typing import Mapping

import matplotlib.pyplot as plt


def extract_loss_history(log_history: list[dict]) -> dict[str, list[float]]:
    """Extract step-level train and epoch-level eval losses from Trainer log history.

    HuggingFace Trainer appends one dict per logging event. Training steps contain
    a ``"loss"`` key; evaluation events contain ``"eval_loss"``. This function
    separates the two streams and returns them as plain lists.
    """
    train_loss = [entry["loss"] for entry in log_history if "loss" in entry and "eval_loss" not in entry]
    eval_loss = [entry["eval_loss"] for entry in log_history if "eval_loss" in entry]
    return {"train": train_loss, "eval": eval_loss}


def plot_loss_histories(
    histories: Mapping[str, Mapping[str, list[float]]],
    save_path: str,
    title: str,
) -> str:
    """Render a two-panel loss comparison figure and save it to disk.

    Left panel shows per-step training loss; right panel shows per-epoch eval loss.
    Each optimizer in ``histories`` gets its own line in both panels.

    Returns the resolved path to the saved figure so callers can print it.
    """
    fig, (ax_train, ax_eval) = plt.subplots(1, 2, figsize=(12, 4))
    fig.patch.set_facecolor("white")

    for opt_name, history in histories.items():
        train_vals = history.get("train", [])
        eval_vals = history.get("eval", [])

        if train_vals:
            ax_train.plot(
                range(1, len(train_vals) + 1),
                train_vals,
                label=opt_name,
                linewidth=2.0,
                alpha=0.9,
            )
        if eval_vals:
            ax_eval.plot(
                range(1, len(eval_vals) + 1),
                eval_vals,
                label=opt_name,
                marker="o",
                linewidth=2.0,
                alpha=0.9,
            )

    ax_train.set_title("Train Loss")
    ax_train.set_xlabel("Step")
    ax_train.set_ylabel("Loss")
    ax_train.grid(alpha=0.3)
    ax_train.minorticks_on()
    ax_train.grid(which="minor", alpha=0.15)
    ax_train.legend()

    ax_eval.set_title("Eval Loss")
    ax_eval.set_xlabel("Epoch")
    ax_eval.set_ylabel("Loss")
    ax_eval.grid(alpha=0.3)
    ax_eval.minorticks_on()
    ax_eval.grid(which="minor", alpha=0.15)
    ax_eval.legend()

    fig.suptitle(title, fontsize=14, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))

    save_path = os.path.abspath(save_path)
    fig.savefig(save_path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"\nLoss plot saved -> {save_path}")
    return save_path
