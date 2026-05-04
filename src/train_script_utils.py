"""
Shared plotting utilities for SABER-KFAC training scripts.

plot_two_panel_metrics : renders a side-by-side figure with two metrics (e.g.
                         train loss on the left, eval accuracy on the right)
                         across multiple optimizers and saves it to disk.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import matplotlib.pyplot as plt


def plot_two_panel_metrics(
    series_by_name: Mapping[str, Mapping[str, Sequence[float]]],
    *,
    save_plot: str,
    suptitle: str,
    left_metric: str,
    left_title: str,
    left_xlabel: str,
    left_ylabel: str,
    right_metric: str,
    right_title: str,
    right_xlabel: str,
    right_ylabel: str,
    optimizer_colors: Mapping[str, str] | None = None,
    default_color: str = "#888888",
) -> None:
    fig, (ax_left, ax_right) = plt.subplots(1, 2, figsize=(14, 5))
    fig.patch.set_facecolor("white")

    for name, metrics in series_by_name.items():
        color = optimizer_colors.get(name, default_color) if optimizer_colors else default_color
        left_values = metrics.get(left_metric, [])
        right_values = metrics.get(right_metric, [])

        if left_values:
            ax_left.plot(
                range(1, len(left_values) + 1),
                left_values,
                label=name,
                color=color,
                linewidth=2.0,
                alpha=0.9,
            )
        if right_values:
            ax_right.plot(
                range(1, len(right_values) + 1),
                right_values,
                label=name,
                color=color,
                linewidth=2.0,
                marker="o",
                alpha=0.9,
            )

    for ax, title, xlabel, ylabel in [
        (ax_left, left_title, left_xlabel, left_ylabel),
        (ax_right, right_title, right_xlabel, right_ylabel),
    ]:
        ax.set_title(title)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.3)
        ax.minorticks_on()
        ax.grid(which="minor", alpha=0.15)
        ax.legend()

    fig.suptitle(suptitle, fontsize=14, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(save_plot, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"\nPlot saved -> {save_plot}")