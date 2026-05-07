"""
Shared utilities for SAHABOSE-KFAC experiment and training scripts.

This module consolidates the former plot_utils.py, run_utils.py, and
train_script_utils.py helpers into one import surface.
"""

from __future__ import annotations

import json
import os
import sys
import types
from atexit import register as register_atexit
from collections.abc import Mapping, Sequence
from datetime import datetime
from io import TextIOBase
from pathlib import Path

import matplotlib.pyplot as plt
import yaml


def _normalize_config_value(value):
    """Convert YAML-style optional sentinels to Python None recursively."""
    if isinstance(value, str) and value.strip().lower() in {"none", "null"}:
        return None
    if isinstance(value, dict):
        return {key: _normalize_config_value(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_normalize_config_value(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_normalize_config_value(item) for item in value)
    return value


def load_config(path: str) -> types.SimpleNamespace:
    """Load a YAML config file and return a SimpleNamespace for dot-style access.

    Usage in scripts::

        parser = argparse.ArgumentParser()
        parser.add_argument("--config", required=True)
        args = load_config(parser.parse_args().config)
        # Then use args.learning_rate, args.epochs, etc.
    """
    with open(path, "r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if data is None:
        data = {}
    data = _normalize_config_value(data)
    return types.SimpleNamespace(**data)


def extract_loss_history(log_history: list[dict]) -> dict[str, list[float]]:
    """Extract train and eval losses from a HuggingFace Trainer log history."""
    train_loss = [entry["loss"] for entry in log_history if "loss" in entry and "eval_loss" not in entry]
    eval_loss = [entry["eval_loss"] for entry in log_history if "eval_loss" in entry]
    return {"train": train_loss, "eval": eval_loss}


def plot_loss_histories(
    histories: Mapping[str, Mapping[str, list[float]]],
    save_path: str,
    title: str,
) -> str:
    """Render a two-panel train/eval loss comparison figure."""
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
    """Render a side-by-side comparison figure for two named metrics."""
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

    for ax, plot_title, xlabel, ylabel in [
        (ax_left, left_title, left_xlabel, left_ylabel),
        (ax_right, right_title, right_xlabel, right_ylabel),
    ]:
        ax.set_title(plot_title)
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


class _TeeStream(TextIOBase):
    def __init__(self, original, log_file):
        self._original = original
        self._log_file = log_file

    def write(self, data):
        self._original.write(data)
        self._log_file.write(data)
        return len(data)

    def flush(self):
        self._original.flush()
        try:
            self._log_file.flush()
        except ValueError:
            pass

    def isatty(self):
        return self._original.isatty()

    @property
    def encoding(self):
        return getattr(self._original, "encoding", "utf-8")


_ACTIVE_LOG_HANDLES: dict[str, object] = {}
_ORIGINAL_STDOUT = sys.stdout
_ORIGINAL_STDERR = sys.stderr


def enable_console_log(run_dir: Path, filename: str = "console.log") -> Path:
    """Mirror stdout/stderr into a run-local log file."""
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    log_path = run_dir / filename
    log_key = str(log_path.resolve())

    log_handle = _ACTIVE_LOG_HANDLES.get(log_key)
    if log_handle is None:
        log_handle = open(log_path, "a", encoding="utf-8", buffering=1)
        _ACTIVE_LOG_HANDLES[log_key] = log_handle

        def _close_log():
            if isinstance(sys.stdout, _TeeStream) and getattr(sys.stdout, "_log_file", None) is log_handle:
                sys.stdout = _ORIGINAL_STDOUT
            if isinstance(sys.stderr, _TeeStream) and getattr(sys.stderr, "_log_file", None) is log_handle:
                sys.stderr = _ORIGINAL_STDERR
            try:
                log_handle.flush()
            finally:
                log_handle.close()
                _ACTIVE_LOG_HANDLES.pop(log_key, None)

        register_atexit(_close_log)

    if not isinstance(sys.stdout, _TeeStream) or getattr(sys.stdout, "_log_file", None) is not log_handle:
        sys.stdout = _TeeStream(_ORIGINAL_STDOUT, log_handle)
    if not isinstance(sys.stderr, _TeeStream) or getattr(sys.stderr, "_log_file", None) is not log_handle:
        sys.stderr = _TeeStream(_ORIGINAL_STDERR, log_handle)

    return log_path


def prepare_run_dir(run_name: str) -> Path:
    """Create a timestamped run directory under src/results and enable logging."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = Path(__file__).resolve().parent / "results" / run_name / timestamp
    run_dir.mkdir(parents=True, exist_ok=True)
    enable_console_log(run_dir)
    return run_dir


def save_json(path: Path, payload: dict):
    """Write a JSON payload, creating parent directories when needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


__all__ = [
    "enable_console_log",
    "extract_loss_history",
    "load_config",
    "plot_loss_histories",
    "plot_two_panel_metrics",
    "prepare_run_dir",
    "save_json",
]
