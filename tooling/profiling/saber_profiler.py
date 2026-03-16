from __future__ import annotations

import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch
from torch.profiler import record_function


class OptimizerBreakpointProfiler:
    """Lightweight monkeypatch profiler for optimizer-internal breakpoints."""

    def __init__(self, optimizer: torch.optim.Optimizer, include_precondition: bool = False):
        self.optimizer = optimizer
        self.include_precondition = include_precondition

        self.method_stats: dict[str, dict[str, float]] = defaultdict(
            lambda: {"total_s": 0.0, "calls": 0.0}
        )
        self.layer_stats: dict[str, dict[str, float]] = defaultdict(
            lambda: {
                "update_factors_total_s": 0.0,
                "update_factors_calls": 0.0,
                            }
        )
        self.factor_stats: dict[str, dict[str, float]] = defaultdict(
            lambda: {"total_s": 0.0, "calls": 0.0}
        )

        self.step_durations_s: list[float] = []
        self.iter_durations_s: list[float] = []
        self._originals: dict[str, Any] = {}
        self._attached = False

    @staticmethod
    def _default_methods(include_precondition: bool) -> tuple[str, ...]:
        base = (
            "step",
            "_update_factors",
            "_invert_factor",
            "_invert_diagonal_factor",
            "_apply_momentum_update",
        )
        if include_precondition:
            return base + ("_left_precondition", "_right_precondition")
        return base

    def attach(self) -> None:
        if self._attached:
            return

        methods = self._default_methods(self.include_precondition)
        for name in methods:
            if not hasattr(self.optimizer, name):
                continue

            original = getattr(self.optimizer, name)
            self._originals[name] = original

            def _wrapped(*args: Any, __name: str = name, __original: Any = original, **kwargs: Any) -> Any:
                scope_name = f"saber{__name}"
                with record_function(scope_name):
                    start = time.perf_counter()
                    out = __original(*args, **kwargs)
                    elapsed = time.perf_counter() - start

                stat = self.method_stats[__name]
                stat["total_s"] += elapsed
                stat["calls"] += 1.0

                if __name == "step":
                    self.step_durations_s.append(elapsed)
                elif __name == "_update_factors":
                    self._record_layer_update(args, elapsed)
                elif __name == "_invert_factor":
                    self._record_invert(args, elapsed)

                return out

            setattr(self.optimizer, name, _wrapped)

        self._attached = True

    def detach(self) -> None:
        if not self._attached:
            return

        for name, original in self._originals.items():
            setattr(self.optimizer, name, original)

        self._originals.clear()
        self._attached = False

    def _record_layer_update(self, args: tuple[Any, ...], elapsed: float) -> None:
        if not args:
            return
        module = args[0]

        layer_type = "unknown"
        module_states = getattr(self.optimizer, "module_states", {})
        if module in module_states:
            layer_type = module_states[module].get("layer_type", "unknown")

        layer_stat = self.layer_stats[layer_type]
        layer_stat["update_factors_total_s"] += elapsed
        layer_stat["update_factors_calls"] += 1.0

    def _record_invert(self, args: tuple[Any, ...], elapsed: float) -> None:
        if not args:
            return
        factor = args[0]
        if not isinstance(factor, torch.Tensor):
            bucket = "none_or_unknown"
        elif factor.dim() == 1:
            bucket = f"diag_n={factor.numel()}"
        elif factor.dim() == 2:
            bucket = f"full_n={factor.shape[0]}"
        else:
            bucket = f"tensor_dim={factor.dim()}"

        fstat = self.factor_stats[bucket]
        fstat["total_s"] += elapsed
        fstat["calls"] += 1.0

    def add_iteration_duration(self, elapsed_s: float) -> None:
        self.iter_durations_s.append(elapsed_s)

    @staticmethod
    def _mean(values: list[float]) -> float:
        if not values:
            return 0.0
        return sum(values) / len(values)

    def summary(self) -> dict[str, Any]:
        method_summary = []
        step_total_s = float(self.method_stats.get("step", {}).get("total_s", 0.0))
        for name, stats in sorted(self.method_stats.items(), key=lambda kv: kv[1]["total_s"], reverse=True):
            calls = int(stats["calls"])
            total_s = float(stats["total_s"])
            avg_ms = (total_s / max(calls, 1)) * 1000.0
            share_of_step = (total_s / step_total_s * 100.0) if step_total_s > 0 else 0.0
            method_summary.append(
                {
                    "method": name,
                    "calls": calls,
                    "total_s": total_s,
                    "avg_ms": avg_ms,
                    "share_of_step_total_pct": share_of_step,
                }
            )

        layer_summary = []
        for layer, stats in sorted(self.layer_stats.items()):
            layer_summary.append(
                {
                    "layer_type": layer,
                    "update_factors_calls": int(stats["update_factors_calls"]),
                    "update_factors_total_s": float(stats["update_factors_total_s"]),
                }
            )

        factor_summary = []
        for name, stats in sorted(self.factor_stats.items(), key=lambda kv: kv[1]["total_s"], reverse=True):
            calls = int(stats["calls"])
            total_s = float(stats["total_s"])
            factor_summary.append(
                {
                    "factor_bucket": name,
                    "calls": calls,
                    "total_s": total_s,
                    "avg_ms": (total_s / max(calls, 1)) * 1000.0,
                }
            )

        return {
            "optimizer_class": self.optimizer.__class__.__name__,
            "iterations": len(self.iter_durations_s),
            "avg_iteration_ms": self._mean(self.iter_durations_s) * 1000.0,
            "avg_step_ms": self._mean(self.step_durations_s) * 1000.0,
            "method_breakdown": method_summary,
            "layer_breakdown": layer_summary,
            "factor_breakdown": factor_summary,
        }

    def dump_json(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = self.summary()
        with path.open("w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)


