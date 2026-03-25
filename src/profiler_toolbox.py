import argparse
import json
import re
import statistics
import time
from collections import deque
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

import torch
from torch.profiler import ProfilerActivity, profile, record_function, schedule


DEFAULT_PHASES = [
    "zero_grad",
    "forward",
    "backward",
    "optimizer_step",
    "eval_step",
]

DEFAULT_OPTIMIZER_METHODS = [
    "step",
    "_update_factors",
    "_invert_factor",
    "_invert_diagonal_factor",
    "_apply_momentum_update",
]

DEFAULT_TRACE_OPTIMIZER_METHODS = [
    "step",
    "_update_factors",
]


@dataclass
class TorchProfilerConfig:
    use_schedule: bool = False
    wait: int = 0
    warmup: int = 1
    active: int = 0
    repeat: int = 1
    profile_memory: bool = True
    record_shapes: bool = True
    with_stack: bool = False
    top_ops: int = 30
    export_trace: bool = True
    trace_file: str = "torch_trace_step_update.json"
    trace_focus_methods_only: bool = True

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "TorchProfilerConfig":
        cfg = cls()
        for key in (
            "use_schedule",
            "wait",
            "warmup",
            "active",
            "repeat",
            "profile_memory",
            "record_shapes",
            "with_stack",
            "top_ops",
            "export_trace",
            "trace_file",
            "trace_focus_methods_only",
        ):
            if key in payload:
                setattr(cfg, key, payload[key])
        return cfg

    def to_dict(self) -> dict[str, Any]:
        return {
            "use_schedule": self.use_schedule,
            "wait": self.wait,
            "warmup": self.warmup,
            "active": self.active,
            "repeat": self.repeat,
            "profile_memory": self.profile_memory,
            "record_shapes": self.record_shapes,
            "with_stack": self.with_stack,
            "top_ops": self.top_ops,
            "export_trace": self.export_trace,
            "trace_file": self.trace_file,
            "trace_focus_methods_only": self.trace_focus_methods_only,
        }


@dataclass
class TimingConfig:
    cuda_sync_timing: bool = False
    max_duration_samples: int = 4096

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "TimingConfig":
        cfg = cls()
        if "cuda_sync_timing" in payload:
            cfg.cuda_sync_timing = bool(payload["cuda_sync_timing"])
        if "max_duration_samples" in payload:
            cfg.max_duration_samples = max(1, int(payload["max_duration_samples"]))
        return cfg

    def to_dict(self) -> dict[str, Any]:
        return {
            "cuda_sync_timing": self.cuda_sync_timing,
            "max_duration_samples": self.max_duration_samples,
        }


@dataclass
class ReportConfig:
    console: bool = True
    json: bool = True

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "ReportConfig":
        cfg = cls()
        if "console" in payload:
            cfg.console = bool(payload["console"])
        if "json" in payload:
            cfg.json = bool(payload["json"])
        return cfg

    def to_dict(self) -> dict[str, Any]:
        return {
            "console": self.console,
            "json": self.json,
        }


@dataclass
class ProfilerConfig:
    phases: list[str] = field(default_factory=lambda: list(DEFAULT_PHASES))
    optimizer_methods: list[str] = field(default_factory=lambda: list(DEFAULT_OPTIMIZER_METHODS))
    trace_optimizer_methods: list[str] = field(default_factory=lambda: list(DEFAULT_TRACE_OPTIMIZER_METHODS))
    torch_profiler: TorchProfilerConfig = field(default_factory=TorchProfilerConfig)
    timing: TimingConfig = field(default_factory=TimingConfig)
    report: ReportConfig = field(default_factory=ReportConfig)

    @classmethod
    def from_dict(cls, payload: dict[str, Any], device: torch.device) -> "ProfilerConfig":
        cfg = cls()
        if "phases" in payload and isinstance(payload["phases"], list):
            cfg.phases = [str(item) for item in payload["phases"]]
        if "optimizer_methods" in payload and isinstance(payload["optimizer_methods"], list):
            cfg.optimizer_methods = [str(item) for item in payload["optimizer_methods"]]
        if "trace_optimizer_methods" in payload and isinstance(payload["trace_optimizer_methods"], list):
            cfg.trace_optimizer_methods = [str(item) for item in payload["trace_optimizer_methods"]]
        if "torch_profiler" in payload and isinstance(payload["torch_profiler"], dict):
            cfg.torch_profiler = TorchProfilerConfig.from_dict(payload["torch_profiler"])
        if "timing" in payload and isinstance(payload["timing"], dict):
            cfg.timing = TimingConfig.from_dict(payload["timing"])
        if "report" in payload and isinstance(payload["report"], dict):
            cfg.report = ReportConfig.from_dict(payload["report"])

        if device.type != "cuda":
            cfg.timing.cuda_sync_timing = False
        return cfg

    def to_dict(self) -> dict[str, Any]:
        return {
            "phases": self.phases,
            "optimizer_methods": self.optimizer_methods,
            "trace_optimizer_methods": self.trace_optimizer_methods,
            "torch_profiler": self.torch_profiler.to_dict(),
            "timing": self.timing.to_dict(),
            "report": self.report.to_dict(),
        }


def add_profiler_cli_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--enable-profiler",
        action="store_true",
        help="Enable torch profiler toolbox for this run",
    )
    parser.add_argument(
        "--profiler-config",
        type=str,
        default=None,
        help="Path to JSON config for profiler behavior",
    )
    parser.add_argument(
        "--profile-optimizer-names",
        type=str,
        default="saber",
        help="Optimizer names to profile (comma-separated or 'all'). Default: saber",
    )


def _normalize_name(text: str) -> str:
    return "".join(ch for ch in text.lower() if ch.isalnum())


def should_profile_optimizer(optimizer_name: str, selector: str) -> bool:
    if not selector:
        return False
    tokens = [tok.strip().lower() for tok in selector.split(",") if tok.strip()]
    if not tokens:
        return False
    if "all" in tokens:
        return True

    normalized_name = _normalize_name(optimizer_name)
    if not normalized_name:
        return False

    for token in tokens:
        normalized_token = _normalize_name(token)
        if not normalized_token:
            continue
        if normalized_token in normalized_name:
            return True
    return False


class NullProfilerSession:
    enabled = False

    def __init__(self, reason: str = "disabled"):
        self.reason = reason

    def attach_optimizer(self, optimizer: Any) -> None:
        _ = optimizer

    def start(self) -> None:
        return

    def on_optimizer_step(self) -> None:
        return

    def finalize(self) -> dict[str, Any]:
        return {"enabled": False, "reason": self.reason}

    def phase(self, name: str):
        _ = name
        return nullcontext()


class ProfilerSession:
    enabled = True

    def __init__(
        self,
        device: torch.device,
        run_dir: Path,
        config: ProfilerConfig,
        label: str,
    ):
        self.device = device
        self.run_dir = Path(run_dir)
        self.config = config
        self.label = label

        self._profile_cm = None
        self._torch_profile = None
        self._started = False
        self._start_time_s = 0.0
        self._end_time_s = 0.0
        self._optimizer = None
        self._wrapped_methods: list[tuple[Any, str, Any]] = []
        self._activities: list[ProfilerActivity] = [ProfilerActivity.CPU]
        self._step_scope_depth = 0
        self._current_step_has_factor_update = False

        self.method_stats: dict[str, dict[str, Any]] = {}
        self.phase_stats: dict[str, dict[str, Any]] = {}
        self.step_kind_stats: dict[str, dict[str, Any]] = {}
        self.optimizer_steps = 0
        self.launch_overhead_only = (
            self.device.type == "cuda" and not self.config.timing.cuda_sync_timing
        )

    @property
    def output_dir(self) -> Path:
        safe_label = re.sub(r"[^A-Za-z0-9._-]+", "_", self.label).strip("_") or "run"
        return self.run_dir / "profiler" / safe_label

    def _sync_if_needed(self) -> None:
        if self.config.timing.cuda_sync_timing and self.device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize(self.device)

    def _record_stat(self, table: dict[str, dict[str, Any]], name: str, elapsed_s: float) -> None:
        bucket = table.setdefault(
            name,
            {
                "calls": 0,
                "total_s": 0.0,
                "durations_s": deque(maxlen=self.config.timing.max_duration_samples),
            },
        )
        bucket["calls"] += 1
        bucket["total_s"] += float(elapsed_s)
        bucket["durations_s"].append(float(elapsed_s))

    @contextmanager
    def _timed_scope(
        self,
        category: str,
        name: str,
        trace_scope: bool = True,
        on_finish: Callable[[float], None] | None = None,
    ):
        scope_name = f"{category}:{name}"
        scope_cm = record_function(scope_name) if trace_scope else nullcontext()
        with scope_cm:
            self._sync_if_needed()
            start_s = time.perf_counter()
            try:
                yield
            finally:
                self._sync_if_needed()
                elapsed_s = time.perf_counter() - start_s
                if category == "phase":
                    self._record_stat(self.phase_stats, name, elapsed_s)
                elif category == "optimizer_method":
                    self._record_stat(self.method_stats, name, elapsed_s)
                if on_finish is not None:
                    on_finish(elapsed_s)

    @staticmethod
    def _merge_method_lists(primary: Sequence[str], secondary: Sequence[str]) -> list[str]:
        merged: list[str] = []
        seen: set[str] = set()
        for name in list(primary) + list(secondary):
            if name in seen:
                continue
            merged.append(name)
            seen.add(name)
        return merged

    def attach_optimizer(self, optimizer: Any) -> None:
        self._optimizer = optimizer
        if self._started:
            self._wrap_optimizer_methods()

    def start(self) -> None:
        if self._started:
            return
        self._activities = [ProfilerActivity.CPU]
        if self.device.type == "cuda" and torch.cuda.is_available():
            self._activities.append(ProfilerActivity.CUDA)
            torch.cuda.reset_peak_memory_stats(self.device)

        tp = self.config.torch_profiler
        profile_kwargs: dict[str, Any] = {
            "activities": self._activities,
            "profile_memory": tp.profile_memory,
            "record_shapes": tp.record_shapes,
            "with_stack": tp.with_stack,
            "acc_events": True,
        }
        if tp.use_schedule:
            active = max(1, int(tp.active))
            profile_kwargs["schedule"] = schedule(
                wait=max(0, int(tp.wait)),
                warmup=max(0, int(tp.warmup)),
                active=active,
                repeat=max(1, int(tp.repeat)),
            )
        self._profile_cm = profile(**profile_kwargs)
        self._torch_profile = self._profile_cm.__enter__()
        self._start_time_s = time.perf_counter()
        self._started = True
        self._wrap_optimizer_methods()

    def _wrap_optimizer_methods(self) -> None:
        if self._optimizer is None:
            return
        if self._wrapped_methods:
            return

        traced_methods = set(self.config.trace_optimizer_methods)
        wrapped_methods = self._merge_method_lists(
            self.config.optimizer_methods,
            self.config.trace_optimizer_methods,
        )

        for method_name in wrapped_methods:
            if not hasattr(self._optimizer, method_name):
                continue
            original = getattr(self._optimizer, method_name)
            if not callable(original):
                continue

            def _wrapped(*args: Any, __name: str = method_name, __original: Any = original, **kwargs: Any):
                is_step = __name == "step"
                if is_step:
                    self._step_scope_depth += 1
                    if self._step_scope_depth == 1:
                        self._current_step_has_factor_update = False
                if __name == "_update_factors" and self._step_scope_depth > 0:
                    self._current_step_has_factor_update = True

                should_trace = (
                    True
                    if not self.config.torch_profiler.trace_focus_methods_only
                    else __name in traced_methods
                )

                def _on_finish(elapsed_s: float) -> None:
                    if not is_step:
                        return
                    step_kind = "factor_update" if self._current_step_has_factor_update else "regular"
                    self._record_stat(self.step_kind_stats, step_kind, elapsed_s)
                    self._record_stat(self.step_kind_stats, "all", elapsed_s)

                try:
                    with self._timed_scope(
                        "optimizer_method",
                        __name,
                        trace_scope=should_trace,
                        on_finish=_on_finish if is_step else None,
                    ):
                        return __original(*args, **kwargs)
                finally:
                    if is_step:
                        self._step_scope_depth = max(0, self._step_scope_depth - 1)
                        if self._step_scope_depth == 0:
                            self._current_step_has_factor_update = False

            self._wrapped_methods.append((self._optimizer, method_name, original))
            setattr(self._optimizer, method_name, _wrapped)

    def _unwrap_optimizer_methods(self) -> None:
        for owner, method_name, original in self._wrapped_methods:
            setattr(owner, method_name, original)
        self._wrapped_methods.clear()

    def on_optimizer_step(self) -> None:
        if not self._started:
            return
        self.optimizer_steps += 1
        if self._torch_profile is not None and self.config.torch_profiler.use_schedule:
            self._torch_profile.step()

    def phase(self, name: str):
        if not self._started or name not in self.config.phases:
            return nullcontext()
        return self._timed_scope("phase", name, trace_scope=False)

    @staticmethod
    def _percentile(values: Sequence[float], q: float) -> float:
        if not values:
            return 0.0
        if len(values) == 1:
            return float(values[0])
        ordered = sorted(float(value) for value in values)
        pos = (len(ordered) - 1) * q
        low = int(pos)
        high = min(low + 1, len(ordered) - 1)
        weight = pos - low
        return ordered[low] * (1.0 - weight) + ordered[high] * weight

    def _stats_row(self, table: dict[str, dict[str, Any]], name: str) -> dict[str, Any]:
        stats = table.get(name)
        durations = list(stats["durations_s"]) if stats else []
        calls = int(stats["calls"]) if stats else 0
        avg_ms = (statistics.mean(durations) * 1000.0) if durations else 0.0
        p50_ms = self._percentile(durations, 0.5) * 1000.0 if durations else 0.0
        p90_ms = self._percentile(durations, 0.9) * 1000.0 if durations else 0.0
        return {
            "calls": calls,
            "avg_ms": avg_ms,
            "p50_ms": p50_ms,
            "p90_ms": p90_ms,
        }

    def _build_step_metrics(self, total_runtime_s: float) -> dict[str, Any]:
        step_per_s = (self.optimizer_steps / total_runtime_s) if total_runtime_s > 0 else 0.0
        all_steps = self._stats_row(self.step_kind_stats, "all")
        if all_steps["calls"] == 0:
            all_steps = self._stats_row(self.phase_stats, "optimizer_step")
        return {
            "optimizer_steps": self.optimizer_steps,
            "avg_step_ms": all_steps["avg_ms"],
            "p50_step_ms": all_steps["p50_ms"],
            "p90_step_ms": all_steps["p90_ms"],
            "all_steps": all_steps,
            "regular_steps": self._stats_row(self.step_kind_stats, "regular"),
            "factor_update_steps": self._stats_row(self.step_kind_stats, "factor_update"),
            "steps_per_s": step_per_s,
        }

    def _build_torch_table(self, sort_by: str) -> str:
        if self._torch_profile is None:
            return ""
        try:
            return self._torch_profile.key_averages().table(
                sort_by=sort_by,
                row_limit=self.config.torch_profiler.top_ops,
            )
        except Exception:
            return ""

    def _build_torch_tables(self) -> dict[str, str]:
        if self._torch_profile is None:
            return {}
        tables = {
            "cpu_time": self._build_torch_table("self_cpu_time_total"),
            "cpu_memory": self._build_torch_table("self_cpu_memory_usage"),
        }
        if self.device.type == "cuda" and torch.cuda.is_available():
            tables["cuda_time"] = self._build_torch_table("self_cuda_time_total")
            tables["cuda_memory"] = self._build_torch_table("self_cuda_memory_usage")
        return tables

    def _get_cuda_memory_snapshot(self) -> dict[str, int] | None:
        if self.device.type != "cuda" or not torch.cuda.is_available():
            return None
        return {
            "max_memory_allocated_bytes": int(torch.cuda.max_memory_allocated(self.device)),
            "max_memory_reserved_bytes": int(torch.cuda.max_memory_reserved(self.device)),
            "memory_allocated_bytes": int(torch.cuda.memory_allocated(self.device)),
            "memory_reserved_bytes": int(torch.cuda.memory_reserved(self.device)),
        }

    @staticmethod
    def _summarize_stats(table: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
        rows = []
        for name, stats in sorted(table.items(), key=lambda kv: kv[1]["total_s"], reverse=True):
            calls = int(stats["calls"])
            total_s = float(stats["total_s"])
            rows.append(
                {
                    "name": name,
                    "calls": calls,
                    "total_s": total_s,
                    "avg_ms": (total_s / max(calls, 1)) * 1000.0,
                }
            )
        return rows

    def finalize(self) -> dict[str, Any]:
        if not self._started:
            return {"enabled": False, "reason": "not_started"}

        out_dir = self.output_dir
        out_dir.mkdir(parents=True, exist_ok=True)

        self._end_time_s = time.perf_counter()
        total_runtime_s = self._end_time_s - self._start_time_s

        self._unwrap_optimizer_methods()

        if self._profile_cm is not None:
            self._profile_cm.__exit__(None, None, None)

        torch_tables = self._build_torch_tables()
        if self.config.torch_profiler.export_trace and self._torch_profile is not None:
            try:
                self._torch_profile.export_chrome_trace(str(out_dir / self.config.torch_profiler.trace_file))
            except Exception:
                pass

        method_summary = self._summarize_stats(self.method_stats)
        phase_summary = self._summarize_stats(self.phase_stats)
        step_metrics = self._build_step_metrics(total_runtime_s)
        cuda_memory = self._get_cuda_memory_snapshot()

        report = {
            "enabled": True,
            "label": self.label,
            "device": str(self.device),
            "total_runtime_s": total_runtime_s,
            "launch_overhead_only": self.launch_overhead_only,
            "effective_config": self.config.to_dict(),
            "step_metrics": step_metrics,
            "phase_breakdown": phase_summary,
            "optimizer_method_breakdown": method_summary,
            "cuda_memory": cuda_memory,
        }

        if self.config.report.console:
            print(f"\n=== Profiler Summary ({self.label}) ===")
            if self.launch_overhead_only:
                print("Timing mode: launch_overhead_only=true (CUDA sync timing disabled)")
            elif self.config.timing.cuda_sync_timing:
                print("Timing mode: cuda_sync_timing=true (forces synchronize, lower throughput expected)")

            all_steps = step_metrics["all_steps"]
            print(
                f"Steps: {step_metrics['optimizer_steps']} | "
                f"avg/p50/p90 step ms: {all_steps['avg_ms']:.2f}/"
                f"{all_steps['p50_ms']:.2f}/{all_steps['p90_ms']:.2f} | "
                f"step/s: {step_metrics['steps_per_s']:.3f}"
            )
            print(
                "Step classes: "
                f"regular={step_metrics['regular_steps']['calls']} | "
                f"factor_update={step_metrics['factor_update_steps']['calls']}"
            )

            if cuda_memory is not None:
                print(
                    "CUDA memory bytes: "
                    f"max_allocated={cuda_memory['max_memory_allocated_bytes']} | "
                    f"max_reserved={cuda_memory['max_memory_reserved_bytes']} | "
                    f"allocated={cuda_memory['memory_allocated_bytes']} | "
                    f"reserved={cuda_memory['memory_reserved_bytes']}"
                )

            if phase_summary:
                print("\nTop phases:")
                for row in phase_summary[:8]:
                    print(
                        f"  {row['name']:<20} calls={row['calls']:<6d} "
                        f"avg_ms={row['avg_ms']:.3f} total_s={row['total_s']:.3f}"
                    )

            if method_summary:
                print("\nTop optimizer methods:")
                for row in method_summary[:8]:
                    print(
                        f"  {row['name']:<24} calls={row['calls']:<6d} "
                        f"avg_ms={row['avg_ms']:.3f} total_s={row['total_s']:.3f}"
                    )

            if torch_tables.get("cpu_time"):
                print("\nCPU ops by time:")
                print(torch_tables["cpu_time"])
            if torch_tables.get("cpu_memory"):
                print("\nCPU ops by memory:")
                print(torch_tables["cpu_memory"])
            if torch_tables.get("cuda_time"):
                print("\nCUDA ops by time:")
                print(torch_tables["cuda_time"])
            if torch_tables.get("cuda_memory"):
                print("\nCUDA ops by memory:")
                print(torch_tables["cuda_memory"])

        if self.config.report.json:
            (out_dir / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
            if torch_tables.get("cpu_time"):
                (out_dir / "torch_cpu_top_time.txt").write_text(torch_tables["cpu_time"], encoding="utf-8")
                (out_dir / "torch_top_time.txt").write_text(torch_tables["cpu_time"], encoding="utf-8")
            if torch_tables.get("cpu_memory"):
                (out_dir / "torch_cpu_top_memory.txt").write_text(torch_tables["cpu_memory"], encoding="utf-8")
                (out_dir / "torch_top_memory.txt").write_text(torch_tables["cpu_memory"], encoding="utf-8")
            if torch_tables.get("cuda_time"):
                (out_dir / "torch_cuda_top_time.txt").write_text(torch_tables["cuda_time"], encoding="utf-8")
            if torch_tables.get("cuda_memory"):
                (out_dir / "torch_cuda_top_memory.txt").write_text(torch_tables["cuda_memory"], encoding="utf-8")

            if self.config.report.console:
                print(f"Profiler artifacts saved to: {out_dir}")

        self._started = False
        return report


def load_profiler_config(config_path: str | None, device: torch.device) -> ProfilerConfig:
    payload: dict[str, Any] = {}
    if config_path:
        path = Path(config_path)
        if not path.exists():
            raise FileNotFoundError(f"Profiler config file not found: {path}")
        payload = json.loads(path.read_text(encoding="utf-8-sig"))
        if not isinstance(payload, dict):
            raise ValueError("Profiler config must be a JSON object")
    return ProfilerConfig.from_dict(payload, device)


def create_profiler_session(
    enabled: bool,
    device: torch.device,
    run_dir: Path,
    label: str,
    config_path: str | None = None,
) -> ProfilerSession | NullProfilerSession:
    if not enabled:
        return NullProfilerSession()
    config = load_profiler_config(config_path, device=device)
    session = ProfilerSession(device=device, run_dir=run_dir, config=config, label=label)
    session.start()
    return session
