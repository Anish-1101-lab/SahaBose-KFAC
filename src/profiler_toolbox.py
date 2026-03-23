import argparse
import json
import re
import statistics
import time
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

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


@dataclass
class TorchProfilerConfig:
    wait: int = 1
    warmup: int = 1
    active: int = 10
    repeat: int = 1
    profile_memory: bool = True
    record_shapes: bool = True
    with_stack: bool = False
    top_ops: int = 30

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "TorchProfilerConfig":
        cfg = cls()
        for key in (
            "wait",
            "warmup",
            "active",
            "repeat",
            "profile_memory",
            "record_shapes",
            "with_stack",
            "top_ops",
        ):
            if key in payload:
                setattr(cfg, key, payload[key])
        return cfg

    def to_dict(self) -> dict[str, Any]:
        return {
            "wait": self.wait,
            "warmup": self.warmup,
            "active": self.active,
            "repeat": self.repeat,
            "profile_memory": self.profile_memory,
            "record_shapes": self.record_shapes,
            "with_stack": self.with_stack,
            "top_ops": self.top_ops,
        }


@dataclass
class TimingConfig:
    cuda_sync_timing: bool = True

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "TimingConfig":
        cfg = cls()
        if "cuda_sync_timing" in payload:
            cfg.cuda_sync_timing = bool(payload["cuda_sync_timing"])
        return cfg

    def to_dict(self) -> dict[str, Any]:
        return {"cuda_sync_timing": self.cuda_sync_timing}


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

        self.method_stats: dict[str, dict[str, Any]] = {}
        self.phase_stats: dict[str, dict[str, Any]] = {}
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
        bucket = table.setdefault(name, {"calls": 0, "total_s": 0.0, "durations_s": []})
        bucket["calls"] += 1
        bucket["total_s"] += float(elapsed_s)
        bucket["durations_s"].append(float(elapsed_s))

    @contextmanager
    def _timed_scope(self, category: str, name: str):
        scope_name = f"{category}:{name}"
        with record_function(scope_name):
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

    def attach_optimizer(self, optimizer: Any) -> None:
        self._optimizer = optimizer
        if self._started:
            self._wrap_optimizer_methods()

    def start(self) -> None:
        if self._started:
            return
        activities = [ProfilerActivity.CPU]
        if self.device.type == "cuda" and torch.cuda.is_available():
            activities.append(ProfilerActivity.CUDA)

        tp = self.config.torch_profiler
        prof_schedule = schedule(wait=tp.wait, warmup=tp.warmup, active=tp.active, repeat=tp.repeat)
        self._profile_cm = profile(
            activities=activities,
            schedule=prof_schedule,
            profile_memory=tp.profile_memory,
            record_shapes=tp.record_shapes,
            with_stack=tp.with_stack,
        )
        self._torch_profile = self._profile_cm.__enter__()
        self._start_time_s = time.perf_counter()
        self._started = True
        self._wrap_optimizer_methods()

    def _wrap_optimizer_methods(self) -> None:
        if self._optimizer is None:
            return
        if self._wrapped_methods:
            return

        for method_name in self.config.optimizer_methods:
            if not hasattr(self._optimizer, method_name):
                continue
            original = getattr(self._optimizer, method_name)
            if not callable(original):
                continue

            def _wrapped(*args: Any, __name: str = method_name, __original: Any = original, **kwargs: Any):
                with self._timed_scope("optimizer_method", __name):
                    return __original(*args, **kwargs)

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
        if self._torch_profile is not None:
            self._torch_profile.step()

    def phase(self, name: str):
        if not self._started or name not in self.config.phases:
            return nullcontext()
        return self._timed_scope("phase", name)

    @staticmethod
    def _percentile(values: list[float], q: float) -> float:
        if not values:
            return 0.0
        if len(values) == 1:
            return values[0]
        ordered = sorted(values)
        pos = (len(ordered) - 1) * q
        low = int(pos)
        high = min(low + 1, len(ordered) - 1)
        weight = pos - low
        return ordered[low] * (1.0 - weight) + ordered[high] * weight

    def _build_step_metrics(self, total_runtime_s: float) -> dict[str, Any]:
        step_stats = self.phase_stats.get("optimizer_step")
        durations = step_stats["durations_s"] if step_stats else []
        avg_ms = (statistics.mean(durations) * 1000.0) if durations else 0.0
        p50_ms = self._percentile(durations, 0.5) * 1000.0 if durations else 0.0
        p90_ms = self._percentile(durations, 0.9) * 1000.0 if durations else 0.0
        step_per_s = (self.optimizer_steps / total_runtime_s) if total_runtime_s > 0 else 0.0
        return {
            "optimizer_steps": self.optimizer_steps,
            "avg_step_ms": avg_ms,
            "p50_step_ms": p50_ms,
            "p90_step_ms": p90_ms,
            "steps_per_s": step_per_s,
        }

    def _table_sort_key(self, memory: bool) -> str:
        if self.device.type == "cuda" and torch.cuda.is_available():
            return "self_cuda_memory_usage" if memory else "self_cuda_time_total"
        return "self_cpu_memory_usage" if memory else "self_cpu_time_total"

    def _build_torch_tables(self) -> tuple[str, str]:
        if self._torch_profile is None:
            return "", ""
        top_ops = self.config.torch_profiler.top_ops
        try:
            time_table = self._torch_profile.key_averages().table(
                sort_by=self._table_sort_key(memory=False),
                row_limit=top_ops,
            )
        except Exception:
            time_table = self._torch_profile.key_averages().table(
                sort_by="self_cpu_time_total",
                row_limit=top_ops,
            )

        try:
            memory_table = self._torch_profile.key_averages().table(
                sort_by=self._table_sort_key(memory=True),
                row_limit=top_ops,
            )
        except Exception:
            memory_table = self._torch_profile.key_averages().table(
                sort_by="self_cpu_memory_usage",
                row_limit=top_ops,
            )
        return time_table, memory_table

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

        self._end_time_s = time.perf_counter()
        total_runtime_s = self._end_time_s - self._start_time_s

        self._unwrap_optimizer_methods()

        if self._profile_cm is not None:
            self._profile_cm.__exit__(None, None, None)

        time_table, memory_table = self._build_torch_tables()
        method_summary = self._summarize_stats(self.method_stats)
        phase_summary = self._summarize_stats(self.phase_stats)
        step_metrics = self._build_step_metrics(total_runtime_s)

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
        }

        if self.config.report.console:
            print(f"\n=== Profiler Summary ({self.label}) ===")
            if self.launch_overhead_only:
                print("Timing mode: launch_overhead_only=true (CUDA sync timing disabled)")
            print(
                f"Steps: {step_metrics['optimizer_steps']} | "
                f"avg/p50/p90 step ms: {step_metrics['avg_step_ms']:.2f}/"
                f"{step_metrics['p50_step_ms']:.2f}/{step_metrics['p90_step_ms']:.2f} | "
                f"step/s: {step_metrics['steps_per_s']:.3f}"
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

            if time_table:
                print("\nTop ops by time:")
                print(time_table)
            if memory_table:
                print("\nTop ops by memory:")
                print(memory_table)

        if self.config.report.json:
            out_dir = self.output_dir
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
            if time_table:
                (out_dir / "torch_top_time.txt").write_text(time_table, encoding="utf-8")
            if memory_table:
                (out_dir / "torch_top_memory.txt").write_text(memory_table, encoding="utf-8")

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

