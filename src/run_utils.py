"""
Run-directory and console-logging utilities for SABER-KFAC experiments.

enable_console_log  : tees both stdout and stderr to a log file inside a run
                      directory so the full console output is always persisted.
prepare_run_dir     : creates a timestamped run directory under ``src/results/``
                      and activates console logging automatically.
save_json           : writes a dict to a JSON file, creating parent dirs if needed.
"""

import json
import sys
from atexit import register as register_atexit
from datetime import datetime
from io import TextIOBase
from pathlib import Path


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
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = Path(__file__).resolve().parent / "results" / run_name / timestamp
    run_dir.mkdir(parents=True, exist_ok=True)
    enable_console_log(run_dir)
    return run_dir


def save_json(path: Path, payload: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
