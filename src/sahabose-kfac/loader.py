"""
Loader for the SAHABOSE-KFAC optimizer module.

The implementation file keeps its hyphenated filename, so this module loads it
by path and registers it in ``sys.modules`` exactly once per process.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path


def _load_module(module_name: str, file_path: Path):
    if module_name in sys.modules:
        return sys.modules[module_name]

    spec = importlib.util.spec_from_file_location(module_name, str(file_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load module {module_name} from {file_path}")

    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def load_sahabose_kfac():
    package_name = __package__ or "_sahabose_kfac_pkg"
    package_dir = Path(__file__).resolve().parent
    module = _load_module(f"{package_name}._sahabose_kfac", package_dir / "sahabose-kfac.py")
    return module.SahaboseKFAC
