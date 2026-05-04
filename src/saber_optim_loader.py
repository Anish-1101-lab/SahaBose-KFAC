"""
Loader for the SABER-KFAC optimizer module.

saber-kfac.py has a hyphen in its filename, making it unimportable via a normal
``import`` statement.  This module uses ``importlib.util`` to load it by file
path and registers it in ``sys.modules`` so it is only executed once per process.

Usage::

    from saber_optim_loader import load_saber_kfac
    SaberKFAC = load_saber_kfac()
"""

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


def load_saber_kfac():
    # saber-kfac.py uses a hyphen in its name and cannot be imported with a
    # normal import statement, so importlib.util loads it by file path instead.
    saber_optim_dir = Path(__file__).resolve().parent / "saber-optim"
    if str(saber_optim_dir) not in sys.path:
        sys.path.insert(0, str(saber_optim_dir))

    module = _load_module("src_saber_optim_saber_kfac", saber_optim_dir / "saber-kfac.py")
    return module.SaberKFAC
