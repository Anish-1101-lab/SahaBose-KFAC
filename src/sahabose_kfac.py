"""
Importable shim for the on-disk ``src/sahabose-kfac`` optimizer package.

The implementation directory intentionally keeps a hyphenated name, which
Python cannot import directly as a package. This module loads that package
under a private alias and re-exports its public API.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path


_PACKAGE_ALIAS = "_sahabose_kfac_pkg"
_PACKAGE_DIR = Path(__file__).resolve().parent / "sahabose-kfac"


def _load_package():
    module = sys.modules.get(_PACKAGE_ALIAS)
    if module is not None:
        return module

    spec = importlib.util.spec_from_file_location(
        _PACKAGE_ALIAS,
        _PACKAGE_DIR / "__init__.py",
        submodule_search_locations=[str(_PACKAGE_DIR)],
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load package from {_PACKAGE_DIR}")

    module = importlib.util.module_from_spec(spec)
    sys.modules[_PACKAGE_ALIAS] = module
    spec.loader.exec_module(module)
    return module


_PKG = _load_package()

for _name in getattr(_PKG, "__all__", ()):
    globals()[_name] = getattr(_PKG, _name)

__all__ = list(getattr(_PKG, "__all__", ()))
