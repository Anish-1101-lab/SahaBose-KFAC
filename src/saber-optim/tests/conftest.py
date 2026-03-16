import importlib.util
import sys
from pathlib import Path

import pytest

SABER_OPTIM_DIR = Path(__file__).resolve().parents[1]
if str(SABER_OPTIM_DIR) not in sys.path:
    sys.path.insert(0, str(SABER_OPTIM_DIR))


def load_module_from_file(file_name: str, module_name: str):
    module_path = SABER_OPTIM_DIR / file_name
    if module_name in sys.modules:
        return sys.modules[module_name]

    spec = importlib.util.spec_from_file_location(module_name, str(module_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load {module_name} from {module_path}")

    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="session")
def saber_kfac_module():
    return load_module_from_file("saber-kfac.py", "test_src_saber_optim_saber_kfac")
