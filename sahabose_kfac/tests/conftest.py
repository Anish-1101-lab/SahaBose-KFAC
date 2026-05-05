import sys
from pathlib import Path

import pytest

SRC_DIR = Path(__file__).resolve().parents[2]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import sahabose_kfac


@pytest.fixture(scope="session")
def sahabose_kfac_module():
    return sahabose_kfac
