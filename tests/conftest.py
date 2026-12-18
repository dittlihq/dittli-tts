"""Shared pytest fixtures."""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC = REPO_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


@pytest.fixture(scope="session")
def repo_root() -> Path:
    return REPO_ROOT


@pytest.fixture(scope="session")
def node_bin() -> str:
    """Resolved absolute path to `node`, or skip the test if unavailable."""
    n = shutil.which("node")
    if not n:
        pytest.skip("node executable not on PATH")
    return n
