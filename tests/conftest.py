"""Shared pytest session configuration ensuring paths resolve relative to `PROTO_MIND`."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Iterator

import pytest

PROTO_MIND_ROOT = Path(__file__).resolve().parent.parent


def pytest_configure(config: pytest.Config) -> None:
    root_str = str(PROTO_MIND_ROOT)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)


@pytest.fixture(scope="session", autouse=True)
def _protomind_cwd() -> Iterator[None]:
    """Pin working directory to `PROTO_MIND` so relative test paths resolve regardless of launch cwd."""
    orig_cwd = Path.cwd()
    os.chdir(PROTO_MIND_ROOT)
    try:
        yield
    finally:
        os.chdir(orig_cwd)
