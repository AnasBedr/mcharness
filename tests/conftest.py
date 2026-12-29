"""Shared fixtures."""

from __future__ import annotations

from pathlib import Path

import pytest

from mcharness import hardware


@pytest.fixture
def orcd_host(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """Make this machine look like an ORCD compute node; returns the fake pool root."""
    pool = tmp_path / "orcd_pool"
    pool.mkdir()
    monkeypatch.setattr(hardware.socket, "gethostname", lambda: "node1806")
    monkeypatch.setattr(hardware, "ORCD_POOL_ROOT", str(pool))
    return pool


@pytest.fixture
def laptop_host(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Make this machine look like a laptop, even when the tests run on ORCD."""
    monkeypatch.setattr(hardware.socket, "gethostname", lambda: "my-laptop.local")
    monkeypatch.setattr(hardware, "ORCD_POOL_ROOT", str(tmp_path / "missing"))
