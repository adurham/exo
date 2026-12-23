"""The load is refused while macOS unwires idle GPU memory (dsv41.builder)."""

from __future__ import annotations

import subprocess
from typing import Any

import pytest

from exo.worker.engines.mlx.dsv41 import builder as builder_module
from exo.worker.engines.mlx.dsv41.builder import (
    Dsv41Builder,
    require_wired_memory_to_stay,
)


def _mac(
    monkeypatch: pytest.MonkeyPatch, returncode: int, stdout: str
) -> list[list[str]]:
    asked: list[list[str]] = []

    def run(command: list[str], **_: Any) -> subprocess.CompletedProcess[str]:
        asked.append(command)
        return subprocess.CompletedProcess(
            command, returncode, stdout=stdout, stderr=""
        )

    monkeypatch.setattr(builder_module.sys, "platform", "darwin")
    monkeypatch.setattr(builder_module.subprocess, "run", run)
    monkeypatch.delenv("EXO_DSV41_ALLOW_WIRED_COLLECTOR", raising=False)
    return asked


def test_the_load_is_refused_before_anything_is_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from exo.worker.engines.mlx.dsv41.tests.test_dsv41_dispatch import _bound, _card

    asked = _mac(monkeypatch, 0, "0\n")

    def load(*_: Any, **__: Any) -> Any:
        raise AssertionError("the checkpoint was read")

    monkeypatch.setattr(builder_module, "load_dsv41", load)
    builder = object.__new__(Dsv41Builder)
    with pytest.raises(RuntimeError, match="iogpu.disable_wired_collector is 0"):
        list(builder.load(_bound(_card())))
    assert asked == [["/usr/sbin/sysctl", "-n", "iogpu.disable_wired_collector"]]


@pytest.mark.parametrize(
    ("returncode", "stdout"),
    [(0, "1\n"), (1, "")],
    ids=["memory stays wired", "a macOS without the sysctl"],
)
def test_the_load_goes_ahead(
    monkeypatch: pytest.MonkeyPatch, returncode: int, stdout: str
) -> None:
    _mac(monkeypatch, returncode, stdout)
    require_wired_memory_to_stay()


def test_it_can_be_overridden_and_only_macs_are_asked(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    asked = _mac(monkeypatch, 0, "0\n")
    monkeypatch.setenv("EXO_DSV41_ALLOW_WIRED_COLLECTOR", "1")
    require_wired_memory_to_stay()
    monkeypatch.delenv("EXO_DSV41_ALLOW_WIRED_COLLECTOR")
    monkeypatch.setattr(builder_module.sys, "platform", "linux")
    require_wired_memory_to_stay()
    assert asked == []
