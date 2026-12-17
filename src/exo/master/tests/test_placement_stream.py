"""What placement must find free for a streaming DSv4.1 lane (``placement_storage``): the pool plus the fixed part, not the whole checkpoint."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from exo.master.placement import placement_storage
from exo.shared.types.memory import Memory

CARD = SimpleNamespace(engine="dsv41", storage_size=Memory.from_gb(196.5))


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    monkeypatch.delenv("EXO_DSV41_STREAM_SLOTS", raising=False)
    monkeypatch.delenv("EXO_DSV41_STREAM_FIXED_GB", raising=False)


def test_a_resident_lane_needs_the_whole_checkpoint():
    assert placement_storage(CARD).in_bytes == CARD.storage_size.in_bytes


def test_a_streaming_lane_needs_two_ranks_of_fixed_part_plus_pool(monkeypatch):
    monkeypatch.setenv("EXO_DSV41_STREAM_SLOTS", "188")
    assert placement_storage(CARD).in_gb == pytest.approx(
        2 * (22.0 + 188 * 0.2485), abs=0.01
    )
    assert placement_storage(CARD).in_gb < 140
    monkeypatch.setenv("EXO_DSV41_STREAM_SLOTS", "270")
    assert placement_storage(CARD).in_gb == pytest.approx(
        2 * (22.0 + 270 * 0.2485), abs=0.01
    )


def test_the_fixed_part_can_be_set(monkeypatch):
    monkeypatch.setenv("EXO_DSV41_STREAM_SLOTS", "100")
    monkeypatch.setenv("EXO_DSV41_STREAM_FIXED_GB", "30")
    assert placement_storage(CARD).in_gb == pytest.approx(
        2 * (30.0 + 100 * 0.2485), abs=0.01
    )


def test_it_never_asks_for_more_than_the_checkpoint(monkeypatch):
    monkeypatch.setenv("EXO_DSV41_STREAM_SLOTS", "384")
    assert placement_storage(CARD).in_bytes == CARD.storage_size.in_bytes


@pytest.mark.parametrize("raw", ["", "0", "abc", "-5", "1.5"])
def test_unusable_values_mean_streaming_is_off(monkeypatch, raw):
    monkeypatch.setenv("EXO_DSV41_STREAM_SLOTS", raw)
    assert placement_storage(CARD).in_bytes == CARD.storage_size.in_bytes


def test_other_engines_are_untouched(monkeypatch):
    monkeypatch.setenv("EXO_DSV41_STREAM_SLOTS", "188")
    other = SimpleNamespace(engine=None, storage_size=Memory.from_gb(60))
    assert placement_storage(other).in_bytes == other.storage_size.in_bytes
