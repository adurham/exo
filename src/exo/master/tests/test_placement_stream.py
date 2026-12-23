"""What placement must find free for a streaming DSv4.1 lane (``placement_storage``): the pool plus the fixed part, not the whole checkpoint."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from exo.master.placement import placement_storage
from exo.shared.types.memory import Memory


def _card(engine: str | None, gb: float) -> SimpleNamespace:
    size = Memory.from_gb(gb)
    return SimpleNamespace(
        engine=engine, storage_size=size, resident_size=size, n_layers=40
    )


CARD = _card("dsv41", 196.5)


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    monkeypatch.delenv("EXO_DSV41_STREAM_SLOTS", raising=False)
    monkeypatch.delenv("EXO_DSV41_STREAM_FIXED_GB", raising=False)
    monkeypatch.delenv("EXO_DSV41_LAYERS", raising=False)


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
    other = _card(None, 60)
    assert placement_storage(other).in_bytes == other.storage_size.in_bytes


def test_a_layer_subset_needs_its_share_of_the_weights_plus_a_fixed_part(monkeypatch):
    monkeypatch.setenv("EXO_DSV41_LAYERS", ",".join(str(i) for i in range(16)))
    assert placement_storage(CARD).in_gb == pytest.approx(
        196.5 * 16 / 40 + 12.0, abs=0.01
    )
    monkeypatch.setenv("EXO_DSV41_LAYERS", "0,1,2,3")
    assert placement_storage(CARD).in_gb == pytest.approx(
        196.5 * 4 / 40 + 12.0, abs=0.01
    )


def test_duplicates_in_the_subset_count_once(monkeypatch):
    monkeypatch.setenv("EXO_DSV41_LAYERS", "3,1,3")
    assert placement_storage(CARD).in_gb == pytest.approx(
        196.5 * 2 / 40 + 12.0, abs=0.01
    )


def test_the_whole_stack_or_more_is_the_checkpoint(monkeypatch):
    monkeypatch.setenv("EXO_DSV41_LAYERS", ",".join(str(i) for i in range(40)))
    assert placement_storage(CARD).in_bytes == CARD.storage_size.in_bytes


@pytest.mark.parametrize("raw", ["", "abc", "1,,x"])
def test_unusable_layer_lists_mean_the_whole_stack(monkeypatch, raw):
    monkeypatch.setenv("EXO_DSV41_LAYERS", raw)
    assert placement_storage(CARD).in_bytes == CARD.storage_size.in_bytes


def test_a_subset_of_a_streaming_lane_shrinks_both(monkeypatch):
    monkeypatch.setenv("EXO_DSV41_STREAM_SLOTS", "100")
    monkeypatch.setenv("EXO_DSV41_LAYERS", ",".join(str(i) for i in range(20)))
    streaming = 2 * (22.0 + 100 * 0.2485)
    assert placement_storage(CARD).in_gb == pytest.approx(
        streaming * 20 / 40 + 12.0, abs=0.01
    )


def test_a_subset_ignores_other_engines(monkeypatch):
    monkeypatch.setenv("EXO_DSV41_LAYERS", "0,1")
    other = _card(None, 60)
    assert placement_storage(other).in_bytes == other.storage_size.in_bytes
