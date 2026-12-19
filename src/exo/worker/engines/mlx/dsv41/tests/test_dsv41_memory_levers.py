"""EXO_DSV41_PRE_ROUND_CLEAR (default on) and EXO_DSV41_RESIDENCY_FREEZE (default off): env parsing and the freeze arithmetic."""

from __future__ import annotations

import pytest

from exo.worker.engines.mlx.dsv41 import memory_levers as ml


class _FakeMx:
    def __init__(self, active: int, limit: int = 125_830_000_000, fail: bool = False, cache: int = 0) -> None:
        self.active, self.limit, self.fail, self.calls, self.cache, self.cleared, self.synced = active, limit, fail, [], cache, 0, 0

    def get_active_memory(self) -> int:
        return self.active

    def get_cache_memory(self) -> int:
        return self.cache

    def synchronize(self) -> None:
        self.synced += 1

    def clear_cache(self) -> None:
        self.cleared += 1
        self.cache = 0

    def set_wired_limit(self, n: int) -> int:
        if self.fail:
            raise ValueError("larger than the maximum working set size")
        self.calls.append(n)
        prev, self.limit = self.limit, n
        return prev


def test_pre_round_clear_is_on_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("EXO_DSV41_PRE_ROUND_CLEAR", raising=False)
    assert ml.pre_round_clear_enabled() is True


@pytest.mark.parametrize("raw", ["0", "false", "off", "no", "", " ", "OFF", "False"])
def test_pre_round_clear_can_be_disabled(monkeypatch: pytest.MonkeyPatch, raw: str) -> None:
    monkeypatch.setenv("EXO_DSV41_PRE_ROUND_CLEAR", raw)
    assert ml.pre_round_clear_enabled() is False


@pytest.mark.parametrize("raw", ["1", "true", "on", "yes", "2"])
def test_pre_round_clear_stays_on_for_anything_else(monkeypatch: pytest.MonkeyPatch, raw: str) -> None:
    monkeypatch.setenv("EXO_DSV41_PRE_ROUND_CLEAR", raw)
    assert ml.pre_round_clear_enabled() is True


def test_freeze_is_off_by_default_and_touches_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("EXO_DSV41_RESIDENCY_FREEZE", raising=False)
    monkeypatch.setenv("MLX_RESIDENCY_SETS", "1")
    fake = _FakeMx(110_000_000_000)
    assert ml.freeze_residency(fake) is None
    assert fake.calls == []


def test_freeze_needs_residency_sets_to_be_enabled(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EXO_DSV41_RESIDENCY_FREEZE", "1")
    monkeypatch.delenv("MLX_RESIDENCY_SETS", raising=False)
    msgs: list[str] = []
    fake = _FakeMx(110_000_000_000)
    assert ml.freeze_residency(fake, msgs.append) is None
    assert fake.calls == []
    assert msgs and "MLX_RESIDENCY_SETS" in msgs[0]


def test_freeze_lowers_the_wired_limit_to_the_active_bytes(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EXO_DSV41_RESIDENCY_FREEZE", "1")
    monkeypatch.setenv("MLX_RESIDENCY_SETS", "1")
    monkeypatch.delenv("EXO_DSV41_RESIDENCY_FREEZE_MARGIN_MB", raising=False)
    fake = _FakeMx(109_840_000_000)
    assert ml.freeze_residency(fake) == (125_830_000_000, 109_840_000_000)
    assert fake.calls == [109_840_000_000]


def test_freeze_margin_is_added_and_never_negative(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EXO_DSV41_RESIDENCY_FREEZE", "1")
    monkeypatch.setenv("MLX_RESIDENCY_SETS", "1")
    monkeypatch.setenv("EXO_DSV41_RESIDENCY_FREEZE_MARGIN_MB", "64")
    fake = _FakeMx(100 << 30)
    assert ml.freeze_residency(fake) == (125_830_000_000, (100 << 30) + (64 << 20))
    monkeypatch.setenv("EXO_DSV41_RESIDENCY_FREEZE_MARGIN_MB", "-500")        # a negative margin would shrink the budget below the pinned bytes and evict weights
    fake2 = _FakeMx(100 << 30)
    assert ml.freeze_residency(fake2) == (125_830_000_000, 100 << 30)


def test_freeze_never_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EXO_DSV41_RESIDENCY_FREEZE", "1")
    monkeypatch.setenv("MLX_RESIDENCY_SETS", "1")
    msgs: list[str] = []
    assert ml.freeze_residency(_FakeMx(1, fail=True), msgs.append) is None
    assert msgs and "failed" in msgs[0]


def test_freeze_point_defaults_to_load_and_only_the_configured_site_acts(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EXO_DSV41_RESIDENCY_FREEZE", "1")
    monkeypatch.setenv("MLX_RESIDENCY_SETS", "1")
    monkeypatch.delenv("EXO_DSV41_RESIDENCY_FREEZE_AT", raising=False)
    assert ml.residency_freeze_point() == "load"
    fake = _FakeMx(105_700_000_000)
    assert ml.freeze_residency_at("warmup", fake) is None and fake.calls == []        # the warmup call-site stands down
    assert ml.freeze_residency_at("load", fake) == (125_830_000_000, 105_700_000_000)
    assert fake.calls == [105_700_000_000]


def test_freeze_point_can_be_the_warmup_and_junk_falls_back_to_load(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EXO_DSV41_RESIDENCY_FREEZE", "1")
    monkeypatch.setenv("MLX_RESIDENCY_SETS", "1")
    monkeypatch.setenv("EXO_DSV41_RESIDENCY_FREEZE_AT", "warmup")
    assert ml.residency_freeze_point() == "warmup"
    fake = _FakeMx(109_840_000_000)
    assert ml.freeze_residency_at("load", fake) is None and fake.calls == []
    assert ml.freeze_residency_at("warmup", fake) == (125_830_000_000, 109_840_000_000)
    monkeypatch.setenv("EXO_DSV41_RESIDENCY_FREEZE_AT", "later")
    assert ml.residency_freeze_point() == "load"


def test_clear_before_freeze_is_opt_in_and_runs_before_the_active_bytes_are_read(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EXO_DSV41_RESIDENCY_FREEZE", "1")
    monkeypatch.setenv("MLX_RESIDENCY_SETS", "1")
    monkeypatch.delenv("EXO_DSV41_RESIDENCY_FREEZE_CLEAR", raising=False)
    plain = _FakeMx(100 << 30, cache=3 << 30)
    assert ml.freeze_residency(plain) is not None and plain.cleared == 0 and plain.synced == 0
    monkeypatch.setenv("EXO_DSV41_RESIDENCY_FREEZE_CLEAR", "1")
    msgs: list[str] = []
    clean = _FakeMx(100 << 30, cache=3 << 30)
    assert ml.freeze_residency(clean, msgs.append) == (125_830_000_000, 100 << 30)
    assert clean.cleared == 1 and clean.synced == 1 and clean.cache == 0
    assert "clear=on" in msgs[0] and "cache 0.00 GB" in msgs[0]


def test_the_freeze_log_reports_weights_bytes_when_known(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EXO_DSV41_RESIDENCY_FREEZE", "1")
    monkeypatch.setenv("MLX_RESIDENCY_SETS", "1")
    monkeypatch.delenv("EXO_DSV41_RESIDENCY_FREEZE_CLEAR", raising=False)
    msgs: list[str] = []
    ml.freeze_residency(_FakeMx(105 << 30), msgs.append, weights_bytes=100 << 30)
    assert "weights" in msgs[0] and "active-weights 5120 MiB" in msgs[0]
    msgs.clear()
    ml.freeze_residency(_FakeMx(105 << 30), msgs.append)
    assert "weights" not in msgs[0]


def test_param_bytes_never_raises() -> None:
    assert ml.param_bytes(object()) is None


def test_freeze_mode_parsing(monkeypatch: pytest.MonkeyPatch) -> None:
    for raw, want in (("", None), ("0", None), ("off", None), ("1", "limit"), ("true", "limit"), ("shim", "shim"), ("SHIM", "shim"), ("garbage", None)):
        monkeypatch.setenv("EXO_DSV41_RESIDENCY_FREEZE", raw)
        assert ml.freeze_mode() == want, raw
        assert ml.residency_freeze_requested() is (want is not None)


class _FakeLib:
    def __init__(self, path: str) -> None:
        self.path, self.frozen = path, False
        self.rc_live = type("F", (), {"restype": None})()  # the code sets .restype on it, then calls it: replaced below

    def rc_freeze(self) -> None:
        self.frozen = True

    def rc_is_frozen(self) -> int:
        return int(self.frozen)


def test_shim_freeze_calls_the_interposer_and_leaves_the_wired_limit_alone(monkeypatch: pytest.MonkeyPatch) -> None:
    import ctypes

    made: list[_FakeLib] = []

    class Lib(_FakeLib):
        def __init__(self, path: str) -> None:
            super().__init__(path)
            made.append(self)

            class Live:
                restype = None

                def __call__(self_inner) -> int:  # noqa: N805
                    return 17_000

            self.rc_live = Live()

    monkeypatch.setattr(ctypes, "CDLL", Lib)
    monkeypatch.setenv("EXO_DSV41_RESIDENCY_FREEZE", "shim")
    monkeypatch.setenv("MLX_RESIDENCY_SETS", "1")
    monkeypatch.setenv("EXO_RESIDENCY_COUNTER", "/x/residency_counter.dylib")
    monkeypatch.delenv("EXO_DSV41_RESIDENCY_FREEZE_CLEAR", raising=False)
    msgs: list[str] = []
    fake = _FakeMx(105 << 30, cache=1 << 30)
    assert ml.freeze_residency(fake, msgs.append) == (0, 0)
    assert made[0].path == "/x/residency_counter.dylib" and made[0].frozen
    assert fake.calls == [] and fake.cleared == 0                      # MLX's wired limit untouched, cache untouched without the clear option
    assert "shim" in msgs[0] and "17000 buffers" in msgs[0]
    monkeypatch.setenv("EXO_DSV41_RESIDENCY_FREEZE_CLEAR", "1")
    fake2 = _FakeMx(105 << 30, cache=1 << 30)
    ml.freeze_residency(fake2, msgs.append)
    assert fake2.cleared == 1 and fake2.synced == 1


def test_shim_freeze_without_the_dylib_does_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EXO_DSV41_RESIDENCY_FREEZE", "shim")
    monkeypatch.setenv("MLX_RESIDENCY_SETS", "1")
    monkeypatch.delenv("EXO_RESIDENCY_COUNTER", raising=False)
    msgs: list[str] = []
    fake = _FakeMx(1 << 30)
    assert ml.freeze_residency(fake, msgs.append) is None and fake.calls == []
    assert "EXO_RESIDENCY_COUNTER" in msgs[0]


def test_interposer_path_falls_back_to_dyld_insert_libraries(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("EXO_RESIDENCY_COUNTER", raising=False)
    monkeypatch.delenv("DYLD_INSERT_LIBRARIES", raising=False)
    assert ml.interposer_path() == ""
    monkeypatch.setenv("DYLD_INSERT_LIBRARIES", "/a/other.dylib:/x/residency_counter2.dylib")
    assert ml.interposer_path() == "/x/residency_counter2.dylib"
    monkeypatch.setenv("EXO_RESIDENCY_COUNTER", "/y/residency_counter.dylib")
    assert ml.interposer_path() == "/y/residency_counter.dylib"
