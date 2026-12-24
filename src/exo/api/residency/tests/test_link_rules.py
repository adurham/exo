"""What the controller says of the links between the devices (exo.routing.links): a device that is
gone, and a link that doesn't run where it should."""

import pytest

from exo.api.residency.cluster import LinkNow
from exo.api.residency.tests.lab import QWEN, S2, Lab, lab

MonkeyPatch = pytest.MonkeyPatch
SPLIT, WHOLE = (QWEN, 2), (QWEN, 1)


def _link(
    path: str | None = "thunderbolt", *, up: bool = True, lost: bool = False
) -> LinkNow:
    return LinkNow(
        name="Studio 2",
        up=up,
        path=path,
        first="thunderbolt",
        why_not_first="nothing comes over it",
        lost=lost,
    )


def _noted(it: Lab, *, alerts: bool = True) -> list[str]:
    return [
        str(entry["event"])
        for entry in it.controller.journal.last(200)
        if bool(entry.get("alert")) == alerts
    ]


async def test_one_that_stays_away_is_given_up_and_the_model_goes_on_whole(
    monkeypatch: MonkeyPatch,
) -> None:
    async with lab(monkeypatch) as it:
        it.cluster.linked[S2] = _link()
        await it.runs(2)
        await it.seconds(60)
        it.cluster.lose(S2)
        it.cluster.linked[S2] = _link(None, up=False, lost=True)
        home = it.call("home", 1)
        await it.runs(1, 120)
        await it.until(lambda: home.ended is not None, 30, "an answer")
        assert home.outcome == "served"
        await it.seconds(600)
        assert _noted(it) == ["lost a device"]
        assert it.cluster.forms == [SPLIT, WHOLE]


async def test_a_device_whose_exo_stops_is_no_alert(monkeypatch: MonkeyPatch) -> None:
    """A game, or an update"""
    async with lab(monkeypatch) as it:
        it.cluster.linked[S2] = _link()
        await it.runs(2)
        it.cluster.take(S2)
        it.cluster.linked[S2] = _link(None, up=False)
        await it.runs(1)
        assert "a device's exo has stopped" in _noted(it, alerts=False)
        # It is forgotten a minute later, and comes back as another one
        it.cluster.linked.clear()
        await it.seconds(60)
        it.cluster.away.clear()
        it.cluster.linked[S2] = _link()
        await it.seconds(60)
        assert _noted(it) == []


async def test_one_that_was_taken_for_stopped_and_is_back_is_told(
    monkeypatch: MonkeyPatch,
) -> None:
    """An exo has a new id each time it starts. The model has lost its other half for nothing"""
    async with lab(monkeypatch) as it:
        it.cluster.linked[S2] = _link()
        await it.runs(2)
        it.cluster.linked[S2] = _link(None, up=False)
        await it.seconds(2)
        assert _noted(it) == []
        it.cluster.linked[S2] = _link()
        await it.seconds(2)
        assert _noted(it) == ["lost a device"]


async def test_a_link_that_keeps_leaving_its_first_path_is_told_now_and_then(
    monkeypatch: MonkeyPatch,
) -> None:
    """Every three minutes, for ten seconds: never long enough to be told for that"""
    async with lab(monkeypatch) as it:
        await it.runs(2)
        for times in range(1, 13):
            it.cluster.linked[S2] = _link("lan")
            await it.seconds(10)
            it.cluster.linked[S2] = _link()
            await it.seconds(170)
            assert _noted(it) == ["the link keeps leaving thunderbolt"] * (times // 6)
        assert it.cluster.forms == [SPLIT]


async def test_a_link_off_its_first_path_is_told_once_each_time(
    monkeypatch: MonkeyPatch,
) -> None:
    async with lab(monkeypatch) as it:
        await it.runs(2)
        # A drop, and a moment on another path, are what it is there for
        for path in ("lan", None, "vpn"):
            it.cluster.linked[S2] = _link(path)
            await it.seconds(40)
            it.cluster.linked[S2] = _link()
            await it.seconds(10)
        assert _noted(it) == []
        it.cluster.linked[S2] = _link("lan")
        await it.seconds(70)
        assert _noted(it) == ["the link doesn't run over thunderbolt"]
        # From there to a lesser one is the same trouble
        it.cluster.linked[S2] = _link("vpn")
        await it.seconds(300)
        assert len(_noted(it)) == 1
        it.cluster.linked[S2] = _link()
        await it.until(
            lambda: "link back" in _noted(it, alerts=False), 10, "said that it is back"
        )
        it.cluster.linked[S2] = _link("lan")
        await it.seconds(70)
        assert len(_noted(it)) == 2
        assert it.cluster.forms == [SPLIT]
        status = it.controller.status()["links"]
        assert status == [
            {
                "to": "Studio 2",
                "up": True,
                "over": "lan",
                "first": "thunderbolt",
                "whyNotFirst": "nothing comes over it",
            }
        ]
