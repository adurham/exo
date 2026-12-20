"""Tests for tasks/tools.py: argument matching rules, call-set matching, no-tool / multi-turn modes, protocol shape.

Run from bench/dsv41_ref_compare:
    /home/adam.durham/.hermes/cache/py313/bin/python -m pytest tests/test_tools_grading.py -q
"""
from __future__ import annotations

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from common import Response  # noqa: E402
from tasks import tools as T  # noqa: E402

REQS = {r.id.split(":", 1)[1]: r for r in T.build(None)}


def _ok(cid: str, calls=None, content: str = "", **kw) -> bool:
    r = REQS[cid]
    resp = Response(content=content, tool_calls=calls or [], finish_reason=kw.pop("finish_reason", "tool_calls" if calls else "stop"), **kw)
    out = T.grade(r, resp)
    assert list(out) == [r.id]
    return out[r.id]


def test_counts_ids_and_prefix_stability():
    counts: dict = {}
    for r in REQS.values():
        counts[r.strata["kind"]] = counts.get(r.strata["kind"], 0) + 1
    assert counts == {"single": 30, "parallel": 15, "no_tool": 15, "distractor": 15, "typing": 15, "multi_turn": 10}
    full = [r.id for r in T.build(None)]
    assert [r.id for r in T.build(10)] == full[:10] and len(set(full)) == 100
    assert all(r.gen == {"max_tokens": 512, "temperature": 0.0, "thinking": "off"} and r.tools for r in REQS.values())


def test_single_exact_arguments_and_optional_rules():
    cid = "single_weather_denver_f"
    good = {"name": "get_current_weather", "arguments": {"city": "Denver", "unit": "fahrenheit"}}
    assert _ok(cid, [good])
    assert _ok(cid, [{"name": "get_current_weather", "arguments": {"city": "  denver, colorado ", "unit": "fahrenheit"}}])   # loose city
    assert not _ok(cid, [{"name": "get_current_weather", "arguments": {"city": "Denver", "unit": "Fahrenheit"}}])      # enums are exact
    assert not _ok(cid, [{"name": "get_current_weather", "arguments": {"city": "Denver"}}])                            # asked unit missing
    assert not _ok(cid, [{"name": "get_forecast", "arguments": {"city": "Denver", "unit": "fahrenheit"}}])             # wrong tool
    lis = "single_weather_lisbon"
    assert _ok(lis, [{"name": "get_current_weather", "arguments": {"city": "Lisbon"}}])
    assert _ok(lis, [{"name": "get_current_weather", "arguments": {"city": "Lisbon", "unit": "celsius"}}])             # == schema default
    assert _ok(lis, [{"name": "get_current_weather", "arguments": {"city": "Lisbon", "unit": None}}])                  # null == omitted
    assert not _ok(lis, [{"name": "get_current_weather", "arguments": {"city": "Lisbon", "unit": "fahrenheit"}}])      # not asked, not default
    assert not _ok(lis, [{"name": "get_current_weather", "arguments": {"city": "Lisbon", "country": "PT"}}])           # unknown parameter
    assert not _ok(lis, [{"name": "get_current_weather", "arguments": {"_raw": '{"city": "Lisbon"'}}])                  # malformed


def test_typing_is_graded():
    cid = "typing_inventory_negative"
    assert _ok(cid, [{"name": "update_inventory", "arguments": {"product_id": 4471, "delta": -12, "warehouse": "north"}}])
    assert _ok(cid, [{"name": "update_inventory", "arguments": {"product_id": 4471.0, "delta": -12.0, "warehouse": "north"}}])   # 21 == 21.0
    assert not _ok(cid, [{"name": "update_inventory", "arguments": {"product_id": "4471", "delta": -12, "warehouse": "north"}}])
    assert not _ok(cid, [{"name": "update_inventory", "arguments": {"product_id": 4471, "delta": 12, "warehouse": "north"}}])
    user = "typing_create_user"
    args = {"username": "mlopez", "email": "m.lopez@example.org", "age": 34, "roles": ["viewer", "editor"],
            "address": {"street": "12 Rue Cler", "city": "Paris", "postal_code": "75007"}}
    assert _ok(user, [{"name": "create_user", "arguments": args}])                                                      # unordered roles
    bad = dict(args, address=dict(args["address"], postal_code=75007))
    assert not _ok(user, [{"name": "create_user", "arguments": bad}])                                                   # string field as int
    bad = dict(args, address=dict(args["address"], country="FR"))
    assert not _ok(user, [{"name": "create_user", "arguments": bad}])                                                   # extra nested key
    bad = dict(args, active="true")
    assert not _ok(user, [{"name": "create_user", "arguments": bad}])                                                   # bool as string


def test_ordered_vs_unordered_lists():
    route = "typing_route_ordered"
    assert _ok(route, [{"name": "plan_route", "arguments": {"stops": ["Lyon", "Dijon", "Paris, France"], "mode": "cycling"}}])
    assert not _ok(route, [{"name": "plan_route", "arguments": {"stops": ["Paris", "Dijon", "Lyon"], "mode": "cycling"}}])
    backup = "typing_backup_schedule"
    args = {"paths": ["/etc", "/srv/db"], "days": ["thu", "mon"], "time": "02:30", "compress": False, "retention_days": 30}
    assert _ok(backup, [{"name": "schedule_backup", "arguments": args}])
    assert not _ok(backup, [{"name": "schedule_backup", "arguments": dict(args, days=["mon", "thu", "fri"])}])


def test_parallel_calls_order_insensitive_count_strict():
    cid = "parallel_stocks_three"
    calls = [{"name": "get_stock_price", "arguments": {"symbol": s}} for s in ("AMZN", "aapl", "MSFT")]
    assert _ok(cid, calls)
    assert not _ok(cid, calls[:2])
    assert not _ok(cid, calls + [calls[0]])
    assert not _ok(cid, calls[:2] + [{"name": "get_stock_price", "arguments": {"symbol": "GOOG"}}])


def test_no_tool_mode():
    cid = "notool_capital"
    assert _ok(cid, content="Canberra.")
    assert not _ok(cid, content="")
    assert not _ok(cid, [{"name": "search_flights", "arguments": {}}], content="Canberra.")
    assert not _ok(cid, content='<\uff5cDSML\uff5cinvoke name="search_flights">')
    assert not _ok(cid, content="Canberra.", finish_reason="length")
    assert not _ok(cid, content="Canberra.", error="HTTP 500")


def test_multi_turn_mode():
    cid = "multiturn_cheapest_flight"
    assert _ok(cid, content="The cheapest is TP1361 at €149.00, departing 11:45.")
    assert not _ok(cid, content="The cheapest is HV6022 at €171.")
    assert not _ok(cid, content="TP1361 is cheapest.")                     # price missing
    assert not _ok(cid, [{"name": "search_flights", "arguments": {}}], content="TP1361 at 149")
    assert _ok("multiturn_balance", content="You have $1,834.27 in CHK-2291.")
    assert _ok("multiturn_flight_delay", content="It's delayed: estimated departure 2:35 pm from gate D7.")
    assert not _ok("multiturn_flight_delay", content="Yes, it's on time, departing 13:10.")


def test_stored_request_roundtrip_and_odd_outputs():
    """run.py stores the request WITHOUT messages and analyze.py regrades from that: grading must only need gold/items, and never raise."""
    from common import Request
    for r in REQS.values():
        stored = {k: v for k, v in r.to_json().items() if k != "messages"}
        stored["messages"] = []
        r2 = Request.from_json(stored)
        if r.gold["mode"] == "calls":
            good = T._gold_calls(r)
            assert T.grade(r2, Response(tool_calls=good, finish_reason="tool_calls")) == {r.id: True}
        odd = [Response(content=None), Response(tool_calls=None), Response(tool_calls=[None, 3, "x"]),
               Response(tool_calls=[{"name": None, "arguments": [1, 2]}]), Response(tool_calls=[{"arguments": "not json"}]),
               Response(content="{" * 500), Response(content="\x00\ufffd")]
        for resp in odd:
            out = T.grade(r2, resp)
            assert set(out) == {r.id}


def test_selftest():
    T.selftest()
