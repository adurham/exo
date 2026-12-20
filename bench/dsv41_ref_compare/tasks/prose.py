"""prose -- free-form prose through the quantization-damage detectors of bench/dsv41_quality_battery/battery.py (glued cross-script fragments, U+FFFD, repetition loops, self-doubt loops).

DESCRIPTIVE ONLY (POOLED = False): there is no gold answer. grade() returns True = CLEAN (no high-confidence detector hit). Compare the DIRTY counts between arms; the 20 prompts are the battery's FREE_PROSE set.
"""
from __future__ import annotations

import importlib.util
import os

from common import Request, Response

NAME = "prose"
POOLED = False
_BATTERY = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "dsv41_quality_battery", "battery.py")
_mod = None


def _battery():
    global _mod
    if _mod is None:
        spec = importlib.util.spec_from_file_location("dsv41_battery", _BATTERY)
        _mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(_mod)
    return _mod


def build(n=None, seed: int = 20261220) -> list:
    prompts = _battery().FREE_PROSE
    prompts = prompts if n is None else prompts[:n]
    return [Request(id="prose:%s" % p["id"], task=NAME, messages=[{"role": "user", "content": p["p"]}], gen={"max_tokens": 1000, "temperature": 0.0, "thinking": "off"},
                    gold=None, strata={"tag": p.get("tag", "")}, cost_hint=400) for p in prompts]


def grade(req: Request, resp: Response) -> dict:
    if resp.error or not (resp.content or "").strip():
        return {i: False for i in req.items}
    v = _battery().run_detectors(resp.content)["verdict"]
    return {i: v == "CLEAN" for i in req.items}


def selftest() -> None:
    reqs = build(None)
    assert len(reqs) >= 15 and len({r.id for r in reqs}) == len(reqs)
    r = reqs[0]
    assert grade(r, Response(content="The rain drums softly on the metal roof, a steady and comforting rhythm.", finish_reason="stop"))[r.id] is True
    assert grade(r, Response(content="word " * 200, finish_reason="stop"))[r.id] is False          # a repetition loop is DIRTY
    assert grade(r, Response(error="x"))[r.id] is False
    print("OK prose: %d prompts" % len(reqs))


if __name__ == "__main__":
    selftest()
