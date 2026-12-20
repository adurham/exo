"""_synth -- synthetic task for tests/test_analyze_stats.py (NOT a benchmark task): correct iff the response content equals the gold string."""
from __future__ import annotations

from common import Request, Response

NAME = "_synth"


def build(n=None, seed: int = 0) -> list:
    return []


def grade(req: Request, resp: Response) -> dict:
    if resp.error or resp.truncated:
        return {i: False for i in req.items}
    return {i: (resp.content or "").strip() == str(req.gold) for i in req.items}


def selftest() -> None:
    print("OK _synth")


if __name__ == "__main__":
    selftest()
