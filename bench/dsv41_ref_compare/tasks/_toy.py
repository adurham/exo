"""_toy -- plumbing smoke test for client.py / run.py / analyze.py (NOT a benchmark task; the leading underscore keeps it out of the registry)."""
from __future__ import annotations

from common import Request, Response

NAME = "_toy"
_Q = [("t1", "What is 17 * 23? Reply with only the number.", "391"), ("t2", "What is 144 / 12? Reply with only the number.", "12"), ("t3", "What is 2 ** 10? Reply with only the number.", "1024")]
_TOOLS = [{"type": "function", "function": {"name": "get_weather", "description": "Current weather for a city.", "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}}, "required": ["city"]}}}]


def build(n=None, seed: int = 0) -> list:
    reqs = [Request(id="_toy:%s" % k, task=NAME, messages=[{"role": "user", "content": q}], gen={"max_tokens": 200, "thinking": "off"}, gold=a, cost_hint=10) for k, q, a in _Q]
    reqs.append(Request(id="_toy:think", task=NAME, messages=[{"role": "user", "content": "What is 19 * 21? Reply with only the number."}], gen={"max_tokens": 1500, "thinking": "low"}, gold="399", cost_hint=200))
    reqs.append(Request(id="_toy:tool", task=NAME, messages=[{"role": "user", "content": "What's the weather in Paris right now, in celsius?"}], tools=_TOOLS, gen={"max_tokens": 300, "thinking": "off"},
                        gold={"name": "get_weather", "city": "paris"}, cost_hint=40))
    doc = "The harbour master's log. " + "Entry: nothing to report. " * 300 + "The secret word is PELICAN. " + "Entry: nothing to report. " * 300
    for j in (1, 2):
        reqs.append(Request(id="_toy:pfx%d" % j, task=NAME, messages=[{"role": "user", "content": doc + "\n\nWhat is the secret word? Reply with one word. (question %d)" % j}], gen={"max_tokens": 50, "thinking": "off"},
                            gold="PELICAN", prefix_group="_toy_pfx", cost_hint=5))
    return reqs if n is None else reqs[:n]


def grade(req: Request, resp: Response) -> dict:
    if resp.error or resp.truncated:
        return {i: False for i in req.items}
    if req.id == "_toy:tool":
        tc = resp.tool_calls
        ok = len(tc) == 1 and tc[0]["name"] == "get_weather" and str(tc[0]["arguments"].get("city", "")).strip().lower() == "paris"
        return {req.id: ok}
    return {req.id: str(req.gold).lower() in (resp.content or "").lower()}


def selftest() -> None:
    print("OK _toy")


if __name__ == "__main__":
    selftest()
