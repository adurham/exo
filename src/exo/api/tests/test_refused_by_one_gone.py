# pyright: reportAny=false, reportPrivateUsage=false
"""A request to a model the residency controller manages, that comes in the moment its instance goes
(a game took a device of it, say): it is refused, and waits for what is loaded next, like one
whose instance goes away under it (adurham fork)."""

from collections.abc import AsyncIterator
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi import HTTPException

from exo.api.main import API
from exo.shared.request_errors import (
    CONTEXT_LENGTH_EXCEEDED,
    DEVICE_UNREACHABLE,
    INSTANCE_GONE_BEFORE_START,
)
from exo.shared.types.chunks import ErrorChunk
from exo.shared.types.common import ModelId
from exo.shared.types.text_generation import (
    InputMessage,
    InputMessageContent,
    TextGenerationTaskParams,
)

MODEL = ModelId("mlx-community/Qwen4")
PARAMS = TextGenerationTaskParams(
    model=MODEL, input=[InputMessage(role="user", content=InputMessageContent("hi"))]
)


class _Managed:
    """An API whose instances refuse the first requests they are sent, and the controller as a
    request meets it"""

    def __init__(self, refusals: list[str], *, loaded: bool = True) -> None:
        self.did: list[str] = []
        self.refusals = refusals
        self.loaded = loaded
        self.config = SimpleNamespace(affinity_header="x-chat")
        self.api: Any = object.__new__(API)
        self.api._residency = self
        self.api._lease_for = self._lease_for
        self.api._start_text = self._start_text
        self.api._token_chunk_stream = self._answer

    def _lease_for(self, *_: object) -> tuple[object, ModelId]:
        return self, MODEL

    async def ask(self, _lease: object) -> bool:
        self.did.append("ask")
        return self.loaded

    async def wait(self, _lease: object) -> None:
        self.did.append("wait")

    async def again(self, _lease: object) -> None:
        self.did.append("again")

    def hears(self, _lease: object) -> None:
        self.did.append("hears")

    def close(self) -> None:
        self.did.append("closed")

    async def _start_text(self, *_: object) -> SimpleNamespace:
        self.did.append("start")
        if self.refusals:
            raise HTTPException(status_code=503, detail=self.refusals.pop(0))
        return SimpleNamespace(nodes=frozenset(["one"]))

    async def _answer(self, _stream: object) -> AsyncIterator[str]:
        yield "answer"

    async def output(self) -> list[Any]:
        _, chunks = await self.api._text_chunks(PARAMS)
        said = [chunk async for chunk in chunks if isinstance(chunk, (str, ErrorChunk))]
        return [it.error_message if isinstance(it, ErrorChunk) else it for it in said]


@pytest.mark.parametrize("why", [INSTANCE_GONE_BEFORE_START, DEVICE_UNREACHABLE])
@pytest.mark.parametrize("loaded", [True, False])
async def test_it_waits_for_the_next_instance(why: str, loaded: bool) -> None:
    it = _Managed([why], loaded=loaded)
    assert await it.output() == ["answer"]
    first = ["ask", "start"] if loaded else ["ask", "wait", "start"]
    assert it.did == [*first, "again", "wait", "start", "hears", "closed"]


@pytest.mark.parametrize("loaded", [True, False])
async def test_it_does_so_once(loaded: bool) -> None:
    it = _Managed([INSTANCE_GONE_BEFORE_START] * 2, loaded=loaded)
    assert await it.output() == [INSTANCE_GONE_BEFORE_START]
    assert it.did.count("start") == 2 and it.did[-1] == "closed"


async def test_one_refused_for_what_it_is_ends_there() -> None:
    it = _Managed([f"{CONTEXT_LENGTH_EXCEEDED}4096 tokens."])
    with pytest.raises(HTTPException, match="maximum context length"):
        await it.output()
    assert it.did == ["ask", "start", "closed"]
