# pyright: reportPrivateUsage=false, reportAny=false
"""POST /v1/cancel/{command_id} (adurham fork): a request counts as cancelled only once every
runner that had it has dropped it, whichever node it is on. A runner that keeps computing is
never reported as cancelled."""

from collections import Counter
from collections.abc import Mapping
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import anyio
import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

import exo.api.main as api_main
import exo.shared.serving as shared_serving
from exo.api.main import API
from exo.api.tests.test_serving_http import app_for, http_client, http_server, through
from exo.shared.types.common import CommandId, NodeId
from exo.shared.types.tasks import TaskId
from exo.worker.tests.serving_cluster import serving_cluster

COMMAND = CommandId("a-command")
TASK = TaskId("its-task")
HERE, THERE = NodeId("this-node"), NodeId("another-node")


def _api(serving: object) -> Any:
    api: Any = object.__new__(API)
    api.app = FastAPI()
    api._serving = serving
    api._setup_exception_handlers()
    api.app.post("/v1/cancel/{command_id}")(api.cancel_command)
    return api


def _client(
    held_for_polls: Mapping[NodeId, float | None],
) -> tuple[TestClient, MagicMock]:
    """An API with one request, on these nodes. Each one's runner still holds it the first so
    many times the node is asked; a node with None doesn't answer."""
    asked = Counter[NodeId]()

    async def requests_held_on(node_id: NodeId) -> dict[str, list[str]] | None:
        asked[node_id] += 1
        polls = held_for_polls[node_id]
        if polls is None:
            return None
        return {"a-runner": [TASK] if asked[node_id] <= polls else []}

    stream = MagicMock(
        task=SimpleNamespace(task_id=TASK), nodes=frozenset(held_for_polls)
    )

    def stream_of(command_id: CommandId) -> MagicMock | None:
        return stream if command_id == COMMAND else None

    api = _api(SimpleNamespace(stream=stream_of, requests_held_on=requests_held_on))
    return TestClient(api.app), stream


def test_an_unknown_command_is_not_found() -> None:
    client, _ = _client({HERE: 0})
    response = client.post("/v1/cancel/another-command")
    assert response.status_code == 404
    assert (
        response.json()["error"]["message"] == "Command not found or already completed"
    )


@pytest.mark.parametrize(
    "held_for_polls", [{HERE: 3}, {THERE: 3}, {HERE: 0, THERE: 3}, {HERE: 3, THERE: 0}]
)
def test_a_cancel_is_answered_once_every_runner_dropped_the_request(
    held_for_polls: Mapping[NodeId, float],
) -> None:
    client, stream = _client(held_for_polls)
    response = client.post(f"/v1/cancel/{COMMAND}")
    assert response.status_code == 200
    assert response.json() == {
        "message": "Command cancelled.",
        "command_id": str(COMMAND),
    }
    stream.cancel.assert_called_once_with()


@pytest.mark.parametrize(
    "held_for_polls",
    [
        {HERE: float("inf")},
        {THERE: float("inf")},
        {HERE: 0, THERE: float("inf")},
        {HERE: float("inf"), THERE: 0},
        {THERE: None},
    ],
    ids=["here", "there", "only there", "only here", "a node that doesn't say"],
)
def test_a_runner_that_may_still_have_the_request_is_a_504(
    held_for_polls: Mapping[NodeId, float | None], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(api_main, "CANCEL_ACK_TIMEOUT_SECONDS", 0.2)
    client, stream = _client(held_for_polls)
    response = client.post(f"/v1/cancel/{COMMAND}")
    assert response.status_code == 504
    assert "may still be running" in response.json()["error"]["message"]
    stream.cancel.assert_called_once_with()


@pytest.mark.parametrize("drops_it", [True, False], ids=["drops it late", "keeps it"])
async def test_a_cancel_waits_for_the_runner_of_another_node(
    drops_it: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Over HTTP between the two, as for a request to the other Studio's model. Before, only this
    node's runners were looked at, so it was answered 200 at once."""
    monkeypatch.setattr(api_main, "CANCEL_ACK_TIMEOUT_SECONDS", 1.5)
    async with (
        serving_cluster(1, tokens=100_000, token_interval=0.01) as cluster,
        http_server(app_for(cluster, cluster.rank_nodes[0])) as url,
        anyio.create_task_group() as tg,
    ):
        monkeypatch.setattr(shared_serving, "node_urls", through(url))
        serving = await http_client(cluster, tg)
        runner = cluster.ranks[0].supervisor
        assert cluster.agreement is not None
        take_cancellation = cluster.agreement.cancel

        def take_it_late(rank: int, task_id: TaskId) -> None:
            async def late() -> None:
                await anyio.sleep(0.5)
                take_cancellation(rank, task_id)

            if drops_it:
                cluster.start_soon(late)

        monkeypatch.setattr(cluster.agreement, "cancel", take_it_late)
        stream = await serving.open(cluster.task(), cluster.instance)
        assert stream.task.task_id in runner.in_progress

        api = httpx.ASGITransport(app=_api(serving).app)
        async with httpx.AsyncClient(transport=api, base_url="http://exo") as http:
            response = await http.post(f"/v1/cancel/{stream.command_id}")

        assert response.status_code == (200 if drops_it else 504)
        assert (stream.task.task_id in runner.in_progress) is not drops_it
        tg.cancel_scope.cancel()
