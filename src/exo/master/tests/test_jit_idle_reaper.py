# pyright: reportPrivateUsage=false, reportAny=false
"""adurham fork: the master unloads a JIT-placed model once it has been idle for
EXO_JIT_IDLE_UNLOAD_SECONDS, and what the model leaves behind.

Requests used to go through the master, which so knew each from the start. Now it hears of one
only as a runner goes Running, a moment after the request was accepted. Unloaded in between, the
model took the request with it. The policy itself (jit_instances_to_reap) is tested in
test_jit_lifecycle."""

from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import cast
from unittest.mock import AsyncMock, MagicMock

import anyio
import pytest

import exo.main as exo_main
import exo.master.main as master_main
from exo.api.main import API
from exo.master.main import Master
from exo.master.tests.master_helpers import NODE, instance_on, master_with
from exo.shared.election import ElectionResult
from exo.shared.types.commands import CancelDownload, ForwarderDownloadCommand
from exo.shared.types.common import NodeId, SessionId
from exo.shared.types.memory import Memory
from exo.shared.types.worker.downloads import DownloadOngoing, DownloadProgressData
from exo.shared.types.worker.instances import InstanceId, MlxRingInstance
from exo.shared.types.worker.runners import RunnerRunning
from exo.utils.channels import Receiver, channel
from exo.utils.task_group import TaskGroup
from exo.worker.tests.serving_cluster import serving_cluster


def jit_instance() -> MlxRingInstance:
    return instance_on(NODE).model_copy(update={"jit": True})


def long_idle(master: Master) -> None:
    """Nothing was asked of its models for hours"""
    for instance_id in master.state.instances:
        master._jit_instance_last_use[instance_id] = anyio.current_time() - 10_000


async def test_an_idle_model_is_unloaded_with_its_deployment() -> None:
    instance = jit_instance()
    master, _ = master_with(instance)
    long_idle(master)

    assert master._reap_idle_jit_instances() == [instance.instance_id]
    assert not master.state.instances
    assert not master.state.deployments


async def test_a_model_with_a_request_stays_and_its_idle_time_starts_after_it() -> None:
    instance = jit_instance()
    master, _ = master_with(instance)
    in_use = {instance.instance_id}
    master._instances_in_use = lambda: in_use
    long_idle(master)

    assert master._reap_idle_jit_instances() == []
    in_use.clear()
    assert master._reap_idle_jit_instances() == [], "it was in use a moment ago"
    long_idle(master)
    assert master._reap_idle_jit_instances() == [instance.instance_id]


async def test_a_model_whose_runner_is_running_stays() -> None:
    """All this master sees of a request between two other nodes"""
    instance = jit_instance()
    master, _ = master_with(instance)
    (runner,) = instance.shard_assignments.runner_to_shard
    master.state = master.state.model_copy(
        update={"runners": {runner: RunnerRunning()}}
    )
    long_idle(master)

    assert master._reap_idle_jit_instances() == []


async def test_a_request_keeps_its_model_from_when_it_is_sent() -> None:
    """A request every rank has taken, but no runner has said a word of yet"""
    async with serving_cluster(1, token_interval=60) as cluster:
        (serving,) = cluster.clients.values()
        api = object.__new__(API)
        api._serving = serving
        jit = cluster.instance.model_copy(update={"jit": True})
        master, _ = master_with(cast(MlxRingInstance, jit))
        master._instances_in_use = lambda: exo_main.instances_in_use(api, None)
        long_idle(master)

        stream = await serving.open(cluster.task(), cluster.instance)
        assert master._reap_idle_jit_instances() == []

        stream.cancel()
        await cluster.settled(lambda: not serving.streams())
        long_idle(master)
        assert master._reap_idle_jit_instances() == [jit.instance_id]


async def test_every_master_of_a_node_is_told_of_the_nodes_requests(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The master a node starts with, and the one it starts once it is elected: of the requests
    its own API sent, and those of any node's that its runners serve"""
    sent, served = InstanceId("from its API"), InstanceId("to its runners")
    for name in (
        "listen_on_api_port",
        "Router",
        "EventRouter",
        "Membership",
        "ServingReachability",
        "Worker",
        "API",
        "Master",
        "Election",
        "DeploymentKeeper",
    ):
        monkeypatch.setattr(exo_main, name, MagicMock())
    monkeypatch.setattr(exo_main, "EXO_DEFAULT_MODELS_DIR", tmp_path / "models")
    made = cast(MagicMock, exo_main.Master)
    made.return_value.run = AsyncMock()
    cast(MagicMock, exo_main.Router).create.return_value.register_topic = AsyncMock()
    cast(MagicMock, exo_main.API).return_value.instances_in_use.return_value = {sent}
    cast(MagicMock, exo_main.Worker).return_value.serving.open_requests.return_value = [
        SimpleNamespace(instance_id=served)
    ]

    node = await exo_main.Node.create(
        exo_main.Args(
            spawn_api=True,
            no_downloads=True,
            namespace="test",
            zenoh_port=0,
            discovery_port=0,
        )
    )
    node.master = None
    elected, node.election_result_receiver = channel[ElectionResult]()
    elected.send_nowait(
        ElectionResult(
            session_id=SessionId(master_node_id=node.node_id, election_clock=1),
            won_clock=1,
            is_new_master=False,
        )
    )
    elected.close()
    node._tg = TaskGroup()
    async with node._tg:
        await node._elect_loop()

    told = [
        cast(Callable[[], set[InstanceId]], call.kwargs["instances_in_use"])
        for call in made.call_args_list
    ]
    assert [in_use() for in_use in told] == [{sent, served}] * 2


def downloading(node: NodeId, instance: MlxRingInstance) -> DownloadOngoing:
    (shard,) = instance.shard_assignments.runner_to_shard.values()
    return DownloadOngoing(
        node_id=node,
        shard_metadata=shard,
        download_progress=DownloadProgressData(
            total=Memory.from_mb(100),
            downloaded=Memory(),
            downloaded_this_session=Memory(),
            completed_files=0,
            total_files=1,
            speed=0,
            eta_ms=0,
            files={},
        ),
    )


async def run_reaper(master: Master) -> list[ForwarderDownloadCommand]:
    """The reaper's loop for a few rounds, and the download commands it sent"""
    sent: Receiver[ForwarderDownloadCommand]
    master.download_command_sender, sent = channel[ForwarderDownloadCommand]()
    with anyio.move_on_after(0.2):
        await master._jit_idle_reaper()
    return sent.collect()


@pytest.fixture
def quick_reaper(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EXO_JIT_ENABLED", "1")
    monkeypatch.setattr(master_main, "JIT_REAP_INTERVAL", 0.01)


@pytest.mark.usefixtures("quick_reaper")
async def test_the_download_of_an_unloaded_model_is_cancelled_once() -> None:
    """It was still being fetched (from the other Studio, say), and nobody needs it now"""
    instance = jit_instance()
    master, _ = master_with(instance)
    master.state = master.state.model_copy(
        update={"downloads": {NODE: [downloading(NODE, instance)]}}
    )
    long_idle(master)

    (sent,) = await run_reaper(master)

    assert not master.state.instances
    assert isinstance(sent.command, CancelDownload)
    assert sent.command.target_node_id == NODE
    assert sent.command.model_id == instance.shard_assignments.model_id


@pytest.mark.usefixtures("quick_reaper")
async def test_a_reaper_with_nothing_to_unload_cancels_no_download() -> None:
    """One a user started by hand, with no instance of the model"""
    master, _ = master_with()
    master.state = master.state.model_copy(
        update={"downloads": {NODE: [downloading(NODE, jit_instance())]}}
    )

    assert await run_reaper(master) == []
