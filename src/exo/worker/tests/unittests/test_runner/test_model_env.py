"""A model's own runner environment (exo.worker.runner.model_env, adurham fork): what the file may
say, that only that model's runners get it, and that one that can't be used fails the runner."""

import multiprocessing as mp
import os
import sys
from collections.abc import Iterator
from multiprocessing import resource_tracker
from pathlib import Path

import anyio
import pytest
from loguru import logger

import exo.worker.runner.supervisor as supervisor_module
from exo.shared.types.common import ModelId, NodeId
from exo.shared.types.events import Event, RunnerEvent, RunnerStatusUpdated
from exo.shared.types.tasks import Task, TaskId
from exo.shared.types.worker.instances import BoundInstance, InstanceId
from exo.shared.types.worker.runners import RunnerFailed, RunnerId
from exo.utils.channels import MpReceiver, MpSender, channel
from exo.worker.main import RUNNER_SHUTDOWN_GRACE, runner_shutdown_grace
from exo.worker.runner.bootstrap import RunnerTerminationError
from exo.worker.runner.model_env import (
    RUNNER_ENV_DIR,
    RUNNER_ENV_REQUIRED,
    RunnerEnvError,
    load_runner_env,
    parse_runner_env,
)
from exo.worker.runner.supervisor import (
    CONNECT_TIMEOUT_SECONDS,
    HANG_TIMEOUT_SECONDS,
    RunnerSupervisor,
)
from exo.worker.tests.unittests.conftest import get_bound_mlx_ring_instance

TUNED = ModelId("org/tuned-model")
PLAIN = ModelId("org/plain-model")

FILE = """
# How the tuned model runs
EXO_TEST_SETTING=its own
EXO_TEST_WITH_EQUALS=layers.*=q8, a space
EXO_TEST_EMPTY=
unset EXO_TEST_OF_THE_NODE
EXO_RUNNER_HANG_TIMEOUT_SECONDS=180
EXO_RUNNER_CONNECT_TIMEOUT_SECONDS=1200
EXO_SHUTDOWN_TASK_TIMEOUT_SECONDS=60
"""


@pytest.fixture(autouse=True)
def spawn() -> Iterator[None]:
    method = mp.get_start_method(allow_none=True)
    mp.set_start_method("spawn", force=True)
    # The runner is given the logger, and pytest's stderr can't go to another process
    logger.remove()
    yield
    logger.add(sys.stderr)
    mp.set_start_method(method, force=True)


@pytest.fixture
def directory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    (tmp_path / "org--tuned-model.env").write_text(FILE)
    monkeypatch.setenv(RUNNER_ENV_DIR, str(tmp_path))
    monkeypatch.setenv("EXO_TEST_SETTING", "the node's")
    monkeypatch.setenv("EXO_TEST_OF_THE_NODE", "here")
    return tmp_path


def _bound(model_id: ModelId) -> BoundInstance:
    return get_bound_mlx_ring_instance(
        instance_id=InstanceId("i"),
        model_id=model_id,
        runner_id=RunnerId("r"),
        node_id=NodeId("n"),
    )


def test_a_file_says_what_to_set_and_unset() -> None:
    env = parse_runner_env(Path("f.env"), FILE)

    assert env.values["EXO_TEST_WITH_EQUALS"] == "layers.*=q8, a space"
    assert env.values["EXO_TEST_EMPTY"] == ""
    assert env.unset == {"EXO_TEST_OF_THE_NODE"}
    assert env.applied_to({"EXO_TEST_OF_THE_NODE": "x", "OTHER": "stays"}) == {
        "OTHER": "stays",
        **env.values,
    }


@pytest.mark.parametrize(
    "line",
    [
        "no equals sign",
        "1NAME=x",
        "export A=1",
        "unset",
        "unset A B",
        "A=1\nA=2",
        "A=1\nunset A",
        "PATH=/tmp",
        "PYTHONPATH=/tmp",
        "DYLD_INSERT_LIBRARIES=/tmp/x.dylib",
        "LD_PRELOAD=/tmp/x.so",
        "unset HOME",
    ],
)
def test_a_file_that_is_not_understood_or_changes_the_code_is_refused(
    line: str,
) -> None:
    with pytest.raises(RunnerEnvError):
        parse_runner_env(Path("f.env"), line)


def test_only_a_model_with_a_file_has_an_environment_of_its_own(
    directory: Path,
) -> None:
    assert load_runner_env(PLAIN) is None
    tuned = load_runner_env(TUNED)
    assert tuned is not None
    assert tuned.path == directory / "org--tuned-model.env"


def test_without_the_directory_nothing_changes(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(RUNNER_ENV_DIR, raising=False)
    assert load_runner_env(TUNED) is None


def test_a_required_file_must_be_there(
    directory: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(RUNNER_ENV_REQUIRED, f"{TUNED}, {PLAIN}")
    assert load_runner_env(TUNED) is not None
    with pytest.raises(RunnerEnvError, match="org/plain-model must have"):
        load_runner_env(PLAIN)
    monkeypatch.delenv(RUNNER_ENV_DIR)
    with pytest.raises(RunnerEnvError, match="isn't set"):
        load_runner_env(TUNED)


def test_a_model_split_over_nodes_can_have_another_one(
    directory: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The links between them have settings of their own, and on one node it runs as before"""
    split = directory / "org--tuned-model@2.env"
    split.write_text("EXO_TEST_SETTING=for two")
    tuned = {nodes: load_runner_env(TUNED, nodes) for nodes in (1, 2, 3)}
    assert {nodes: env and env.path.name for nodes, env in tuned.items()} == {
        1: "org--tuned-model.env",
        2: "org--tuned-model@2.env",
        3: "org--tuned-model.env",
    }
    assert tuned[2] is not None and tuned[2].values == {"EXO_TEST_SETTING": "for two"}

    monkeypatch.setenv(RUNNER_ENV_REQUIRED, f"{TUNED}@2,{PLAIN}@2")
    assert load_runner_env(TUNED, 2) is not None
    assert load_runner_env(PLAIN) is None
    with pytest.raises(RunnerEnvError, match="org/plain-model@2 must have"):
        load_runner_env(PLAIN, 2)


async def test_a_runner_gets_the_one_for_its_instances_nodes(
    directory: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (directory / "org--tuned-model@2.env").write_text("EXO_TEST_SETTING=for two")
    split = _bound(TUNED)
    assignments = split.instance.shard_assignments
    assert len(assignments.node_to_runner) == 2
    here = {split.bound_node_id: split.bound_runner_id}
    alone = assignments.model_copy(update={"node_to_runner": here})
    instance = split.instance.model_copy(update={"shard_assignments": alone})
    whole = split.model_copy(update={"instance": instance})
    for bound, setting in ((whole, "its own"), (split, "for two")):
        said, _ = await _what_a_runner_says(TUNED, monkeypatch, bound)
        assert f"'EXO_TEST_SETTING': '{setting}'" in said


def _report_environment(
    bound_instance: BoundInstance,
    event_sender: MpSender[RunnerEvent | RunnerTerminationError],
    _tasks: MpReceiver[Task],
    _cancel: MpReceiver[TaskId],
    _logger: object,
    refused: str | None = None,
) -> None:
    """Instead of the runner: fails, saying what its environment is."""
    seen = {
        name: os.environ.get(name)
        for name in ("EXO_TEST_SETTING", "EXO_TEST_OF_THE_NODE", "EXO_TEST_EMPTY")
    }
    event_sender.send(
        RunnerTerminationError("E", f"{refused or seen}", f"{refused or seen}", "")
    )
    event_sender.close()
    event_sender.join()


async def _what_a_runner_says(
    model_id: ModelId,
    monkeypatch: pytest.MonkeyPatch,
    bound: BoundInstance | None = None,
) -> tuple[str, RunnerSupervisor]:
    monkeypatch.setattr(supervisor_module, "entrypoint", _report_environment)
    sender, receiver = channel[Event]()
    supervisor = await RunnerSupervisor.create(
        bound_instance=bound or _bound(model_id), event_sender=sender
    )
    said = ""
    async with anyio.create_task_group() as tg:
        tg.start_soon(supervisor.run)
        with anyio.fail_after(60):
            async for event in receiver:
                if isinstance(event, RunnerStatusUpdated) and isinstance(
                    event.runner_status, RunnerFailed
                ):
                    said = event.runner_status.error_message or ""
                    break
        supervisor.shutdown()
    return said, supervisor


async def test_only_that_models_runner_gets_it(
    directory: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    before = dict(os.environ)

    said, _ = await _what_a_runner_says(TUNED, monkeypatch)
    assert "'EXO_TEST_SETTING': 'its own'" in said
    assert "'EXO_TEST_OF_THE_NODE': None" in said
    assert "'EXO_TEST_EMPTY': ''" in said
    # The node keeps its own, and so does every other model's runner
    assert dict(os.environ) == before
    said, _ = await _what_a_runner_says(PLAIN, monkeypatch)
    assert "'EXO_TEST_SETTING': \"the node's\"" in said
    assert "'EXO_TEST_OF_THE_NODE': 'here'" in said
    assert "'EXO_TEST_EMPTY': None" in said


async def test_the_resource_tracker_keeps_the_nodes_environment(
    directory: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """It is started before the environment changes: it lives as long as the node, and every
    later runner shares it"""
    ensure_running = resource_tracker.ensure_running
    seen: list[str | None] = []

    def recorded() -> None:
        seen.append(os.environ.get("EXO_TEST_SETTING"))
        ensure_running()

    monkeypatch.setattr(resource_tracker, "ensure_running", recorded)
    await _what_a_runner_says(TUNED, monkeypatch)
    assert seen[0] == "the node's"


async def test_a_file_that_cannot_be_used_fails_the_runner(
    directory: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (directory / "org--tuned-model.env").write_text("nonsense")
    said, _ = await _what_a_runner_says(TUNED, monkeypatch)
    assert "line 1" in said


async def test_the_watchdogs_and_the_shutdown_go_by_it(
    directory: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sender, _ = channel[Event]()
    tuned = await RunnerSupervisor.create(
        bound_instance=_bound(TUNED), event_sender=sender
    )
    plain = await RunnerSupervisor.create(
        bound_instance=_bound(PLAIN), event_sender=sender
    )

    assert (tuned.hang_timeout, tuned.connect_timeout) == (180, 1200)
    assert runner_shutdown_grace(tuned.environment) == 60
    assert plain.environment is None
    assert (plain.hang_timeout, plain.connect_timeout) == (
        HANG_TIMEOUT_SECONDS,
        CONNECT_TIMEOUT_SECONDS,
    )
    assert runner_shutdown_grace(plain.environment) == RUNNER_SHUTDOWN_GRACE
