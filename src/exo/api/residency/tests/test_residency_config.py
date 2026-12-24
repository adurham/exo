# pyright: reportAny=false
"""The file that says which models are loaded on demand: what it must say, and that a mistake in it
is an error rather than something quietly left out."""

import json
from pathlib import Path

import pytest

from exo.api.residency.requests import Conversations, conversation_of
from exo.api.residency.tests.lab import DEEPSEEK, QWEN, config
from exo.shared.residency_config import (
    ResidencyConfig,
    ResidencyConfigError,
    read_residency_config,
)
from exo.shared.types.common import ModelId
from exo.shared.types.text_generation import (
    InputMessage,
    InputMessageContent,
    TextGenerationTaskParams,
)
from exo.shared.types.worker.instances import InstanceId


def written(tmp_path: Path, *path: str, value: object) -> Path:
    document = json.loads(config().model_dump_json())
    place = document
    for part in path[:-1]:
        place = place[part]
    if value is None:
        del place[path[-1]]
    else:
        place[path[-1]] = value
    file = tmp_path / "residency.json"
    file.write_text(json.dumps(document))
    return file


def test_a_good_file_is_read_as_it_was_written(tmp_path: Path) -> None:
    file = tmp_path / "residency.json"
    file.write_text(config().model_dump_json())
    assert read_residency_config(file) == config()


@pytest.mark.parametrize(
    ("path", "value", "said"),
    [
        (("home", "settings", "max_prefix_sessions"), None, "max_prefix_sessions"),
        (("home", "settings", "max_prefix_sessions"), 0, "max_prefix_sessions"),
        (("home", "settings", "max_prefix_session"), 8, "max_prefix_session"),
        (("home", "sharding"), None, "sharding"),
        (("home", "nodes"), 2, "replicas"),
        (("guest", "model_id"), str(QWEN), "share the names"),
        (("timers", "guest_quite_s"), 5, "guest_quite_s"),
        (("timers", "hold_total_s"), 10, "hold_load_s"),
        (("guest", "settings", "jit"), True, "jit"),
        (("home_split", "model_id"), str(DEEPSEEK), "must be the home model"),
        (("home_split", "nodes"), 1, "one node can't run over RDMA"),
        (("home_split", "max_replicas"), 2, "replicas"),
        (("home_split", "if_loaded_aliases"), ["q"], "names of its own"),
        (("home_split", "settings", "max_prefix_sessions"), None, "max_prefix_session"),
        (("home_splt",), {}, "home_splt"),
    ],
)
def test_a_mistake_is_named(
    tmp_path: Path, path: tuple[str, ...], value: object, said: str
) -> None:
    with pytest.raises(ResidencyConfigError, match=said):
        read_residency_config(written(tmp_path, *path, value=value))


def test_the_home_model_needs_no_split_form(tmp_path: Path) -> None:
    whole = read_residency_config(written(tmp_path, "home_split", value=None))
    assert whole.home_split is None and whole == config(split=False)
    assert whole.form("home", 1) == whole.home
    assert whole.form("home", 2) is None


def test_the_forms_of_a_model() -> None:
    """By the number of nodes, which is how an instance found in the cluster is told"""
    both = config(split=True)
    assert both.form("home", 1) is both.home
    assert both.form("home", 2) is both.home_split
    assert both.form("home", 3) is None
    assert both.form("guest", 2) is both.guest
    assert both.form("guest", 1) is None
    # They are one model: by either form's name, it is the home model
    assert both.home_split is not None
    assert both.role_of(str(both.home_split.model_id)) == ("home", False)


def test_a_missing_file_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(ResidencyConfigError, match="Can't read"):
        read_residency_config(tmp_path / "none.json")


def test_names() -> None:
    residency: ResidencyConfig = config()
    assert residency.role_of(str(QWEN)) == ("home", False)
    assert residency.role_of("qwen4-if-loaded") == ("home", True)
    assert residency.role_of(str(DEEPSEEK)) == ("guest", False)
    assert residency.role_of("gpt-4o") is None
    assert residency.is_managed(str(QWEN)) and not residency.is_managed("x")


def _params(*turns: tuple[str, str]) -> TextGenerationTaskParams:
    return TextGenerationTaskParams(
        model=ModelId("m"),
        input=[InputMessage(role="user", content=InputMessageContent("last"))],
        chat_template_messages=[
            {"role": role, "content": content} for role, content in turns
        ],
    )


def test_a_conversation_is_known_by_its_start() -> None:
    first = _params(("system", "s"), ("user", "hello"))
    second = _params(
        ("system", "s"), ("user", "hello"), ("assistant", "hi"), ("user", "more")
    )
    other = _params(("system", "s"), ("user", "bye"))
    assert conversation_of(first) == conversation_of(second) != conversation_of(other)


def test_the_least_recent_conversations_are_forgotten() -> None:
    kept = Conversations(kept=2)
    a, b = InstanceId("a"), InstanceId("b")
    for conversation in ("1", "2", "1", "3"):
        kept.served(conversation, b)
    assert kept.order("1", [a, b], {}, 4) == [b, a]
    assert kept.order("2", [a, b], {}, 4) == [a, b]
    assert kept.order(None, [a, b], {}, 4) == [a, b]
