"""Environment variables for the runners of one model (adurham fork).

Much of the MLX engines is tuned with environment variables, and a runner inherits the node's.
Two models that take turns in one cluster can need different ones: DeepSeek V4.1 runs with about
150 that would change how another model on the same node is served.

``EXO_RUNNER_ENV_DIR`` names a directory of files, one per model, ``<org>--<model>.env``. A model
that also runs split over several nodes can have another one for that, ``<org>--<model>@2.env``
for two nodes: the links between them have settings of their own. Then only that one counts.

    # comment
    EXO_SPECULATIVE=1
    unset EXO_PRIORITY_QUEUE

A value is everything after the first ``=``, as it stands (no quotes, no expansion). The model's
runners start with the node's environment with these changes; every other process keeps the
node's. Without the directory, or a file for the model, nothing changes.

It is a file on the node, not a field of the model card: cards travel between nodes, and an
environment can make a process run other code. For the same reason a file may not set the
variables that decide which code runs (REFUSED).

``EXO_RUNNER_ENV_REQUIRED`` lists models (ids, comma-separated, ``<id>@2`` for one on two nodes)
that must have a file: without it their runners fail to start, rather than one of an instance's
nodes running on defaults.
"""

import hashlib
import os
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from exo.shared.types.common import ModelId

RUNNER_ENV_DIR = "EXO_RUNNER_ENV_DIR"
RUNNER_ENV_REQUIRED = "EXO_RUNNER_ENV_REQUIRED"

_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
# Which code a process runs, and as whom, isn't a model's to say
REFUSED = frozenset({"PATH", "HOME", "USER", "SHELL", "TMPDIR", "VIRTUAL_ENV"})
REFUSED_PREFIXES = ("PYTHONPATH", "PYTHONHOME", "PYTHONSTARTUP", "DYLD_", "LD_")


class RunnerEnvError(ValueError):
    """The model's environment file can't be used."""


@dataclass(frozen=True)
class RunnerEnv:
    path: Path
    values: Mapping[str, str]
    unset: frozenset[str]
    # Of the file: the runners of one instance log it, so that a difference between nodes shows
    digest: str

    def applied_to(self, environment: Mapping[str, str]) -> dict[str, str]:
        return {
            name: value for name, value in environment.items() if name not in self.unset
        } | dict(self.values)

    def __str__(self) -> str:
        return (
            f"{self.path} (sha256 {self.digest}, sets {len(self.values)}, "
            f"unsets {len(self.unset)})"
        )


def parse_runner_env(path: Path, text: str) -> RunnerEnv:
    values: dict[str, str] = {}
    unset: set[str] = set()
    for number, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        name, equals, value = line.partition("=")
        removes = not equals and line.startswith("unset ")
        if removes:
            name = line.removeprefix("unset ").strip()
        if not (equals or removes) or not _NAME.fullmatch(name):
            raise RunnerEnvError(
                f"{path}, line {number}: neither NAME=value nor unset NAME: {line[:60]!r}"
            )
        if name in REFUSED or name.startswith(REFUSED_PREFIXES):
            raise RunnerEnvError(
                f"{path}, line {number}: {name} decides which code runs, a model can't set it"
            )
        if name in values or name in unset:
            raise RunnerEnvError(f"{path}, line {number}: {name} is there twice")
        if removes:
            unset.add(name)
        else:
            values[name] = value
    return RunnerEnv(
        path=path,
        values=values,
        unset=frozenset(unset),
        digest=hashlib.sha256(text.encode()).hexdigest()[:12],
    )


def load_runner_env(
    model_id: ModelId,
    nodes: int = 1,
    environment: Mapping[str, str] | None = None,
) -> RunnerEnv | None:
    """The file on this node for a model's instance over this many nodes, or None if it has none.
    Read each time a runner starts, so a changed file counts from the model's next load."""
    environment = os.environ if environment is None else environment
    directory = environment.get(RUNNER_ENV_DIR, "").strip()
    required = {
        name.strip() for name in environment.get(RUNNER_ENV_REQUIRED, "").split(",")
    }
    # The file for this many nodes, then the model's
    forms = [f"@{nodes}", ""] if nodes > 1 else [""]
    path: Path | None = None
    for form in forms:
        path = (
            Path(directory).expanduser() / f"{model_id.normalize()}{form}.env"
            if directory
            else None
        )
        if path is not None and path.exists():
            break
        if f"{model_id}{form}" in required:
            raise RunnerEnvError(
                f"{model_id}{form} must have an environment file on this node "
                f"({RUNNER_ENV_REQUIRED}), and "
                + (f"{path} isn't there" if path else f"{RUNNER_ENV_DIR} isn't set")
            )
    if path is None or not path.exists():
        return None
    try:
        text = path.read_text()
    except (OSError, UnicodeDecodeError) as error:
        raise RunnerEnvError(f"Can't read {path}: {error}") from error
    return parse_runner_env(path, text)
