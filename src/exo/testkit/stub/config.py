"""How a node's stub runners behave on their way to serving, set by the harness for each node.

The harness writes the file named by EXO_TESTKIT_STUB_CONFIG; the stub reads it at the start
of every phase (connect, load, warm-up), so a test can change it between launches.
"""

import os
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, ValidationError

from exo.testkit.stub.directives import FaultKind

STUB_CONFIG_ENV = "EXO_TESTKIT_STUB_CONFIG"
# Where the stub's ring connections go through the harness, so the harness can cut them
RING_PROXY_ENV = "EXO_TESTKIT_RING_PROXY"

Phase = Literal["connect", "load", "warmup"]


class StubConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)

    # Before the runner process does anything (exo's bootstrap included): a slow start, as
    # importing MLX and the model code is from a cold disk or on a busy machine
    start_seconds: float = 0.0
    connect_seconds: float = 0.0
    load_seconds: float = 0.0
    warmup_seconds: float = 0.0
    # A fault the runner meets in one phase: on every rank, or only on `fault_rank`; every
    # time, or only the first `fault_limit` times on this node (a replacement runner then
    # gets through)
    fault_phase: Phase | None = None
    fault: FaultKind = "none"
    fault_rank: int | None = None
    fault_limit: int | None = None
    # ... and only in the runners of this model
    fault_model: str | None = None
    # Added to load_seconds for each GiB of the runner's share of the model
    load_seconds_per_gib: float = 0.0
    # Told to stop, a runner neither ends by itself nor on SIGTERM
    ignores_stop: bool = False


def claim_fault(config: StubConfig) -> bool:
    """Whether this runner meets the configured fault now, counting it against the limit."""
    if config.fault_limit is None:
        return True
    path = config_path()
    if path is None:
        return True
    counter = path.with_suffix(".faults")
    try:
        used = int(counter.read_text() or "0")
    except (FileNotFoundError, ValueError):
        used = 0
    if used >= config.fault_limit:
        return False
    counter.write_text(str(used + 1))
    return True


# The memory of a node's (simulated) machine in GiB. Its runners note there what they hold: a file
# per process, which counts while the process lives
MEMORY_ENV = "EXO_TESTKIT_MEMORY_GIB"
MEMORY_DIR_ENV = "EXO_TESTKIT_MEMORY_DIR"


def hold_memory(gib: float) -> None:
    if directory := os.environ.get(MEMORY_DIR_ENV):
        Path(directory).mkdir(parents=True, exist_ok=True)
        (Path(directory) / str(os.getpid())).write_text(str(gib))


def held_memory() -> float:
    """What the node's live runners hold, in GiB"""
    held = 0.0
    directory = Path(os.environ.get(MEMORY_DIR_ENV, "/nonexistent"))
    for note in directory.glob("*") if directory.is_dir() else ():
        try:
            os.kill(int(note.name), 0)
            held += float(note.read_text() or "0")
        except (ProcessLookupError, ValueError, FileNotFoundError):
            note.unlink(missing_ok=True)
    return held


def config_path() -> Path | None:
    path = os.environ.get(STUB_CONFIG_ENV)
    return Path(path) if path else None


def read_config() -> StubConfig:
    path = config_path()
    if path is None:
        return StubConfig()
    try:
        return StubConfig.model_validate_json(path.read_bytes())
    except FileNotFoundError:
        return StubConfig()
    except ValidationError as error:
        raise ValueError(f"bad stub config in {path}: {error}") from error


def write_config(path: Path, config: StubConfig) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(config.model_dump_json())
    os.replace(temporary, path)


def ring_proxy_port() -> int | None:
    port = os.environ.get(RING_PROXY_ENV)
    return int(port) if port else None
