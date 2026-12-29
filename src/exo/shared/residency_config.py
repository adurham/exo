"""Which models a cluster loads and unloads on demand, and by what rules (adurham fork).

``EXO_RESIDENCY_CONFIG`` names a JSON file, the same on every node. Without it nothing changes.
With it, two models take turns in the cluster: the ``home`` model, which is loaded whenever
nothing else is asked for, and the ``guest``, which needs every node and is loaded for as long as
it is used. They never share a node.

The home model can have a second form, ``home_split``: one instance over several nodes, for as
long as they are there. Without them, or without that form, it runs whole on one node.

One writer decides what is loaded: the controller in the API's process (exo.api.residency). The
master reads the same file only to know which models to leave to it: it doesn't place them again
by itself after a lost node (exo.master.deployments), because by then the other model may be
where they were.

Read once, as the process starts. A file that can't be used stops the process with the reason:
running without the controller would leave the cluster with nothing loaded, and no word why.
"""

import functools
import os
import sys
from pathlib import Path
from typing import Annotated, Final, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from exo.shared.types.common import ModelId
from exo.shared.types.worker.instances import InstanceMeta, InstanceSettings
from exo.shared.types.worker.shards import Sharding

RESIDENCY_CONFIG: Final = "EXO_RESIDENCY_CONFIG"

Role = Literal["home", "guest"]
Seconds = Annotated[float, Field(ge=0)]


class ResidencyConfigError(ValueError):
    """The residency file can't be used."""


class _Strict(BaseModel):
    # A misspelt setting is an error, not a setting that is quietly not there
    model_config = ConfigDict(frozen=True, extra="forbid")


class ManagedModel(_Strict):
    model_id: ModelId
    # Other names for the model, asked for as the model itself is
    aliases: tuple[str, ...] = ()
    # Names under which it is only served if it is loaded: such a request never loads or unloads
    # anything, and never counts as use
    if_loaded_aliases: tuple[str, ...] = ()
    sharding: Sharding
    instance_meta: InstanceMeta
    # How many nodes one instance runs on
    nodes: int = Field(ge=1)
    # The most instances of it at once
    max_replicas: int = Field(default=1, ge=1)
    # What every instance of it is launched with. max_prefix_sessions has to be said: without a
    # limit a runner's cached prompts grow until the Mac is full (129.5 of 128 GB, 2026-12-22)
    settings: InstanceSettings
    # Free memory each of its nodes must report before it is placed there
    min_free_gib: float = Field(gt=0)
    # The RDMA control channel must use an address that starts with this
    coordinator_prefix: str | None = None
    # How long a load may go without any sign of progress, and how long it may take in all
    no_progress_s: Seconds = 60.0
    load_max_s: Seconds = 300.0
    # How long its runners may take to be gone (they park their conversations first)
    unload_max_s: Seconds = 150.0

    @model_validator(mode="after")
    def _usable(self) -> Self:
        cap = self.settings.max_prefix_sessions
        if cap is None:
            # A byte budget is the other way to bound the prefix cache (memory-based:
            # plenty of small chats plus a few huge ones). One of the two must be said.
            if not self.settings.max_prefix_bytes:
                raise ValueError(
                    f"{self.model_id}: settings needs max_prefix_sessions or max_prefix_bytes"
                )
        elif cap < 1:
            raise ValueError(
                f"{self.model_id}: settings.max_prefix_sessions must be a number above 0"
            )
        if self.settings.jit:
            raise ValueError(f"{self.model_id}: settings.jit can't be used here")
        if self.nodes == 1 and self.instance_meta == InstanceMeta.MlxJaccl:
            raise ValueError(f"{self.model_id}: one node can't run over RDMA")
        if self.nodes > 1 and self.max_replicas > 1:
            raise ValueError(
                f"{self.model_id}: only a one-node model can have replicas"
            )
        return self

    @property
    def names(self) -> frozenset[str]:
        return frozenset({str(self.model_id), *self.aliases, *self.if_loaded_aliases})


class Timers(_Strict):
    # The guest may be unloaded for the home model once it has been unused for this long
    guest_quiet_s: Seconds = 300.0
    # ... and goes by itself after this long
    guest_idle_home_s: Seconds = 1800.0
    # The home model may be unloaded for the guest once it has been unused for this long
    home_quiet_s: Seconds = 30.0
    # A guest request that has waited this long closes the home model to new requests
    guest_patience_s: Seconds = 180.0
    # The home model refused for this long gets its turn at the guest's next gap. Refusals
    # further apart than home_refusal_gap_s aren't one run of them
    home_starved_s: Seconds = 900.0
    home_refusal_gap_s: Seconds = 300.0
    # How long a request is held from when its model starts to load, and in all. In all must
    # stay below what clients give a silent stream (Hermes: 900 s)
    hold_load_s: Seconds = 300.0
    hold_total_s: Seconds = 840.0
    # A replica is added once the home model has been full for this long
    scale_out_after_s: Seconds = 20.0
    # A guest that can't reach one of its nodes for this long is given up
    node_away_s: Seconds = 15.0
    # At start, how long this node has to show up in the cluster's state before the home model is
    # loaded
    settle_s: Seconds = 20.0
    # ... and how long what its split form needs has to show up, too: the first while a request
    # waits, the second while none does
    split_settle_wanted_s: Seconds = 15.0
    split_settle_s: Seconds = 45.0
    # From whole to split, which costs the cached prompts: a long chat is then read again for
    # minutes. That form has to have been possible for split_steady_s without a break, and the
    # home model unused: for split_quiet_s at first, and for less and less the longer it has
    # been possible, but always for split_quiet_least_s. At split_force_s nothing would be left
    split_steady_s: Seconds = 60.0
    split_quiet_s: Seconds = 600.0
    split_quiet_least_s: Seconds = 300.0
    split_force_s: Annotated[float, Field(gt=0)] = 28800.0
    # One that lasted less than this, whatever ended it, is tried again only after a pause:
    # those of a guest that failed to load
    split_lasts_s: Seconds = 1800.0
    # From split to whole, with nothing having failed yet: the link between its nodes has been
    # gone for this long, and nothing was served since. A short break costs nothing
    link_lost_s: Seconds = 120.0
    # How long freed memory has to come back
    memory_return_s: Seconds = 120.0
    # Waits after a failed load: doubled each time, up to the last
    guest_backoff_s: Seconds = 300.0
    guest_backoff_max_s: Seconds = 3600.0
    home_backoff_s: Seconds = 10.0
    home_backoff_max_s: Seconds = 300.0


class ResidencyConfig(_Strict):
    home: ManagedModel
    guest: ManagedModel
    # The home model as one instance over several nodes; null: it always runs whole
    home_split: ManagedModel | None = None
    timers: Timers = Timers()
    # The home model is full with this many requests in flight on one instance
    home_full_at: int = Field(default=4, ge=1)
    # At most this many swaps within swap_window_s; then none for freeze_s
    max_swaps: int = Field(default=6, ge=1)
    swap_window_s: Seconds = 3600.0
    freeze_s: Seconds = 900.0
    # The header a client names its conversation in
    affinity_header: str = "x-session-id"

    @model_validator(mode="after")
    def _apart(self) -> Self:
        if shared := self.home.names & self.guest.names:
            raise ValueError(f"home and guest share the names {sorted(shared)}")
        if self.home.nodes != 1:
            raise ValueError("the home model must run on one node")
        if (split := self.home_split) is not None:
            if split.model_id != self.home.model_id:
                raise ValueError("home_split must be the home model")
            if split.nodes < 2:
                raise ValueError("home_split must run on several nodes")
            if split.names != frozenset({str(split.model_id)}):
                raise ValueError("home_split can't have names of its own")
        if self.guest.max_replicas != 1:
            raise ValueError("the guest runs once")
        if self.timers.hold_load_s > self.timers.hold_total_s:
            raise ValueError("timers.hold_load_s is longer than timers.hold_total_s")
        return self

    def model(self, role: Role) -> ManagedModel:
        return self.home if role == "home" else self.guest

    def form(self, role: Role, nodes: int) -> ManagedModel | None:
        """The model as it is launched on this many nodes. None: it isn't"""
        forms = (self.home, self.home_split) if role == "home" else (self.guest,)
        return next((it for it in forms if it is not None and it.nodes == nodes), None)

    def role_of(self, name: str) -> tuple[Role, bool] | None:
        """The role of the model that goes by this name, and whether the name asks for it only
        if it is loaded. None for any other model."""
        for role in ("home", "guest"):
            model = self.model(role)
            if name in model.names:
                return role, name in model.if_loaded_aliases
        return None

    def aliases(self) -> dict[str, tuple[str, ...]]:
        """Each model's other names"""
        return {
            str(model.model_id): (*model.aliases, *model.if_loaded_aliases)
            for model in (self.home, self.guest)
        }

    def is_managed(self, model_id: str) -> bool:
        return model_id in (self.home.model_id, self.guest.model_id)


def read_residency_config(path: Path) -> ResidencyConfig:
    try:
        return ResidencyConfig.model_validate_json(path.expanduser().read_bytes())
    except OSError as error:
        raise ResidencyConfigError(f"Can't read {path}: {error}") from error
    except ValidationError as error:
        problems = "; ".join(
            f"{'.'.join(str(part) for part in problem['loc']) or 'file'}: {problem['msg']}"
            for problem in error.errors()
        )
        raise ResidencyConfigError(f"{path} can't be used: {problems}") from error


@functools.cache
def residency_config() -> ResidencyConfig | None:
    """This process's residency file, or None without one."""
    path = os.environ.get(RESIDENCY_CONFIG, "").strip()
    return read_residency_config(Path(path)) if path else None


def is_managed(model_id: str) -> bool:
    """Whether the controller alone decides where and when this model runs."""
    config = residency_config()
    return config is not None and config.is_managed(model_id)


def main() -> None:
    """``python -m exo.shared.residency_config FILE``: check a file before it is deployed."""
    if len(sys.argv) != 2:
        raise SystemExit("usage: python -m exo.shared.residency_config FILE")
    try:
        config = read_residency_config(Path(sys.argv[1]))
    except ResidencyConfigError as error:
        raise SystemExit(str(error)) from None
    split = config.home_split
    on = f", on {split.nodes} nodes when they are there" if split is not None else ""
    print(f"ok: home {config.home.model_id}{on}; guest {config.guest.model_id}")


if __name__ == "__main__":
    main()
