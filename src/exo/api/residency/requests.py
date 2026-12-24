"""The requests the residency controller counts, and what one it doesn't serve is told."""

import hashlib
import json
from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Final, Literal, final

from exo.shared.request_errors import MODEL_AWAY
from exo.shared.residency_config import Role
from exo.shared.types.text_generation import TextGenerationTaskParams
from exo.shared.types.worker.instances import InstanceId

# Why a request isn't served. The first five are the rules at work, not a fault: whoever watches
# for failures must be able to leave them out.
RefusalReason = Literal[
    # Asked for only if loaded, and it isn't
    "not_loaded",
    # The other model is in use
    "other_model_in_use",
    # The other model is being loaded in its place
    "making_room",
    # Too many swaps within the hour
    "swap_limit",
    # The controller is paused
    "paused",
    # A device or link the model needs isn't there (a game has the device, say)
    "device_away",
    "load_failed",
    # It was held as long as a request is held
    "hold_timeout",
]
POLICY: Final[frozenset[RefusalReason]] = frozenset(
    {"not_loaded", "other_model_in_use", "making_room", "swap_limit", "paused"}
)
# What Retry-After says. Short on purpose, whatever the real wait is: a client with another
# provider to turn to does so after this (Hermes waits it out, tries once more, then turns), and
# a long one would only keep it from there. The message has the real expectation.
RETRY_AFTER_SECONDS: Final = 2


@final
@dataclass(frozen=True)
class Refusal:
    reason: RefusalReason
    detail: str

    @property
    def by_policy(self) -> bool:
        return self.reason in POLICY

    @property
    def message(self) -> str:
        return f"{MODEL_AWAY}{self.detail}"


class RefusedError(Exception):
    def __init__(self, refusal: Refusal) -> None:
        super().__init__(refusal.message)
        self.refusal = refusal


@final
@dataclass(eq=False)
class Lease:
    """One request, from when it arrives until its HTTP exchange has ended, however it ends"""

    role: Role
    # False: served only if the model is loaded, and never a reason to load, keep or unload one
    primary: bool
    since: float
    conversation: str | None
    _on_close: Callable[["Lease"], None]
    # False: one that has to be answered at once. It is served, and counts as use, if the model
    # is loaded, and is no reason to load it
    can_wait: bool = True
    # None: still waiting for its model
    admitted_at: float | None = None
    instance_id: InstanceId | None = None
    # It had to wait
    held: bool = False
    # It has had its answer, to the end
    served: bool = False
    closed: bool = False

    @property
    def active(self) -> bool:
        return self.admitted_at is not None and not self.closed

    @property
    def waiting(self) -> bool:
        return self.held and self.admitted_at is None and not self.closed

    def close(self) -> None:
        if not self.closed:
            self.closed = True
            self._on_close(self)


def conversation_of(params: TextGenerationTaskParams) -> str:
    """What stays the same from turn to turn of a conversation: everything up to its first user
    message. (The system prompt alone is the same for every conversation of an agent.)"""
    start: list[object] = []
    if params.chat_template_messages is not None:
        for message in params.chat_template_messages:
            start.append([message.get("role"), message.get("content")])
            if message.get("role") == "user":
                break
    else:
        start.append(params.instructions)
        for item in params.input:
            start.append([item.role, item.content])
            if item.role == "user":
                break
    text = json.dumps(start, default=str, sort_keys=True)
    return hashlib.sha256(text.encode()).hexdigest()[:32]


@final
@dataclass
class Conversations:
    """Which instance has each conversation's prompt cached: the one that served it last"""

    kept: int = 2048
    _instances: OrderedDict[str, InstanceId] = field(default_factory=OrderedDict)

    def served(self, conversation: str, instance_id: InstanceId) -> None:
        self._instances[conversation] = instance_id
        self._instances.move_to_end(conversation)
        while len(self._instances) > self.kept:
            self._instances.popitem(last=False)

    def order(
        self,
        conversation: str | None,
        candidates: Sequence[InstanceId],
        in_flight: Mapping[InstanceId, int],
        full_at: int,
    ) -> list[InstanceId]:
        """The candidates (least busy first) with the conversation's own before the others,
        unless that one is full and another isn't."""
        own = self._instances.get(conversation) if conversation is not None else None
        if own is None or own not in candidates:
            return list(candidates)
        best = candidates[0]
        if in_flight.get(own, 0) >= full_at > in_flight.get(best, 0):
            return list(candidates)
        return [own, *(other for other in candidates if other != own)]
