"""Which instance of a model has the prompt of a chat cached (adurham fork).

Our cluster runs an instance of the same model on each Mac, and each has a prompt cache of its
own. For a new chat the instance with the fewest requests in flight is best. The next turn of a
chat takes seconds where its prompt is cached, and on the other Mac all of it is read again: 245 s
for 241K tokens. On 2026-12-23 side agents kept one Mac busier than the other, and one chat was
sent away from its prompt three times within an hour.

The residency controller has this rule too, for the models that it manages.
"""

import hashlib
import json
from collections import OrderedDict
from collections.abc import Mapping
from typing import Final, final

from exo.shared.types.text_generation import TextGenerationTaskParams
from exo.shared.types.worker.instances import InstanceId

# With this many requests in flight at its own instance, a chat goes to a less busy one. And one
# more for each of these characters (about 55K tokens, 45 s to read): it is better to wait there
# than to read a long prompt again.
FULL_AT: Final = 4
CHARACTERS_PER_REQUEST: Final = 200_000
# Shorter prompts (about 5K tokens) are read again in no time. They are spread as before, so that
# health checks still reach every instance.
MIN_CHARACTERS: Final = 20_000
_KEPT: Final = 2048


def _chat_of(params: TextGenerationTaskParams) -> tuple[str | None, int]:
    """What stays the same from turn to turn: everything up to and with the first user message.
    (The system prompt alone is the same for all chats of an agent.) None for a short prompt.
    And the length of the prompt in characters."""
    if params.chat_template_messages is not None:
        messages: list[tuple[object, object]] = [
            (message.get("role"), message.get("content"))
            for message in params.chat_template_messages
        ]
    else:
        messages = [("system", params.instructions)]
        messages += [(message.role, message.content) for message in params.input]
    length = sum(len(str(content)) for _, content in messages)
    if length < MIN_CHARACTERS:
        return None, length
    first_user = next(
        (i for i, (role, _) in enumerate(messages) if role == "user"), len(messages)
    )
    start = [str(params.model), messages[: first_user + 1]]
    return hashlib.sha256(json.dumps(start, default=str).encode()).hexdigest(), length


@final
class ChatPlaces:
    def __init__(self) -> None:
        self._places: OrderedDict[str, InstanceId] = OrderedDict()

    def served(self, params: TextGenerationTaskParams, instance_id: InstanceId) -> None:
        """This instance took a turn of the chat, so it has its prompt from now on."""
        chat, _ = _chat_of(params)
        if chat is None:
            return
        self._places[chat] = instance_id
        self._places.move_to_end(chat)
        while len(self._places) > _KEPT:
            self._places.popitem(last=False)

    def as_seen_by(
        self, params: TextGenerationTaskParams, in_flight: Mapping[InstanceId, int]
    ) -> Mapping[InstanceId, int]:
        """The requests in flight, with the chat's own instance before all others."""
        if not self._places:
            return in_flight
        chat, length = _chat_of(params)
        own = self._places.get(chat) if chat is not None else None
        full_at = FULL_AT + length // CHARACTERS_PER_REQUEST
        if own is None or in_flight.get(own, 0) >= full_at:
            return in_flight
        return {**in_flight, own: -1}
