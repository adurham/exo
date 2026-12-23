"""Models that take turns in one cluster, because they don't fit beside each other (adurham fork).

``EXO_MODELS_BY_TURNS`` names them (model ids, comma-separated). One that isn't loaded now is
away, not unknown: a request for it gets a 503 with a Retry-After instead of a 404. Clients that
have another provider to turn to do so on a 503.

``EXO_GUEST_MODELS`` names those of them that are only ever swapped in for a while (POST
/instance/swap). A guest's deployment ends with its instance. The cluster places any other
launched model again when a lost node is back; a guest would then meet what was loaded in its
place meanwhile.

Read by the nodes themselves, all with the same values: none of it is sent between them.
"""

import os
from collections.abc import Container

MODELS_BY_TURNS = "EXO_MODELS_BY_TURNS"
GUEST_MODELS = "EXO_GUEST_MODELS"


def _named_in(variable: str) -> Container[str]:
    names = os.environ.get(variable, "").split(",")
    return frozenset(name.strip() for name in names if name.strip())


def takes_turns(model_id: str) -> bool:
    return model_id in _named_in(MODELS_BY_TURNS)


def is_guest(model_id: str) -> bool:
    return model_id in _named_in(GUEST_MODELS)
