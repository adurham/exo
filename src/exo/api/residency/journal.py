"""The log of what the residency controller did, and why: the last entries in memory for the status
endpoint, all of them as JSON lines in a file. No request's text is ever in it."""

import json
import time
from collections import deque
from collections.abc import Mapping
from pathlib import Path
from typing import Final, cast, final

from loguru import logger

_KEPT_IN_MEMORY: Final = 200
# Months of transitions; the one file before is kept
_MAX_FILE_BYTES: Final = 5 * 1024 * 1024
# What monitoring looks for in the log
ALERT: Final = "RESIDENCY ALERT"


@final
class Journal:
    def __init__(self, path: Path | None) -> None:
        self._path = path
        self._entries: deque[dict[str, object]] = deque(maxlen=_KEPT_IN_MEMORY)
        self.alerts = 0

    def note(
        self, event: str, *, alert: bool = False, **details: object
    ) -> Mapping[str, object]:
        noted: dict[str, object] = {
            "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "event": event,
            **({"alert": True} if alert else {}),
            **{name: value for name, value in details.items() if value is not None},
        }
        # What the status endpoint sends must be JSON, whatever was noted
        line = json.dumps(noted, default=str)
        entry = cast(dict[str, object], json.loads(line))
        self._entries.append(entry)
        said = ", ".join(f"{name}={value}" for name, value in details.items() if value)
        if alert:
            self.alerts += 1
            logger.error(f"{ALERT}: {event} ({said})")
        else:
            logger.info(f"Residency: {event} ({said})")
        self._write(line)
        return entry

    def last(self, count: int) -> list[dict[str, object]]:
        return list(self._entries)[-count:]

    def _write(self, line: str) -> None:
        if self._path is None:
            return
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            if self._path.exists() and self._path.stat().st_size > _MAX_FILE_BYTES:
                self._path.replace(self._path.with_suffix(".1.jsonl"))
            with self._path.open("a") as file:
                file.write(line + "\n")
        except OSError as error:
            # What it says is in exo's log as well; a full disk must not stop the models
            logger.warning(f"Can't write {self._path}: {error}")
