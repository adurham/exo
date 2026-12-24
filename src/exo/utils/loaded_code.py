import os
import subprocess
import sys
from pathlib import Path


def _commit(folder: Path) -> str:
    try:
        git = subprocess.run(
            ["git", "describe", "--always", "--dirty", "--abbrev=40", "--exclude=*"],
            cwd=folder,
            env={**os.environ, "GIT_OPTIONAL_LOCKS": "0"},
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    return git.stdout.strip() or "unknown"


def loaded_code(*packages: str) -> str:
    """The commit and folder that each of these packages was imported from, for the log.

    Their versions don't tell: a checkout keeps the version it was installed with when another
    commit is checked out in it."""
    found: list[str] = []
    for name in packages:
        file = getattr(sys.modules.get(name), "__file__", None)
        if not isinstance(file, str):
            found.append(f"{name} not loaded")
            continue
        folder = Path(file).resolve().parent
        found.append(f"{name} {_commit(folder)} ({folder})")
    return ", ".join(found)
