import subprocess
import sys
from pathlib import Path
from types import ModuleType

import pytest

from exo.utils.loaded_code import loaded_code


def _git(folder: Path, *args: str) -> str:
    who = ["-c", "user.name=t", "-c", "user.email=t@example.com"]
    run = subprocess.run(
        ["git", *who, *args], cwd=folder, capture_output=True, text=True, check=True
    )
    return run.stdout.strip()


def _load(name: str, file: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    module = ModuleType(name)
    module.__file__ = str(file)
    monkeypatch.setitem(sys.modules, name, module)


def test_names_the_commit_that_is_checked_out(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    code = tmp_path / "package" / "__init__.py"
    code.parent.mkdir()
    code.write_text("x = 1\n")
    _git(tmp_path, "init", "-q")
    _git(tmp_path, "add", ".")
    _git(tmp_path, "commit", "-q", "-m", "one")
    commit = _git(tmp_path, "rev-parse", "HEAD")
    _load("package", code, monkeypatch)

    assert loaded_code("package") == f"package {commit} ({code.parent.resolve()})"
    code.write_text("x = 2\n")
    assert f"package {commit}-dirty (" in loaded_code("package")


def test_a_package_without_a_checkout_is_no_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path.parent))
    _load("package", tmp_path / "__init__.py", monkeypatch)
    _load("gone", tmp_path / "gone" / "__init__.py", monkeypatch)
    folder = tmp_path.resolve()
    assert loaded_code("package", "gone", "no_such_package") == (
        f"package unknown ({folder}), gone unknown ({folder / 'gone'}), "
        "no_such_package not loaded"
    )
