"""Discovery and initialization of a local Revenant workspace."""

from __future__ import annotations

import json
import os
import re
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path

from pipeline.errors import UsageError
from pipeline.fsutil import atomic_write_bytes, atomic_write_json, file_lock
from pipeline.paths import COMMIT_NAME

PROJECT_FOLDER = ".revenant"
PROJECT_FILE = "project.json"
OUTPUTS_ENV = "REVENANT_OUTPUTS"


@dataclass(frozen=True)
class Project:
    directory: Path
    place: str

    @property
    def data(self) -> Path:
        return self.directory / PROJECT_FOLDER

    @property
    def outputs(self) -> Path:
        return self.data / "outputs"


def read_project(directory: Path) -> Project | None:
    marker = directory / PROJECT_FOLDER / PROJECT_FILE
    if not marker.exists() and not marker.is_symlink():
        return None
    try:
        data = json.loads(marker.read_text(encoding="utf-8"))
        place = data.get("place") if isinstance(data, dict) and data.get("version") == 1 else None
        if isinstance(place, str) and COMMIT_NAME.fullmatch(place):
            return Project(directory, place)
    except (OSError, ValueError):
        pass
    raise UsageError(f"cannot read Revenant project configuration at {marker}")


def find_project(directory: Path) -> Project | None:
    directory = directory.resolve()
    for parent in (directory, *directory.parents):
        if (project := read_project(parent)) is not None:
            return project
    return None


def init_project(directory: Path, name: str | None) -> Project:
    directory = directory.resolve()
    if name is not None and COMMIT_NAME.fullmatch(name) is None:
        raise UsageError(f"--name must match {COMMIT_NAME.pattern}, got {name!r}")
    data = directory / PROJECT_FOLDER
    lock = file_lock(data / ".init.lock") if os.name == "posix" else nullcontext()
    with lock:
        previous = read_project(directory)
        if previous:
            if name is not None and name != previous.place:
                raise UsageError(f"{directory} is already initialized as {previous.place!r}")
            return previous
        if name is None:
            name = re.sub(r"[^a-z0-9_-]+", "-", directory.name.lower()).strip("-_")[:64] or "place"
        ignore = data / ".gitignore"
        if not ignore.exists():
            atomic_write_bytes(ignore, b"*\n")
        atomic_write_json(data / PROJECT_FILE, {"version": 1, "place": name})
        return Project(directory, name)
