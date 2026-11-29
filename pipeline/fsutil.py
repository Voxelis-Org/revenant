"""Atomic writes, hashing and Run_Folder guards (Requirements 2.1-2.4)."""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import secrets
import shutil
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import BinaryIO


def _temp_path(path: Path) -> Path:
    return path.with_name(f".{path.name}.tmp-{os.getpid()}-{secrets.token_hex(3)}")


def _fsync_dir(folder: Path) -> None:
    try:
        fd = os.open(folder, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


@contextmanager
def atomic_open(path: Path) -> Iterator[BinaryIO]:
    """Write `.<name>.tmp-<pid>-<hex>` in the same folder, flush, fsync, os.replace over
    `path`. On any exception the temp file is unlinked and `path` keeps its old content."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = _temp_path(path)
    f = open(temp, "xb")  # closed below on every path
    try:
        try:
            yield f
            f.flush()
            os.fsync(f.fileno())
        finally:
            f.close()
        os.replace(temp, path)
    except BaseException:
        with contextlib.suppress(FileNotFoundError):
            temp.unlink()
        raise
    _fsync_dir(path.parent)


def atomic_write_bytes(path: Path, data: bytes) -> None:
    with atomic_open(path) as f:
        f.write(data)


def atomic_write_json(path: Path, obj: object) -> None:
    """JSON with `allow_nan=False`, so NaN and infinity are refused before anything is written."""
    data = json.dumps(obj, allow_nan=False, indent=2).encode("utf-8") + b"\n"
    atomic_write_bytes(path, data)


@contextmanager
def file_lock(path: Path, *, blocking: bool = True) -> Iterator[None]:
    """An advisory lock shared by the local CLI and server. Leave the lock file in place."""
    import fcntl

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("ab") as file:
        flags = fcntl.LOCK_EX if blocking else fcntl.LOCK_EX | fcntl.LOCK_NB
        fcntl.flock(file, flags)
        yield


def sha256_file(path: Path, chunk_bytes: int = 1 << 20) -> str:
    """Lowercase hex SHA-256 of the file's bytes, read in chunks."""
    digest = hashlib.sha256()
    buf = bytearray(chunk_bytes)
    view = memoryview(buf)
    with open(path, "rb") as f:
        while n := f.readinto(buf):
            digest.update(view[:n])
    return digest.hexdigest()


def inside(root: Path, path: Path) -> Path:
    """`path` resolved (symlinks followed); ValueError if it is not `root` or below it."""
    root_resolved = Path(root).resolve()
    resolved = Path(path).resolve()
    if not resolved.is_relative_to(root_resolved):
        raise ValueError(f"{path} is outside {root}")
    return resolved


def reset_dir(root: Path, path: Path) -> None:
    """Delete `path` with everything in it and create it empty. Only below `root`, never `root` itself."""
    target = inside(root, path)
    if target == Path(root).resolve():
        raise ValueError(f"refusing to reset the root folder {root}")
    if target.is_dir():
        shutil.rmtree(target)
    elif target.exists():
        target.unlink()
    target.mkdir(parents=True)
