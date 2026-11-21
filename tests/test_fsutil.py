"""Tests for pipeline/fsutil.py (tasks 3.2 and 3.3; Requirements 2.1-2.4)."""

from __future__ import annotations

import hashlib
import os
import tempfile
from pathlib import Path

import pytest
from hypothesis import given
from hypothesis import strategies as st

from pipeline import fsutil


class _Boom(Exception):
    pass


def _write_failing(path: Path, data: bytes, k: int) -> None:
    """Write `data` through atomic_open, failing after k bytes have been written."""
    with fsutil.atomic_open(path) as f:
        f.write(data[:k])
        raise _Boom


# Feature: commit-pipeline, Property 3: Atomic writes leave old content or nothing
@given(
    old=st.none() | st.binary(max_size=64),
    new=st.binary(max_size=64),
    k=st.integers(min_value=0, max_value=64),
)
def test_atomic_write_failure_leaves_old_content_or_nothing(old: bytes | None, new: bytes, k: int) -> None:
    with tempfile.TemporaryDirectory() as d:
        folder = Path(d)
        target = folder / "file.bin"
        if old is not None:
            target.write_bytes(old)
        with pytest.raises(_Boom):
            _write_failing(target, new, min(k, len(new)))
        if old is None:
            assert not target.exists()
        else:
            assert target.read_bytes() == old
        assert sorted(p.name for p in folder.iterdir()) == ([] if old is None else ["file.bin"])


@given(old=st.none() | st.binary(max_size=64), new=st.binary(max_size=64))
def test_atomic_write_success_replaces(old: bytes | None, new: bytes) -> None:
    with tempfile.TemporaryDirectory() as d:
        target = Path(d) / "file.bin"
        if old is not None:
            target.write_bytes(old)
        fsutil.atomic_write_bytes(target, new)
        assert target.read_bytes() == new
        assert [p.name for p in Path(d).iterdir()] == ["file.bin"]


def test_atomic_write_json_refuses_nan_and_writes_nothing(tmp_path: Path) -> None:
    target = tmp_path / "r.json"
    with pytest.raises(ValueError):
        fsutil.atomic_write_json(target, {"x": float("nan")})
    assert list(tmp_path.iterdir()) == []
    fsutil.atomic_write_json(target, {"x": 1})
    assert target.read_text().endswith("\n")


def test_temp_name_format(tmp_path: Path) -> None:
    seen: list[str] = []
    target = tmp_path / "a.bin"
    with fsutil.atomic_open(target) as f:
        seen = [p.name for p in tmp_path.iterdir()]
        f.write(b"x")
    assert len(seen) == 1
    prefix = f".a.bin.tmp-{os.getpid()}-"
    assert seen[0].startswith(prefix) and len(seen[0]) == len(prefix) + 6


def test_sha256_file_matches_hashlib(tmp_path: Path) -> None:
    data = os.urandom(3000)
    p = tmp_path / "f"
    p.write_bytes(data)
    assert fsutil.sha256_file(p, chunk_bytes=7) == hashlib.sha256(data).hexdigest()
    empty = tmp_path / "e"
    empty.write_bytes(b"")
    assert fsutil.sha256_file(empty) == hashlib.sha256(b"").hexdigest()


def test_inside_accepts_root_and_below(tmp_path: Path) -> None:
    root = tmp_path / "root"
    (root / "a").mkdir(parents=True)
    assert fsutil.inside(root, root) == root.resolve()
    assert fsutil.inside(root, root / "a" / "b") == (root / "a" / "b").resolve()


def test_inside_refuses_outside_dotdot_and_symlinks(tmp_path: Path) -> None:
    root = tmp_path / "root"
    root.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (root / "link").symlink_to(outside, target_is_directory=True)
    for bad in (outside, root / ".." / "outside", root / "link", root / "link" / "x", Path("/")):
        with pytest.raises(ValueError):
            fsutil.inside(root, bad)


def test_reset_dir(tmp_path: Path) -> None:
    root = tmp_path / "root"
    sub = root / "sub"
    (sub / "deep").mkdir(parents=True)
    (sub / "deep" / "f").write_bytes(b"x")
    fsutil.reset_dir(root, sub)
    assert sub.is_dir() and list(sub.iterdir()) == []
    fsutil.reset_dir(root, root / "new" / "x")
    assert (root / "new" / "x").is_dir()
    stray = root / "file"
    stray.write_bytes(b"x")
    fsutil.reset_dir(root, stray)
    assert stray.is_dir()


def test_reset_dir_refuses_root_outside_and_symlinks(tmp_path: Path) -> None:
    root = tmp_path / "root"
    root.mkdir()
    (root / "keep").write_bytes(b"k")
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "precious").write_bytes(b"p")
    (root / "link").symlink_to(outside, target_is_directory=True)
    for bad in (root, outside, root / ".." / "outside", root / "link"):
        with pytest.raises(ValueError):
            fsutil.reset_dir(root, bad)
    assert (outside / "precious").read_bytes() == b"p"
    assert (root / "keep").read_bytes() == b"k"
