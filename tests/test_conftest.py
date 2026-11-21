"""The marker skip helper gives the design's skip reasons (Requirements 16.4, 16.8)."""

from __future__ import annotations

from pathlib import Path

from conftest import skip_reason


def which_from(present: set[str]):
    return lambda name: f"/usr/bin/{name}" if name in present else None


def version(v: str | None):
    return lambda: v


ALL = {"ffmpeg", "ffprobe", "colmap"}


def test_needs_ffmpeg_names_the_missing_binary() -> None:
    assert skip_reason("needs_ffmpeg", which_from(ALL), {}, version("4.2.1")) is None
    assert skip_reason("needs_ffmpeg", which_from({"ffprobe"}), {}, version(None)) == "ffmpeg not found on PATH"
    assert skip_reason("needs_ffmpeg", which_from({"ffmpeg"}), {}, version(None)) == "ffprobe not found on PATH"


def test_needs_colmap_names_the_missing_binary_and_wrong_version() -> None:
    assert skip_reason("needs_colmap", which_from(ALL), {}, version("4.2.1")) is None
    assert skip_reason("needs_colmap", which_from(set()), {}, version("4.2.1")) == "colmap not found on PATH"
    assert skip_reason("needs_colmap", which_from(ALL), {}, version("3.9.1")) == "colmap is 3.9.1, need 4.2.1"


def test_slow_needs_its_variable() -> None:
    expected = "set REVENANT_SLOW_TESTS=1 to run the 3M-Gaussian memory test"
    assert skip_reason("slow", which_from(ALL), {}, version(None)) == expected
    assert skip_reason("slow", which_from(ALL), {"REVENANT_SLOW_TESTS": "true"}, version(None)) == expected
    assert skip_reason("slow", which_from(ALL), {"REVENANT_SLOW_TESTS": "1"}, version(None)) is None


def test_desk_video_needs_an_existing_regular_file(tmp_path: Path) -> None:
    video = tmp_path / "desk.mov"
    video.write_bytes(b"x")
    assert skip_reason("desk_video", which_from(ALL), {}, version(None)) == "REVENANT_DESK_VIDEO is unset"
    env = {"REVENANT_DESK_VIDEO": str(tmp_path)}
    assert skip_reason("desk_video", which_from(ALL), env, version(None)) == (
        f"REVENANT_DESK_VIDEO is not a regular file: {tmp_path}"
    )
    assert skip_reason("desk_video", which_from(ALL), {"REVENANT_DESK_VIDEO": str(video)}, version(None)) is None


def test_unmarked_tests_are_not_skipped() -> None:
    assert skip_reason("other", which_from(set()), {}, version(None)) is None
