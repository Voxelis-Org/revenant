"""Real ffprobe and ffmpeg on a small synthetic clip (Requirements 3.1, 4.1, 16.4)."""

from __future__ import annotations

import subprocess
import time
from pathlib import Path

import pytest

from pipeline.errors import ToolFailure
from pipeline.tools import FfmpegDecoder, FfprobeTool

WIDTH, HEIGHT, FPS, SECONDS = 160, 120, 10, 2


@pytest.fixture
def rotated_clip(tmp_path: Path) -> Path:
    """A 2 s testsrc2 clip, 160x120 as stored, tagged with a 90° display rotation."""
    plain = tmp_path / "plain.mp4"
    clip = tmp_path / "clip.mp4"
    common = ["ffmpeg", "-v", "error", "-nostdin", "-y"]
    subprocess.run(
        [
            *common,
            "-f",
            "lavfi",
            "-i",
            f"testsrc2=size={WIDTH}x{HEIGHT}:rate={FPS}",
            "-t",
            str(SECONDS),
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(plain),
        ],
        check=True,
        timeout=60,
    )
    # -display_rotation is an input option: tag the stream while copying it, without re-encoding.
    subprocess.run(
        [*common, "-display_rotation", "90", "-i", str(plain), "-c", "copy", str(clip)], check=True, timeout=60
    )
    return clip


def counted_frames(video: Path) -> int:
    out = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-count_frames",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=nb_read_frames",
            "-of",
            "csv=p=0",
            str(video),
        ],
        capture_output=True,
        text=True,
        check=True,
        timeout=60,
    )
    return int(out.stdout.strip().split(",")[0])


@pytest.mark.needs_ffmpeg
def test_ffprobe_reports_size_and_rotation(rotated_clip: Path) -> None:
    data = FfprobeTool().probe(rotated_clip, timeout_s=60)
    stream = next(s for s in data["streams"] if s["codec_type"] == "video")
    assert (stream["width"], stream["height"]) == (WIDTH, HEIGHT)
    rotations = [d["rotation"] for d in stream.get("side_data_list", []) if "rotation" in d]
    assert rotations == [90]
    assert float(data["format"]["duration"]) == pytest.approx(SECONDS, abs=0.2)
    assert FfprobeTool().version()


@pytest.mark.needs_ffmpeg
def test_pass_one_yields_every_frame_in_stored_orientation(rotated_clip: Path) -> None:
    expected = counted_frames(rotated_clip)
    assert expected == FPS * SECONDS
    frames = list(
        FfmpegDecoder().decode(rotated_clip, width=WIDTH, height=HEIGHT, pix_fmt="gray", select=None, timeout_s=60)
    )
    assert len(frames) == expected
    assert all(f.shape == (HEIGHT, WIDTH) and f.dtype.name == "uint8" for f in frames)


@pytest.mark.needs_ffmpeg
def test_select_yields_exactly_the_selected_frames(rotated_clip: Path) -> None:
    frames = list(
        FfmpegDecoder().decode(rotated_clip, width=80, height=60, pix_fmt="rgb24", select=[3, 11], timeout_s=60)
    )
    assert len(frames) == 2
    assert all(f.shape == (60, 80, 3) for f in frames)


@pytest.mark.needs_ffmpeg
def test_select_of_150_frames_parses(tmp_path: Path) -> None:
    # Regression: a flat sum of 150 eq() terms broke ffmpeg's expression parser on a real clip.
    clip = tmp_path / "long.mp4"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-nostdin", "-y", "-f", "lavfi", "-i", "testsrc2=size=64x48:rate=30"]
        + ["-t", "10", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(clip)],
        check=True,
        timeout=60,
    )
    picks = list(range(0, 300, 2))
    frames = list(FfmpegDecoder().decode(clip, width=32, height=24, pix_fmt="gray", select=picks, timeout_s=60))
    assert len(frames) == 150


@pytest.mark.needs_ffmpeg
def test_decode_past_the_timeout_raises_timeout(rotated_clip: Path) -> None:
    # The consumer reads slowly, so ffmpeg blocks on the full pipe and is still running when
    # the watchdog fires: 20 rgb24 frames of 57.6 kB are far more than a pipe buffer holds.
    frames = FfmpegDecoder().decode(
        rotated_clip, width=WIDTH, height=HEIGHT, pix_fmt="rgb24", select=None, timeout_s=0.3
    )
    start = time.monotonic()
    with pytest.raises(ToolFailure) as info:
        for _ in frames:
            time.sleep(0.1)
    assert info.value.kind == "timeout"
    assert time.monotonic() - start < 5


# --- Task 5.4: UsageTracker and COLMAP version parsing (Requirements 5.9, 15.5) -----------


class _Real:
    simulated = False

    def version(self) -> str:
        return "real"


class _Fake:
    simulated = True

    def version(self) -> str:
        return "fake"


def test_usage_tracker_simulated_only_after_a_fake_is_called() -> None:
    from pipeline.tools import UsageTracker

    tracker = UsageTracker()
    real, fake = tracker.wrap(_Real()), tracker.wrap(_Fake())
    assert tracker.simulated is False
    assert fake.simulated is True  # attribute reads are not calls
    assert tracker.calls == []
    assert real.version() == "real"
    assert tracker.simulated is False
    assert fake.version() == "fake"
    assert tracker.simulated is True
    assert tracker.calls == [("_Real", "version", False), ("_Fake", "version", True)]


def test_usage_tracker_plain_callable_simulated_by_result() -> None:
    from pipeline.tools import UsageTracker

    def factory(points: object) -> _Fake:
        return _Fake()

    tracker = UsageTracker()
    wrapped = tracker.wrap(factory)
    assert isinstance(wrapped(None), _Fake)
    assert tracker.calls == [("factory", "__call__", True)]
    assert tracker.simulated is True


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("COLMAP 4.2.1 (Commit Unknown on 2025-01-01 without CUDA)\n\nUsage: ...", "4.2.1"),
        ("COLMAP 3.9.1 (Commit abc)\n", "3.9.1"),
        ("  something else  \nCOLMAP 4.2.1\n", "something else"),
        ("", None),
        ("\nCOLMAP 4.2.1", None),
    ],
)
def test_parse_colmap_version(text: str, expected: str | None) -> None:
    from pipeline.tools import parse_colmap_version

    assert parse_colmap_version(text) == expected


def test_colmap_cli_version_from_a_stand_in_binary(tmp_path: Path) -> None:
    from pipeline.tools import ColmapCli

    script = tmp_path / "colmap"
    script.write_text("#!/bin/sh\necho 'COLMAP 4.2.1 (Commit Unknown on 2025-11-01 without CUDA)'\necho\n")
    script.chmod(0o755)
    assert ColmapCli(str(script)).version() == "4.2.1"


def test_colmap_cli_version_is_none_when_missing(tmp_path: Path) -> None:
    from pipeline.tools import ColmapCli

    assert ColmapCli(str(tmp_path / "no-such-colmap")).version() is None
