"""Probe the video with ffprobe (Requirements 3.1-3.6).

`parse_probe` is pure: it turns ffprobe's JSON into a `VideoInfo` or raises a `probe`
Stage_Error. `probe_video` checks the file, calls the injected ffprobe tool and parses.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Literal

from pipeline.errors import StageError, ToolFailure
from pipeline.settings import ProbeSettings
from pipeline.tools import ProbeTool

ADVICE_NO_STREAM = "export the clip as an ordinary phone video (H.264 or HEVC)"
ADVICE_TOO_LONG = "trim the clip or film a shorter walk"
ADVICE_UNREADABLE = "check the file path or re-export the clip as an ordinary phone video"
ADVICE_BAD_VALUE = "re-export the clip as an ordinary phone video"


@dataclass(frozen=True)
class VideoInfo:
    duration_s: float
    width: int  # as stored
    height: int  # as stored
    fps: float
    rotation: Literal[0, 90, 180, 270]  # counter-clockwise degrees to turn the frame upright
    raw_rotation: float | None  # as ffprobe reported it (side data, or the clockwise `rotate` tag)


def _bad_value(field: str, value: object) -> StageError:
    shown = "missing" if value is None else repr(value)
    return StageError("probe", f"ffprobe reported no valid {field} ({shown})", ADVICE_BAD_VALUE)


def _positive_float(field: str, value: object) -> float:
    if value is None or isinstance(value, bool):
        raise _bad_value(field, value)
    try:
        number = float(value)  # ffprobe gives durations as strings such as "10.000000"
    except (TypeError, ValueError):
        raise _bad_value(field, value) from None
    if not math.isfinite(number) or number <= 0:
        raise _bad_value(field, value)
    return number


def _positive_int(field: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int | float | str):
        raise _bad_value(field, value)
    try:
        number = float(value)
    except ValueError:
        raise _bad_value(field, value) from None
    if not math.isfinite(number) or number <= 0 or number != int(number):
        raise _bad_value(field, value)
    return int(number)


def _missing(value: object) -> bool:
    return value is None or value == "N/A"


def _rate(value: object) -> Fraction | None:
    """`"num/den"` (or a plain number) as a Fraction; None when it cannot be read."""
    if not isinstance(value, str | int | float) or isinstance(value, bool):
        return None
    text = str(value).strip()
    num, sep, den = text.partition("/")
    try:
        if not sep:
            number = float(text)
            return Fraction(number) if math.isfinite(number) else None
        n, d = int(num), int(den)
    except ValueError:
        return None
    if d == 0:
        return None
    return Fraction(n, d)


def _fps(stream: dict) -> float:
    avg = stream.get("avg_frame_rate")
    value = avg
    if isinstance(avg, str) and avg.strip() == "0/0":
        value = stream.get("r_frame_rate")
    if _missing(value):
        raise _bad_value("fps", None)
    rate = _rate(value)
    if rate is None or rate <= 0:
        raise _bad_value("fps", value)
    return float(rate)


def _rotation(stream: dict) -> tuple[Literal[0, 90, 180, 270], float | None]:
    """Side data `rotation` (counter-clockwise) when present, else `-rotate` (the tag is clockwise)."""
    raw: float | None = None
    ccw: float | None = None
    for entry in stream.get("side_data_list") or []:
        if isinstance(entry, dict) and "rotation" in entry:
            raw = _rotation_value(entry["rotation"])
            ccw = raw
            break
    if ccw is None:
        tag = (stream.get("tags") or {}).get("rotate")
        if tag is not None:
            raw = _rotation_value(tag)
            ccw = -raw
    if ccw is None:
        return 0, None
    turned = int(round(ccw / 90)) * 90 % 360
    return turned, raw  # type: ignore[return-value]


def _rotation_value(value: object) -> float:
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        raise _bad_value("rotation", value) from None
    if not math.isfinite(number):
        raise _bad_value("rotation", value)
    return number


def _seconds(value: float, limit: float) -> str:
    """A duration short enough to read, but never rounded down to the limit itself."""
    short = f"{value:.1f}"
    return short if float(short) > limit else repr(value)


def parse_probe(data: dict, max_duration_s: float = ProbeSettings.max_duration_s) -> VideoInfo:
    """ffprobe JSON to VideoInfo; raises StageError("probe", ...) (Requirements 3.1-3.3, 3.5)."""
    streams = data.get("streams") if isinstance(data, dict) else None
    video = next(
        (st for st in streams or [] if isinstance(st, dict) and st.get("codec_type") == "video"),
        None,
    )
    if video is None:
        raise StageError("probe", "the file has no video stream", ADVICE_NO_STREAM)

    duration_raw = (data.get("format") or {}).get("duration")
    if _missing(duration_raw):
        duration_raw = video.get("duration")
    duration = _positive_float("duration", None if _missing(duration_raw) else duration_raw)
    width = _positive_int("width", video.get("width"))
    height = _positive_int("height", video.get("height"))
    fps = _fps(video)

    if duration > max_duration_s:
        raise StageError(
            "probe",
            f"the clip is {_seconds(duration, max_duration_s)} s long; the limit is {max_duration_s:g} s",
            ADVICE_TOO_LONG,
        )

    rotation, raw_rotation = _rotation(video)
    return VideoInfo(
        duration_s=duration, width=width, height=height, fps=fps, rotation=rotation, raw_rotation=raw_rotation
    )


def _failure_text(failure: ToolFailure, timeout_s: float) -> str:
    if failure.kind == "timeout":
        return f"ffprobe ran past the {timeout_s:g} s limit"
    if failure.kind == "exit":
        return f"ffprobe exited with code {failure.exit_code}"
    if failure.kind == "missing":
        return "ffprobe was not found"
    return "ffprobe gave no readable output"


def probe_video(video: Path, tool: ProbeTool, s: ProbeSettings) -> VideoInfo:
    """Check that the file exists and opens, run ffprobe, parse (Requirements 3.1-3.5)."""
    video = Path(video)
    if not video.is_file():
        raise StageError("probe", "ffprobe could not read the file (the file does not exist)", ADVICE_UNREADABLE)
    try:
        with open(video, "rb") as f:
            f.read(1)
    except OSError:
        raise StageError(
            "probe", "ffprobe could not read the file (the file cannot be opened)", ADVICE_UNREADABLE
        ) from None
    try:
        data = tool.probe(video, s.tool_timeout_s)
    except ToolFailure as exc:
        raise StageError(
            "probe", f"ffprobe could not read the file ({_failure_text(exc, s.tool_timeout_s)})", ADVICE_UNREADABLE
        ) from exc
    return parse_probe(data, s.max_duration_s)


def probe_counts(info: VideoInfo) -> dict:
    """The `probe` entry of the frames Step_Report counts (Requirement 3.1)."""
    return {
        "duration_s": info.duration_s,
        "width": info.width,
        "height": info.height,
        "fps": info.fps,
        "rotation": info.rotation,
        "raw_rotation": info.raw_rotation,
    }
