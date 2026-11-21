"""Probe tests (tasks 8.2-8.4; Requirements 3.1-3.5)."""

from __future__ import annotations

import math
from pathlib import Path

import pytest
from hypothesis import given
from hypothesis import strategies as st

from pipeline import probe
from pipeline.errors import StageError, ToolFailure
from pipeline.settings import ProbeSettings
from tests.fakes import FakeProbe, probe_json

_durations = st.floats(min_value=1e-3, max_value=60.0, allow_nan=False)
_sizes = st.integers(1, 10_000)
_rates = st.tuples(st.integers(1, 240_000), st.integers(1, 1001))
# Avoid exact halfway values between two multiples of 90, where rounding direction is a tie.
_angles = st.floats(-720, 720, allow_nan=False).filter(lambda a: abs((a / 90) % 1 - 0.5) > 1e-6)


def _nearest_quarter(ccw: float) -> int:
    return int(round(ccw / 90)) * 90 % 360


# Feature: commit-pipeline, Property 4: Probe parsing normalises what ffprobe reports
@given(
    duration=_durations,
    width=_sizes,
    height=_sizes,
    rate=_rates,
    avg_unknown=st.booleans(),
    rotation_kind=st.sampled_from(["side_data", "tag", "none"]),
    angle=_angles,
)
def test_parse_probe_normalises(
    duration: float,
    width: int,
    height: int,
    rate: tuple[int, int],
    avg_unknown: bool,
    rotation_kind: str,
    angle: float,
) -> None:
    num, den = rate
    data = probe_json(
        width=width,
        height=height,
        duration=repr(duration),
        avg_frame_rate="0/0" if avg_unknown else f"{num}/{den}",
        r_frame_rate=f"{num}/{den}" if avg_unknown else "1/1",
        rotation=angle if rotation_kind == "side_data" else None,
        rotate_tag=repr(angle) if rotation_kind == "tag" else None,
    )
    info = probe.parse_probe(data)
    assert info.duration_s == duration
    assert (info.width, info.height) == (width, height)
    assert info.fps == num / den
    assert info.rotation in (0, 90, 180, 270)
    if rotation_kind == "none":
        assert info.rotation == 0 and info.raw_rotation is None
    elif rotation_kind == "side_data":
        assert info.raw_rotation == angle
        assert info.rotation == _nearest_quarter(angle)
    else:
        assert info.raw_rotation == angle
        assert info.rotation == _nearest_quarter(-angle)


def test_known_rotations() -> None:
    assert probe.parse_probe(probe_json(rotation=-90)).rotation == 270
    assert probe.parse_probe(probe_json(rotation=90)).rotation == 90
    assert probe.parse_probe(probe_json(rotate_tag="90")).rotation == 270
    assert probe.parse_probe(probe_json(rotate_tag="270")).rotation == 90
    assert probe.parse_probe(probe_json(rotation=180.4)).rotation == 180
    # Side data wins over the tag.
    assert probe.parse_probe(probe_json(rotation=90, rotate_tag="90")).rotation == 90


_NEXT_ABOVE_60 = math.nextafter(60.0, math.inf)

# (field, value, valid?) for one field changed in an otherwise valid probe result.
_FIELD_CHANGES = st.one_of(
    st.tuples(st.just("duration"), _durations.map(repr), st.just(True)),
    st.tuples(st.just("duration"), st.just(repr(60.0)), st.just(True)),
    st.tuples(st.just("duration"), st.just(repr(_NEXT_ABOVE_60)), st.just(False)),
    st.tuples(st.just("duration"), st.floats(min_value=_NEXT_ABOVE_60, max_value=1e9).map(repr), st.just(False)),
    st.tuples(st.just("duration"), st.floats(max_value=0.0, allow_nan=False).map(repr), st.just(False)),
    st.tuples(st.just("duration"), st.sampled_from([None, "N/A", "nan", "inf", "-inf", "abc"]), st.just(False)),
    st.tuples(st.sampled_from(["width", "height"]), _sizes, st.just(True)),
    st.tuples(st.sampled_from(["width", "height"]), st.integers(max_value=0), st.just(False)),
    st.tuples(
        st.sampled_from(["width", "height"]),
        st.sampled_from([None, float("nan"), float("inf"), -float("inf")]),
        st.just(False),
    ),
    st.tuples(st.just("fps"), _rates.map(lambda r: f"{r[0]}/{r[1]}"), st.just(True)),
    st.tuples(st.just("fps"), st.just("0/0"), st.just(True)),  # falls back to r_frame_rate
    st.tuples(st.just("fps"), st.integers(max_value=0).map(lambda n: f"{n}/1"), st.just(False)),
    st.tuples(st.just("fps"), st.sampled_from([None, "30/0", "inf", "nan", "x/y", "N/A"]), st.just(False)),
)


def _with_change(field: str, value: object) -> dict:
    data = probe_json()
    stream = data["streams"][0]
    if field == "duration":
        if value is None:
            del data["format"]["duration"]
        else:
            data["format"]["duration"] = value
    elif field == "fps":
        if value is None:
            del stream["avg_frame_rate"]
        else:
            stream["avg_frame_rate"] = value
    elif value is None:
        del stream[field]
    else:
        stream[field] = value
    return data


# Feature: commit-pipeline, Property 5: Probe validation refuses exactly the bad values
@given(change=_FIELD_CHANGES)
def test_parse_probe_refuses_exactly_the_bad_values(change: tuple[str, object, bool]) -> None:
    field, value, valid = change
    data = _with_change(field, value)
    if valid:
        info = probe.parse_probe(data)
        if field == "duration":
            assert info.duration_s == float(value)  # type: ignore[arg-type]
        return
    with pytest.raises(StageError) as info:
        probe.parse_probe(data)
    err = info.value
    assert err.stage == "probe"
    too_long = field == "duration" and value not in (None, "N/A") and _is_long(value)
    if too_long:
        assert err.description.startswith("the clip is ") and "the limit is 60 s" in err.description
        assert err.advice == probe.ADVICE_TOO_LONG
        # The shown length is never rounded down to the limit.
        shown = err.description.removeprefix("the clip is ").split(" s long")[0]
        assert float(shown) > 60.0
    else:
        assert err.description.startswith(f"ffprobe reported no valid {field} (")
        assert err.advice == probe.ADVICE_BAD_VALUE


def _is_long(value: object) -> bool:
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return False
    return math.isfinite(number) and number > 60.0


# --- Task 8.4: probe failures ---------------------------------------------------------------


@pytest.fixture
def video(tmp_path: Path) -> Path:
    path = tmp_path / "clip.mp4"
    path.write_bytes(b"not really a video")
    return path


def test_no_video_stream(video: Path) -> None:
    data = probe_json()
    data["streams"] = [{"index": 0, "codec_type": "audio"}]
    tool = FakeProbe(data)
    with pytest.raises(StageError) as info:
        probe.probe_video(video, tool, ProbeSettings())
    assert (info.value.stage, info.value.description) == ("probe", "the file has no video stream")
    assert info.value.advice == probe.ADVICE_NO_STREAM
    with pytest.raises(StageError, match="no video stream"):
        probe.parse_probe({"streams": [], "format": {}})


def test_missing_file_is_refused_before_ffprobe(tmp_path: Path) -> None:
    tool = FakeProbe(probe_json())
    with pytest.raises(StageError) as info:
        probe.probe_video(tmp_path / "missing.mp4", tool, ProbeSettings())
    assert info.value.stage == "probe"
    assert info.value.description == "ffprobe could not read the file (the file does not exist)"
    assert info.value.advice == probe.ADVICE_UNREADABLE
    assert tool.calls == []


def test_a_folder_is_not_a_video(tmp_path: Path) -> None:
    tool = FakeProbe(probe_json())
    with pytest.raises(StageError, match="does not exist"):
        probe.probe_video(tmp_path, tool, ProbeSettings())
    assert tool.calls == []


@pytest.mark.parametrize(
    ("failure", "which"),
    [
        (ToolFailure("exit", "ffprobe", 1, 0.1), "ffprobe exited with code 1"),
        (ToolFailure("timeout", "ffprobe", None, 1200.0), "ffprobe ran past the 1200 s limit"),
    ],
)
def test_ffprobe_failures(video: Path, failure: ToolFailure, which: str) -> None:
    tool = FakeProbe(failure)
    with pytest.raises(StageError) as info:
        probe.probe_video(video, tool, ProbeSettings())
    assert info.value.stage == "probe"
    assert info.value.description == f"ffprobe could not read the file ({which})"
    assert info.value.advice == probe.ADVICE_UNREADABLE
    assert tool.calls == [("probe", (video, 1200.0))]


def test_probe_video_passes_the_settings(video: Path) -> None:
    tool = FakeProbe(probe_json(duration="30.0"))
    with pytest.raises(StageError, match="the limit is 20 s"):
        probe.probe_video(video, tool, ProbeSettings(max_duration_s=20.0, tool_timeout_s=5.0))
    assert tool.calls == [("probe", (video, 5.0))]
    info = probe.probe_video(video, FakeProbe(probe_json(duration="30.0")), ProbeSettings())
    assert info.duration_s == 30.0
