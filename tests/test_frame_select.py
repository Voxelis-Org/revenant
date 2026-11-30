"""Tests for pipeline/frame_select.py (Requirements 4.1-4.11)."""

from __future__ import annotations

import math
import re
from pathlib import Path

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from hypothesis.extra import numpy as hnp

from pipeline.errors import StageError
from pipeline.frame_select import (
    equalize,
    frame_name,
    frames_counts,
    laplacian_variance,
    saved_request,
    saved_size,
    select_and_save,
    select_frames,
    upright,
    upright_size,
    window_count,
)
from pipeline.paths import RunPaths, run_paths
from pipeline.probe import VideoInfo
from pipeline.settings import FrameSettings
from tests.fakes import DecodeFailure, FakeDecoder

# --- Property 6 ------------------------------------------------------------------------------


def reference_selection(scores: list[float], duration_s: float, cap: int) -> list[int]:
    """Brute force: one pick per non-empty Window [floor(kN/W), floor((k+1)N/W)),
    the lowest index of the highest score, written with plain Python ints."""
    n = len(scores)
    w = min(cap, math.floor(duration_s * 4))
    picks: list[int] = []
    for k in range(w):
        lo = (k * n) // w
        hi = ((k + 1) * n) // w
        best = None
        for i in range(lo, hi):
            if best is None or scores[i] > scores[best]:
                best = i
        if best is not None:
            picks.append(best)
    return picks


def window_of(index: int, n: int, w: int) -> int:
    """The Window k with floor(kN/W) <= index < floor((k+1)N/W)."""
    return next(k for k in range(w) if (k * n) // w <= index < ((k + 1) * n) // w)


# Feature: commit-pipeline, Property 6: Frame selection is one argmax per non-empty Window
@given(
    scores=st.integers(0, 4000).flatmap(lambda n: hnp.arrays(np.int64, n, elements=st.integers(0, 5))),
    duration_s=st.floats(0, 60),
    cap=st.integers(1, 300),
)
def test_selection_is_one_argmax_per_non_empty_window(scores: np.ndarray, duration_s: float, cap: int) -> None:
    as_float = [float(v) for v in scores.tolist()]
    windows = window_count(duration_s, cap, 4)
    picks = select_frames(np.asarray(as_float, dtype=np.float64), windows).tolist()

    assert picks == reference_selection(as_float, duration_s, cap)
    assert len(picks) <= cap
    in_window = [window_of(i, len(scores), windows) for i in picks]
    assert len(set(in_window)) == len(in_window)
    assert all(a < b for a, b in zip(picks, picks[1:], strict=False))


# --- Property 7 (task 9.3) --------------------------------------------------------------------

_grey_frames = st.tuples(st.integers(3, 24), st.integers(3, 24)).flatmap(
    lambda hw: hnp.arrays(np.uint8, hw, elements=st.integers(0, 255))
)


# Feature: commit-pipeline, Property 7: Blur_Score ignores quarter turns and is zero for flat frames
@given(g=_grey_frames, value=st.integers(0, 255))
def test_blur_score_ignores_quarter_turns(g: np.ndarray, value: int) -> None:
    score = laplacian_variance(g)
    assert score >= 0.0
    for k in (1, 2, 3):
        # Same Laplacian values in a different order; the sums may round differently.
        assert laplacian_variance(np.rot90(g, k)) == pytest.approx(score, rel=1e-12, abs=1e-9)
    assert laplacian_variance(np.full(g.shape, value, dtype=np.uint8)) == 0.0


def test_blur_score_small_frames_and_known_value() -> None:
    assert laplacian_variance(np.zeros((2, 9), dtype=np.uint8)) == 0.0
    g = np.zeros((3, 3), dtype=np.uint8)
    g[1, 1] = 10
    assert laplacian_variance(g) == 0.0  # one valid pixel: variance of one value
    g = np.zeros((3, 4), dtype=np.uint8)
    g[1, 1] = 10  # valid Laplacian values -40 and 10
    assert laplacian_variance(g) == pytest.approx(625.0)


# --- Property 8 (task 9.4) --------------------------------------------------------------------


def _info(width: int, height: int, rotation: int, duration_s: float = 10.0) -> VideoInfo:
    return VideoInfo(duration_s=duration_s, width=width, height=height, fps=30.0, rotation=rotation, raw_rotation=None)


# Feature: commit-pipeline, Property 8: Saved frames are upright, capped at 1600 px and never enlarged
@given(w=st.integers(1, 8192), h=st.integers(1, 8192), rotation=st.sampled_from([0, 90, 180, 270]))
def test_saved_size_is_upright_capped_and_never_enlarged(w: int, h: int, rotation: int) -> None:
    info = _info(w, h, rotation)
    wu, hu = (w, h) if rotation in (0, 180) else (h, w)
    assert upright_size(info) == (wu, hu)
    sw, sh = saved_size(info, 1600)
    if max(wu, hu) <= 1600:
        assert (sw, sh) == (wu, hu)
    else:
        assert max(sw, sh) == 1600
        assert sw <= wu and sh <= hu
        if wu >= hu:
            assert sw == 1600 and abs(sh - hu * 1600 / wu) <= 1
        else:
            assert sh == 1600 and abs(sw - wu * 1600 / hu) <= 1
    # Pass 2 asks for the same size in stored orientation.
    assert saved_request(info, 1600) == ((sw, sh) if rotation in (0, 180) else (sh, sw))


@given(
    shape=st.tuples(st.integers(1, 6), st.integers(1, 6)),
    channels=st.sampled_from([None, 3]),
    rotation=st.sampled_from([0, 90, 180, 270]),
)
def test_upright_shape_and_top_left_corner(shape: tuple[int, int], channels: int | None, rotation: int) -> None:
    h, w = shape
    full = (h, w) if channels is None else (h, w, channels)
    frame = np.arange(int(np.prod(full)), dtype=np.int64).reshape(full)
    out = upright(frame, rotation)
    up_h, up_w = (h, w) if rotation in (0, 180) else (w, h)
    assert out.shape[:2] == (up_h, up_w)
    # A counter-clockwise turn moves the stored top-left corner: 90 -> bottom-left,
    # 180 -> bottom-right, 270 -> top-right.
    corner = {0: (0, 0), 90: (up_h - 1, 0), 180: (up_h - 1, up_w - 1), 270: (0, up_w - 1)}[rotation]
    np.testing.assert_array_equal(out[corner], frame[0, 0])


# --- Property 9 (task 9.5) --------------------------------------------------------------------


# Feature: commit-pipeline, Property 9: Equalisation keeps size and pixel order
@given(g=st.tuples(st.integers(0, 16), st.integers(0, 16)).flatmap(lambda hw: hnp.arrays(np.uint8, hw)))
def test_equalisation_keeps_size_and_pixel_order(g: np.ndarray) -> None:
    e = equalize(g)
    assert e.shape == g.shape and e.dtype == np.uint8
    flat_g, flat_e = g.ravel().astype(np.int64), e.ravel().astype(np.int64)
    order = np.argsort(flat_g, kind="stable")
    assert np.all(np.diff(flat_e[order]) >= 0)
    # Equal inputs give equal outputs.
    for v in np.unique(flat_g):
        assert len(np.unique(flat_e[flat_g == v])) == 1


# --- select_and_save (task 9.7) ---------------------------------------------------------------

SMALL = FrameSettings(scoring_width=32, windows_per_second=4)  # the window maths at the earlier rate


def _paths(tmp_path: Path) -> RunPaths:
    paths = run_paths(tmp_path / "outputs", "c")
    paths.root.mkdir(parents=True)
    return paths


def _video(tmp_path: Path) -> Path:
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"fake")
    return video


def _listing(folder: Path) -> list[str]:
    return sorted(p.name for p in folder.iterdir()) if folder.exists() else []


@pytest.mark.parametrize(("windows", "ok"), [(19, False), (20, True)])
def test_minimum_of_twenty_selected_frames(tmp_path: Path, windows: int, ok: bool) -> None:
    paths = _paths(tmp_path)
    info = _info(32, 24, 0, duration_s=windows / 4)
    decoder = FakeDecoder(n_frames=40)
    if ok:
        sel = select_and_save(_video(tmp_path), info, paths, decoder, SMALL)
        assert len(sel.indices) == 20 and sel.windows == 20
        assert _listing(paths.frames) == list(sel.names)
        return
    with pytest.raises(StageError) as err:
        select_and_save(_video(tmp_path), info, paths, decoder, SMALL)
    assert err.value.stage == "frames"
    assert err.value.description == "only 19 frames were selected; at least 20 are needed"
    assert err.value.advice == "film a longer, slower walk"
    assert _listing(paths.frames) == _listing(paths.match) == []
    assert [c[1]["select"] for c in decoder.calls if c[0] == "decode"] == [None]  # no pass 2


@pytest.mark.parametrize(
    ("fail", "which"),
    [
        (DecodeFailure("exit", after=3, on="scoring"), "ffmpeg exited with code 1"),
        (DecodeFailure("timeout", after=3, on="scoring"), "ffmpeg ran past the 1200 s limit"),
        (DecodeFailure("zero", on="scoring"), "ffmpeg gave zero frames"),
        (DecodeFailure("exit", after=5, on="select"), "ffmpeg exited with code 1"),
        (DecodeFailure("timeout", after=5, on="select"), "ffmpeg ran past the 1200 s limit"),
        (DecodeFailure("zero", on="select"), "ffmpeg gave zero frames"),
    ],
)
def test_decode_failures_leave_no_frame(tmp_path: Path, fail: DecodeFailure, which: str) -> None:
    paths = _paths(tmp_path)
    paths.frames.mkdir()
    (paths.frames / "stale.jpg").write_bytes(b"old")
    with pytest.raises(StageError) as err:
        select_and_save(_video(tmp_path), _info(32, 24, 0), paths, FakeDecoder(n_frames=60, fail=fail), SMALL)
    assert err.value.stage == "frames"
    assert err.value.description == f"decoding failed: {which}"
    assert err.value.advice == "re-export the video from the phone as a standard video file and try again"
    assert _listing(paths.frames) == _listing(paths.match) == []


class _ShortSecondPass(FakeDecoder):
    """Pass 2 yields only some of the selected frames, without an error."""

    def decode(self, video: Path, *, select: object = None, **kw: object):  # type: ignore[override]
        if select is not None:
            select = list(select)[:-3]  # type: ignore[call-overload]
        return super().decode(video, select=select, **kw)  # type: ignore[arg-type]


def test_second_pass_count_mismatch(tmp_path: Path) -> None:
    paths = _paths(tmp_path)
    with pytest.raises(StageError) as err:
        select_and_save(_video(tmp_path), _info(32, 24, 0), paths, _ShortSecondPass(n_frames=60), SMALL)
    assert err.value.stage == "frames"
    assert err.value.description == "decoding gave 37 of 40 selected frames"
    assert _listing(paths.frames) == _listing(paths.match) == []


def test_saved_names_sizes_and_grey_copies(tmp_path: Path) -> None:
    from PIL import Image

    paths = _paths(tmp_path)
    sel = select_and_save(_video(tmp_path), _info(32, 24, 0, duration_s=5.0), paths, FakeDecoder(n_frames=60), SMALL)
    assert sel.decoded == 60 and sel.windows == 20
    assert all(re.fullmatch(r"\d{6}\.jpg", n) for n in sel.names)
    assert sel.names == tuple(f"{i:06d}.jpg" for i in sel.indices)
    assert _listing(paths.frames) == _listing(paths.match) == list(sel.names)
    for name in sel.names:
        with Image.open(paths.frames / name) as rgb, Image.open(paths.match / name) as grey:
            assert rgb.size == grey.size == (32, 24)
            assert rgb.mode == "RGB" and grey.mode == "L"
    assert frame_name(7) == "000007.jpg" and frame_name(123456) == "123456.jpg"
    counts = frames_counts(_info(32, 24, 0, duration_s=5.0), sel)
    assert counts["decoded"] == 60 and counts["selected"] == 20 and counts["saved_size"] == [32, 24]


def test_rotation_90_swaps_width_and_height(tmp_path: Path) -> None:
    from PIL import Image

    paths = _paths(tmp_path)
    decoder = FakeDecoder(n_frames=40)
    sel = select_and_save(_video(tmp_path), _info(32, 24, 90, duration_s=5.0), paths, decoder, SMALL)
    assert sel.saved_size == (24, 32)
    for name in sel.names:
        with Image.open(paths.frames / name) as rgb, Image.open(paths.match / name) as grey:
            assert rgb.size == grey.size == (24, 32)
    decodes = [c[1] for c in decoder.calls if c[0] == "decode"]
    # Both passes ask for the stored orientation: scoring 32 px wide upright -> stored (43, 32).
    assert (decodes[0]["width"], decodes[0]["height"]) == (43, 32)
    assert (decodes[1]["width"], decodes[1]["height"]) == (32, 24)


@pytest.mark.parametrize(("duration_s", "windows"), [(5.0, 75), (9.4, 141), (12.0, 150), (60.0, 150), (300.0, 150)])
def test_default_windows_spread_short_clips_and_cap_long_ones(duration_s: float, windows: int) -> None:
    # A 9.4 s clip gave 37 windows at 4 per second (furnished room, 2026-12-01); now 141.
    d = FrameSettings()
    assert window_count(duration_s, d.frame_cap, d.windows_per_second) == windows
