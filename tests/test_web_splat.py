"""Web_Splat tests: the antimatter15 `.splat` encoding of pipeline/web_splat.py (small synthetic splats)."""

from __future__ import annotations

import struct
from pathlib import Path

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from hypothesis.extra import numpy as hnp

from pipeline.diff import ADDED, APPEARANCE, REMOVED, SAME, SH_C0, UNFILMED, sigmoid
from pipeline.splat_ply import GaussianArrays
from pipeline.web_splat import (
    ROW_BYTES,
    ROW_DTYPE,
    WebSplatSettings,
    decode_web_splat,
    diff_keep_mask,
    importance,
    select_rows,
    to_web_splat,
    write_web_splat,
)

# Quantisation bounds of the format. Colour and alpha are rounded to the nearest 1/255. A quaternion
# component is rounded to the nearest 1/128, except that q = 1 maps to 256 and is clipped to 255,
# an error of 1/128; four such errors are at most 2/128 long, and normalising afterwards at most
# doubles that (for a unit quaternion), so each component is within 4/128.
COLOUR_STEP = 0.5 / 255 + 1e-9
QUAT_BOUND = 4 / 128 + 1e-9


def _f32(lo: float, hi: float) -> st.SearchStrategy[float]:
    return st.floats(lo, hi, allow_nan=False, allow_infinity=False, width=32)


@st.composite
def splats(draw: st.DrawFn, min_size: int = 1, max_size: int = 40) -> GaussianArrays:
    """A finite SH-0 splat whose quaternions all have |w| >= 0.25 (never zero)."""
    n = draw(st.integers(min_size, max_size))
    w = draw(hnp.arrays(np.float32, (n, 1), elements=_f32(0.25, 1.0)))
    w_sign = draw(hnp.arrays(np.bool_, (n, 1)))
    xyz = draw(hnp.arrays(np.float32, (n, 3), elements=_f32(-1.0, 1.0)))
    return GaussianArrays(
        sh_degree=0,
        positions=draw(hnp.arrays(np.float32, (n, 3), elements=_f32(-1e4, 1e4))),
        normals=None,
        f_dc=draw(hnp.arrays(np.float32, (n, 3), elements=_f32(-4.0, 4.0))),
        f_rest=np.zeros((n, 3, 0), dtype=np.float32),
        opacity=draw(hnp.arrays(np.float32, (n,), elements=_f32(-12.0, 12.0))),
        scales=draw(hnp.arrays(np.float32, (n, 3), elements=_f32(-12.0, 4.0))),
        rotations=np.concatenate([np.where(w_sign, -w, w), xyz], axis=1).astype(np.float32),
        extras={},
    )


def _one(**over: np.ndarray) -> GaussianArrays:
    """A single Gaussian at the origin: grey, half opaque, unit scales, identity rotation."""
    base = {
        "positions": np.zeros((1, 3), np.float32),
        "f_dc": np.zeros((1, 3), np.float32),
        "opacity": np.zeros(1, np.float32),
        "scales": np.zeros((1, 3), np.float32),
        "rotations": np.array([[1, 0, 0, 0]], np.float32),
    }
    base.update(over)
    return GaussianArrays(0, normals=None, f_rest=np.zeros((1, 3, 0), np.float32), extras={}, **base)


def _concat(parts: list[GaussianArrays], change: list[int] | None = None) -> GaussianArrays:
    cat = lambda name: np.concatenate([getattr(p, name) for p in parts])  # noqa: E731
    extras = {} if change is None else {"change": np.array(change, np.float32)}
    return GaussianArrays(
        0, cat("positions"), None, cat("f_dc"), cat("f_rest"), cat("opacity"), cat("scales"), cat("rotations"), extras
    )


# --- the format ----------------------------------------------------------------------------------


def test_row_is_32_bytes_in_the_antimatter15_layout() -> None:
    assert ROW_BYTES == ROW_DTYPE.itemsize == 32
    scales = np.log(np.array([[0.5, 1.0, 2.0]], np.float32))
    g = _one(positions=np.array([[1.5, -2.0, 3.25]], np.float32), scales=scales)
    data = to_web_splat(g, 10).data
    assert len(data) == 32
    pos = struct.unpack("<3f", data[0:12])
    scale = struct.unpack("<3f", data[12:24])
    assert pos == (1.5, -2.0, 3.25)
    assert scale == pytest.approx((0.5, 1.0, 2.0), rel=1e-6)
    # f_dc 0 -> 0.5 -> 127.5 rounds to 128; opacity 0 -> 0.5 -> 128; identity (1, 0, 0, 0) -> 255 128 128 128.
    assert tuple(data[24:28]) == (128, 128, 128, 128)
    assert tuple(data[28:32]) == (255, 128, 128, 128)


def test_colours_clip_to_the_byte_range() -> None:
    g = _concat([_one(f_dc=np.full((1, 3), 10.0, np.float32)), _one(f_dc=np.full((1, 3), -10.0, np.float32))])
    rgba = decode_web_splat(to_web_splat(g, 10).data).rgba
    assert sorted(rgba[:, 0].tolist()) == [0, 255]


# Round trip within the quantisation of the format.
@given(g=splats())
def test_round_trip_within_quantisation(g: GaussianArrays) -> None:
    result = to_web_splat(g, len(g.positions))
    assert len(result.data) == ROW_BYTES * len(g.positions)
    assert sorted(result.rows.tolist()) == list(range(len(g.positions)))
    back = decode_web_splat(result.data)
    rows = result.rows
    np.testing.assert_array_equal(back.positions, g.positions[rows])
    np.testing.assert_array_equal(back.scales, np.exp(g.scales[rows].astype(np.float64)).astype(np.float32))
    rgb = np.clip(0.5 + SH_C0 * g.f_dc[rows].astype(np.float64), 0, 1)
    assert np.abs(back.rgba[:, :3] / 255.0 - rgb).max() <= COLOUR_STEP
    assert np.abs(back.rgba[:, 3] / 255.0 - sigmoid(g.opacity[rows])).max() <= COLOUR_STEP
    q = g.rotations[rows].astype(np.float64)
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    assert np.abs(back.rotations - q).max() <= QUAT_BOUND


# The keep mask is always honoured, whatever the budget.
@given(data=st.data(), g=splats())
def test_keep_mask_is_always_written(data: st.DataObject, g: GaussianArrays) -> None:
    n = len(g.positions)
    keep = data.draw(hnp.arrays(np.bool_, (n,)))
    budget = data.draw(st.integers(1, n + 3))
    result = to_web_splat(g, budget, keep)
    assert set(np.flatnonzero(keep).tolist()) <= set(result.rows.tolist())
    assert result.gaussians == min(n, max(budget, int(keep.sum())))
    assert result.kept == int(keep.sum())
    assert len(set(result.rows.tolist())) == result.gaussians


# Decimation keeps the most important rows and lists them by descending importance.
@given(data=st.data(), g=splats(min_size=2))
def test_decimation_picks_highest_importance(data: st.DataObject, g: GaussianArrays) -> None:
    n = len(g.positions)
    keep = data.draw(hnp.arrays(np.bool_, (n,)))
    budget = data.draw(st.integers(1, n))
    result = to_web_splat(g, budget, keep)
    score = importance(g)
    written = np.zeros(n, bool)
    written[result.rows] = True
    chosen, dropped = score[written & ~keep], score[~written & ~keep]
    if len(chosen) and len(dropped):
        assert chosen.min() >= dropped.max()
    in_file = score[result.rows]
    assert np.all(in_file[:-1] >= in_file[1:])


def test_select_rows_breaks_ties_in_row_order() -> None:
    score = np.array([1.0, 2.0, 2.0, 0.5, 2.0])
    keep = np.array([False, False, False, True, False])
    assert select_rows(score, keep, 3).tolist() == [1, 2, 3]
    assert select_rows(score, keep, 1).tolist() == [3]


def test_importance_ranks_flat_discs_above_round_fuzz_of_the_same_volume() -> None:
    disc = _one(scales=np.log(np.array([[0.04, 0.04, 0.001]], np.float32)))
    blob = _one(scales=np.log(np.array([[0.0117, 0.0117, 0.0117]], np.float32)))
    faint_disc = _one(scales=disc.scales, opacity=np.array([-6.0], np.float32))
    score = importance(_concat([blob, disc, faint_disc]))
    assert score[1] > score[0] > score[2]
    assert to_web_splat(_concat([blob, disc]), 1).rows.tolist() == [1]


# --- refusals and bad rows -----------------------------------------------------------------------


def test_empty_splat_is_refused_in_plain_words() -> None:
    g = GaussianArrays(
        0,
        np.zeros((0, 3), np.float32),
        None,
        np.zeros((0, 3), np.float32),
        np.zeros((0, 3, 0), np.float32),
        np.zeros(0, np.float32),
        np.zeros((0, 3), np.float32),
        np.zeros((0, 4), np.float32),
        {},
    )
    with pytest.raises(ValueError, match="no Gaussians to export"):
        to_web_splat(g, 10)


@pytest.mark.parametrize("budget", [0, -1, True, 2.5])
def test_bad_budget_is_refused(budget: object) -> None:
    with pytest.raises(ValueError, match="budget"):
        to_web_splat(_one(), budget)  # type: ignore[arg-type]


def test_keep_mask_of_the_wrong_shape_is_refused() -> None:
    with pytest.raises(ValueError, match="keep must be"):
        to_web_splat(_one(), 1, np.array([True, False]))
    with pytest.raises(ValueError, match="keep must be"):
        to_web_splat(_one(), 1, np.array([1]))


def test_rows_that_cannot_be_drawn_are_left_out_and_counted() -> None:
    good = _one()
    bad = [
        _one(positions=np.array([[np.nan, 0, 0]], np.float32)),
        _one(rotations=np.zeros((1, 4), np.float32)),
        _one(scales=np.array([[100.0, 0, 0]], np.float32)),  # exp overflows float32
        _one(opacity=np.array([np.inf], np.float32)),
    ]
    g = _concat([good, *bad])
    keep = np.ones(len(g.positions), bool)
    result = to_web_splat(g, 10, keep)
    assert result.rows.tolist() == [0]
    assert (result.invalid, result.kept, result.input_gaussians) == (4, 1, 5)
    assert np.isfinite(decode_web_splat(result.data).scales).all()
    with pytest.raises(ValueError, match="none of the 4 Gaussians can be drawn"):
        to_web_splat(_concat(bad), 10)


def test_decode_refuses_a_partial_row() -> None:
    with pytest.raises(ValueError, match="not a whole number of 32-byte"):
        decode_web_splat(b"\0" * 33)
    assert decode_web_splat(b"").positions.shape == (0, 3)


# --- the diff's tinted Gaussians -----------------------------------------------------------------


def test_diff_keep_mask_reads_the_change_column() -> None:
    labels = [SAME, ADDED, REMOVED, UNFILMED, SAME, APPEARANCE]
    g = _concat([_one() for _ in labels], change=labels)
    assert diff_keep_mask(g).tolist() == [False, True, True, True, False, True]
    assert diff_keep_mask(g, (REMOVED,)).tolist() == [False, False, True, False, False, False]
    assert WebSplatSettings().keep_labels == (ADDED, REMOVED, APPEARANCE, UNFILMED)


def test_diff_keep_mask_needs_the_change_column() -> None:
    with pytest.raises(ValueError, match="no 'change' column"):
        diff_keep_mask(_one())


def test_tinted_gaussians_survive_a_tight_budget() -> None:
    # Faint tinted Gaussians rank last by importance, yet stay; the budget fills with the rest.
    same = [_one(opacity=np.array([5.0], np.float32)) for _ in range(6)]
    tinted = [_one(opacity=np.array([-8.0], np.float32)) for _ in range(2)]
    g = _concat(same + tinted, change=[SAME] * 6 + [REMOVED, ADDED])
    result = to_web_splat(g, 4, diff_keep_mask(g))
    assert sorted(result.rows.tolist()) == [0, 1, 6, 7]


# --- writing -------------------------------------------------------------------------------------


def test_write_is_atomic_and_matches_the_bytes(tmp_path: Path) -> None:
    path = tmp_path / "web" / "scene.splat"
    result = write_web_splat(path, _concat([_one(), _one()]), 10)
    assert path.read_bytes() == result.data
    assert sorted(p.name for p in path.parent.iterdir()) == ["scene.splat"]
    assert result.counts() == {"input_gaussians": 2, "invalid": 0, "kept": 0, "gaussians": 2, "bytes": 64}


def test_a_refused_write_leaves_the_old_file(tmp_path: Path) -> None:
    path = tmp_path / "scene.splat"
    path.write_bytes(b"old")
    with pytest.raises(ValueError):
        write_web_splat(path, _one(), 0)
    assert path.read_bytes() == b"old"
