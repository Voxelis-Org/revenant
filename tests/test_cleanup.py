"""Cleaner tests (Requirements 13.1-13.17)."""

from __future__ import annotations

import dataclasses
import hashlib
import math
import tempfile
from collections.abc import Iterable, Iterator
from pathlib import Path
from unittest import mock

import numpy as np
import pytest
from hypothesis import event, given
from hypothesis import strategies as st

from pipeline import cleanup
from pipeline.colmap_io import Cameras, write_model
from pipeline.errors import StageError
from pipeline.settings import CleanSettings
from pipeline.splat_ply import GaussianArrays, iter_rows, read_layout, read_splat, standard_names, write_splat
from pipeline.tools import scipy_kdtree
from tests.fakes import RecordingKDTree, grid_splat, synthetic_model
from tests.strategies import messy_splats

CHUNKS = st.one_of(st.integers(1, 16), st.integers(1, 262_144))


def test_capture_filter_checks_each_training_camera_and_preserves_order(tmp_path: Path) -> None:
    trained, out, scene = tmp_path / "trained.ply", tmp_path / "clean.ply", tmp_path / "scene"
    model = synthetic_model(["a.jpg", "b.jpg"], 64, 48, model_id=1)
    model = dataclasses.replace(
        model,
        cameras=Cameras(
            ids=np.array([1, 2], dtype=np.uint32),
            model_ids=np.array([1, 1], dtype=np.int32),
            widths=np.array([64, 64], dtype=np.uint64),
            heights=np.array([48, 48], dtype=np.uint64),
            params=[np.array([32.0, 24, 32, 24]), np.array([64.0, 24, 32, 24])],
        ),
        rigs=None,
        frames=None,
    )
    model.images.camera_ids[1] = 2
    model.images.tvec[1, 0] = -1
    write_model(scene / "sparse" / "0", model)

    splat = grid_splat(n_side=3)
    splat.positions[:7] = [[-1, 0, 4], [3, 0, 4], [-2, 0, 4], [0, 0, 0], [0, 0, -4], [0, 4, 4], [0, -4, 4]]
    splat.opacity[4] = -20  # the earlier faint rule takes precedence over outside_capture
    write_splat(trained, splat)
    settings = CleanSettings(chunk=3, isolation_factor=1e6)
    counts = cleanup.clean_splat(trained, out, settings, scipy_kdtree, scene_dir=scene)
    assert (counts.input, counts.kept, counts.faint, counts.isolated, counts.outside_capture) == (27, 22, 1, 0, 4)
    expected = splat.positions[[0, 6, *range(7, 27)]]
    np.testing.assert_array_equal(read_splat(out).positions, expected)

    first = out.read_bytes()
    large_chunk = dataclasses.replace(settings, chunk=27)
    assert cleanup.clean_splat(trained, out, large_chunk, scipy_kdtree, scene_dir=scene) == counts
    assert out.read_bytes() == first
    with pytest.raises(StageError, match="cleanup would remove"):
        cleanup.clean_splat(
            trained, out, dataclasses.replace(settings, max_removed_share=0.1), scipy_kdtree, scene_dir=scene
        )
    assert out.read_bytes() == first


def _run(trained: Path, out: Path, chunk: int, factory) -> tuple[str, object]:
    """('ok', counts) or ('error', description) of one clean_splat call."""
    try:
        return "ok", cleanup.clean_splat(trained, out, CleanSettings(chunk=chunk), factory)
    except StageError as exc:
        assert exc.stage == "clean"
        return "error", exc.description


# Feature: commit-pipeline, Property 32: Cleanup output does not depend on the chunk size
@given(g=messy_splats(), chunk=CHUNKS)
def test_output_does_not_depend_on_chunk_size(g: GaussianArrays, chunk: int) -> None:
    n = len(g.positions)
    with tempfile.TemporaryDirectory() as tmp:
        trained, ref, out = Path(tmp) / "trained.ply", Path(tmp) / "ref.ply", Path(tmp) / "clean.ply"
        write_splat(trained, g)
        before = hashlib.sha256(trained.read_bytes()).hexdigest()

        ref_result = _run(trained, ref, n, RecordingKDTree.factory([]))

        read_sizes: list[int] = []
        written_sizes: list[int] = []
        trees: list[RecordingKDTree] = []
        real_iter_rows, real_write_rows = cleanup.iter_rows, cleanup.write_rows

        def reading(path, layout, size) -> Iterator[tuple[int, np.ndarray]]:
            for start, rows in real_iter_rows(path, layout, size):
                read_sizes.append(len(rows))
                yield start, rows

        def writing(path, names, count, chunks: Iterable[np.ndarray]) -> None:
            def recorded() -> Iterator[np.ndarray]:
                for rows in chunks:
                    written_sizes.append(len(rows))
                    yield rows

            real_write_rows(path, names, count, recorded())

        with mock.patch.object(cleanup, "iter_rows", reading), mock.patch.object(cleanup, "write_rows", writing):
            result = _run(trained, out, chunk, RecordingKDTree.factory(trees))

        assert result == ref_result
        if result[0] == "ok":
            assert out.read_bytes() == ref.read_bytes()
            assert written_sizes and max(written_sizes) <= chunk
        else:
            assert not out.exists() and not ref.exists()
            assert not written_sizes
        assert read_sizes and max(read_sizes) <= chunk
        queries = [rows for tree in trees for _, rows in tree.calls]
        assert all(rows <= chunk for rows in queries)
        assert hashlib.sha256(trained.read_bytes()).hexdigest() == before


# --- Property 30 (task 15.3): an O(n^2) reference ------------------------------------------------


def _rows_of(path: Path) -> tuple[tuple[str, ...], np.ndarray]:
    layout = read_layout(path)
    rows = np.empty((layout.vertex_count, len(layout.names)), dtype=np.float32)
    for start, chunk in iter_rows(path, layout, max(1, layout.vertex_count)):
        rows[start : start + len(chunk)] = chunk
    return layout.names, rows


def reference_clean(names: tuple[str, ...], rows: np.ndarray, s: CleanSettings) -> tuple[str, object]:
    """('ok', (keep mask, nonfinite, faint, isolated)) or ('error', reason), from the rules
    with all pairwise distances and a dict of Cells."""
    n = len(rows)
    finite = np.isfinite(rows).all(axis=1)
    idx = np.flatnonzero(finite)
    if len(idx) < s.neighbours + 1:
        return "error", "finite"
    pos = rows[idx][:, [names.index(a) for a in ("x", "y", "z")]].astype(np.float64)
    logit = rows[idx, names.index("opacity")].astype(np.float64)
    alpha = np.array([1 / (1 + math.exp(-v)) if v >= 0 else math.exp(v) / (1 + math.exp(v)) for v in logit])
    dist = np.sqrt(((pos[:, None, :] - pos[None, :, :]) ** 2).sum(axis=2))
    nearest = np.sort(dist, axis=1)[:, : s.neighbours + 1]
    mean_d = nearest.sum(axis=1) / s.neighbours
    med = float(np.median(mean_d))
    isolated = mean_d > s.isolation_factor * med
    faint = alpha < s.opacity_cut
    edge = s.cell_edge_factor * med
    cells: dict[tuple, list[int]] = {}
    for i, p in enumerate(pos):
        key = tuple(math.floor(v / edge) for v in p) if edge > 0 else tuple(float(v) + 0.0 for v in p)
        cells.setdefault(key, []).append(i)
    guarded = np.zeros(len(idx), dtype=bool)
    for members in cells.values():
        paint = sum(alpha[i] for i in members)
        faint_paint = sum(alpha[i] for i in members if faint[i])
        if len(members) >= s.guard_min_count and faint_paint > s.guard_share * paint:
            for i in members:
                guarded[i] = faint[i]
    r2 = faint & ~guarded
    r3 = ~r2 & isolated
    keep = np.zeros(n, dtype=bool)
    keep[idx] = ~(r2 | r3)
    nonfinite = n - len(idx)
    if (nonfinite + int(r2.sum()) + int(r3.sum())) / n > s.max_removed_share:
        return "error", "share"
    guard_kept = int((faint & guarded & ~isolated).sum())
    return "ok", (keep, nonfinite, int(r2.sum()), int(r3.sum()), guard_kept)


# Feature: commit-pipeline, Property 30: Cleanup matches the brute-force rules
@given(g=messy_splats(max_n=200))
def test_cleanup_matches_the_brute_force_rules(g: GaussianArrays) -> None:
    s = CleanSettings()
    with tempfile.TemporaryDirectory() as tmp:
        trained, out = Path(tmp) / "trained.ply", Path(tmp) / "clean.ply"
        write_splat(trained, g)
        names, rows = _rows_of(trained)
        expected = reference_clean(names, rows, s)
        event(f"outcome: {expected[0] if expected[0] == 'error' else 'ok'}")
        if expected[0] == "error":
            with pytest.raises(StageError) as info:
                cleanup.clean_splat(trained, out, s, scipy_kdtree)
            word = "finite values" if expected[1] == "finite" else "the limit is 70 %"
            assert word in info.value.description
            assert not out.exists()
            return
        keep, nonfinite, faint, isolated, guard_kept = expected[1]
        counts = cleanup.clean_splat(trained, out, s, scipy_kdtree)
        assert (counts.nonfinite, counts.faint, counts.isolated) == (nonfinite, faint, isolated)
        assert counts.guard_kept == guard_kept
        event(f"guard kept some: {guard_kept > 0}")
        assert counts.input == len(rows) == counts.kept + counts.nonfinite + counts.faint + counts.isolated
        assert counts.kept == int(keep.sum())
        out_names, out_rows = _rows_of(out)
        assert out_names == names
        assert np.array_equal(out_rows.view(np.uint32), rows[keep].view(np.uint32))


# --- Property 31 (task 15.4) ------------------------------------------------------------------

_GRID = 2**20


@st.composite
def grid_splats(draw: st.DrawFn) -> GaussianArrays:
    """9-60 Gaussians on an integer grid within +-2^20, none below the opacity cut, with an
    `ident` extra holding the row index."""
    n = draw(st.integers(9, 60))
    centre = np.array(draw(st.tuples(*[st.integers(-(2**19), 2**19)] * 3)), dtype=np.int64)
    rng = np.random.default_rng(draw(st.integers(0, 2**32 - 1)))
    pos = centre + rng.integers(-20, 21, (n, 3))
    far = rng.random(n) < draw(st.floats(0, 0.2))
    pos[far] = rng.integers(-_GRID, _GRID + 1, (int(far.sum()), 3))
    pos = np.clip(pos, -_GRID, _GRID)
    rot = np.zeros((n, 4), dtype=np.float32)
    rot[:, 0] = 1
    return GaussianArrays(
        sh_degree=0,
        positions=pos.astype(np.float32),
        normals=None,
        f_dc=np.zeros((n, 3), dtype=np.float32),
        f_rest=np.zeros((n, 3, 0), dtype=np.float32),
        opacity=rng.uniform(-5.0, 6.0, n).astype(np.float32),
        scales=np.zeros((n, 3), dtype=np.float32),
        rotations=rot,
        extras={"ident": np.arange(n, dtype=np.float32)},
    )


def _kept_idents(g: GaussianArrays, folder: Path, name: str) -> tuple[str, object]:
    trained, out = folder / f"{name}-trained.ply", folder / f"{name}-clean.ply"
    write_splat(trained, g)
    try:
        cleanup.clean_splat(trained, out, CleanSettings(), scipy_kdtree)
    except StageError as exc:
        return "error", exc.description
    names, rows = _rows_of(out)
    return "ok", sorted(rows[:, names.index("ident")].astype(int).tolist())


# Feature: commit-pipeline, Property 31: Cleanup does not depend on where the scene sits
@given(g=grid_splats(), shift=st.tuples(*[st.integers(-_GRID, _GRID)] * 3))
def test_cleanup_does_not_depend_on_where_the_scene_sits(g: GaussianArrays, shift: tuple[int, int, int]) -> None:
    moved = dataclasses.replace(g, positions=(g.positions.astype(np.int64) + np.array(shift)).astype(np.float32))
    assert np.array_equal(moved.positions.astype(np.int64) - np.array(shift), g.positions.astype(np.int64))
    with tempfile.TemporaryDirectory() as tmp:
        assert _kept_idents(g, Path(tmp), "a") == _kept_idents(moved, Path(tmp), "b")


# --- Boundaries (task 15.6) -------------------------------------------------------------------


def _plane9() -> GaussianArrays:
    """9 opaque Gaussians on a 3x3 grid: none faint, none isolated."""
    g = grid_splat(n_side=3, sh_degree=0)
    keep = np.arange(9)
    return _subset(g, keep)


def _subset(g: GaussianArrays, rows: np.ndarray) -> GaussianArrays:
    return dataclasses.replace(
        g,
        positions=g.positions[rows].copy(),
        f_dc=g.f_dc[rows].copy(),
        f_rest=g.f_rest[rows].copy(),
        opacity=np.full(len(rows), 3.0, dtype=np.float32),
        scales=g.scales[rows].copy(),
        rotations=g.rotations[rows].copy(),
    )


def _with_nonfinite(g: GaussianArrays, extra: int) -> GaussianArrays:
    rows = np.r_[np.arange(len(g.positions)), np.zeros(extra, dtype=np.int64)]
    out = _subset(g, rows)
    out.positions[len(g.positions) :, 0] = np.nan
    return out


def _clean_fails(trained: Path, out: Path, s: CleanSettings) -> StageError:
    before = trained.read_bytes() if trained.exists() else None
    with pytest.raises(StageError) as info:
        cleanup.clean_splat(trained, out, s, scipy_kdtree)
    assert info.value.stage == "clean"
    assert not out.exists()
    assert (trained.read_bytes() if trained.exists() else None) == before
    return info.value


def test_removed_share_exactly_70_percent_passes(tmp_path: Path) -> None:
    trained, out = tmp_path / "trained.ply", tmp_path / "clean.ply"
    write_splat(trained, _with_nonfinite(_plane9(), 21))  # 21 of 30 removed
    before = trained.read_bytes()
    counts = cleanup.clean_splat(trained, out, CleanSettings(), scipy_kdtree)
    assert (counts.input, counts.nonfinite, counts.kept) == (30, 21, 9)
    assert counts.removed_share == 0.7
    assert trained.read_bytes() == before


def test_removed_share_just_above_70_percent_fails(tmp_path: Path) -> None:
    trained, out = tmp_path / "trained.ply", tmp_path / "clean.ply"
    write_splat(trained, _with_nonfinite(_plane9(), 22))  # 22 of 31 removed
    err = _clean_fails(trained, out, CleanSettings())
    assert err.description == "cleanup would remove 70.97 % of the Gaussians; the limit is 70 %"


@pytest.mark.parametrize(("finite", "ok"), [(8, False), (9, True)])
def test_eight_and_nine_finite_gaussians(tmp_path: Path, finite: int, ok: bool) -> None:
    trained, out = tmp_path / "trained.ply", tmp_path / "clean.ply"
    g = _plane9()
    write_splat(trained, _with_nonfinite(_subset(g, np.arange(finite)), 1))
    if ok:
        assert cleanup.clean_splat(trained, out, CleanSettings(), scipy_kdtree).kept == 9
    else:
        err = _clean_fails(trained, out, CleanSettings())
        assert err.description == "only 8 Gaussians have finite values"


def test_cap_and_cap_plus_one(tmp_path: Path) -> None:
    trained, out = tmp_path / "trained.ply", tmp_path / "clean.ply"
    write_splat(trained, _plane9())
    assert cleanup.clean_splat(trained, out, CleanSettings(gaussian_cap=9), scipy_kdtree).kept == 9
    out.unlink()
    err = _clean_fails(trained, out, CleanSettings(gaussian_cap=8))
    assert err.description == "the trained splat has 9 Gaussians; the cap is 8"


def test_empty_body_over_the_cap_gets_the_cap_error(tmp_path: Path) -> None:
    trained, out = tmp_path / "trained.ply", tmp_path / "clean.ply"
    names = standard_names(0, False)
    lines = ["ply", "format binary_little_endian 1.0", "element vertex 4000000000"]
    lines += [f"property float {n}" for n in names] + ["end_header"]
    trained.write_bytes(("\n".join(lines) + "\n").encode("ascii"))
    err = _clean_fails(trained, out, CleanSettings())
    assert err.description == "the trained splat has 4,000,000,000 Gaussians; the cap is 3,000,000"


def test_missing_and_unreadable_trained_ply(tmp_path: Path) -> None:
    trained, out = tmp_path / "trained.ply", tmp_path / "clean.ply"
    err = _clean_fails(trained, out, CleanSettings())
    assert err.description == "splat/trained.ply could not be read: file is missing"
    assert err.advice == "re-run the train step"
    write_splat(trained, _plane9())
    trained.write_bytes(trained.read_bytes()[:-5])
    err = _clean_fails(trained, out, CleanSettings())
    assert err.description.startswith("splat/trained.ply could not be read: expected ")
