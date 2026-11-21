"""Solve_Check tests (Requirements 7.1-7.8)."""

from __future__ import annotations

import json
import tempfile
from collections import deque
from pathlib import Path

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from pipeline.colmap_io import INVALID_POINT3D, SENSOR_CAMERA, ColmapModel, read_model, write_model
from pipeline.colmap_run import solve_cameras
from pipeline.frame_select import FrameSelection, frame_name
from pipeline.paths import run_paths
from pipeline.reports import new_step_report
from pipeline.settings import CameraSettings
from pipeline.solve_check import SolveCheckError, apply_solve_check, drop_images, find_groups, solve_check
from tests.fakes import FakeColmap
from tests.strategies import assert_models_equal, model_from_tracks, tied_models

TIE = CameraSettings().tie_points

# --- Brute-force reference ---------------------------------------------------------------------


def reference_largest_group(model: ColmapModel, tie: int) -> tuple[list[set[int]], set[int]]:
    """(components, Largest_Group) over image rows, with Python sets and breadth-first search."""
    ids = [int(i) for i in model.images.ids]
    row_of = {image_id: row for row, image_id in enumerate(ids)}
    pts = model.points3d
    seen_by: list[set[int]] = []  # per 3D point, the image rows observing it
    for k in range(len(pts.ids)):
        lo, hi = int(pts.track_offsets[k]), int(pts.track_offsets[k + 1])
        seen_by.append({row_of[int(i)] for i in pts.track_image[lo:hi]})
    n = len(ids)
    neighbours: list[set[int]] = [set() for _ in range(n)]
    for a in range(n):
        for b in range(a + 1, n):
            if sum(1 for rows in seen_by if a in rows and b in rows) >= tie:
                neighbours[a].add(b)
                neighbours[b].add(a)
    components: list[set[int]] = []
    done: set[int] = set()
    for start in range(n):
        if start in done:
            continue
        comp, queue = {start}, deque([start])
        while queue:
            for nxt in neighbours[queue.popleft()]:
                if nxt not in comp:
                    comp.add(nxt)
                    queue.append(nxt)
        done |= comp
        components.append(comp)

    def key(comp: set[int]) -> tuple[int, int, int]:
        observed = sum(1 for rows in seen_by if rows & comp)
        return (-len(comp), -observed, min(ids[r] for r in comp))

    return components, min(components, key=key)


# Feature: commit-pipeline, Property 15: The Solve_Check keeps exactly the Largest_Group
@given(model=tied_models())
def test_solve_check_keeps_exactly_the_largest_group(model: ColmapModel) -> None:
    components, largest = reference_largest_group(model, TIE)
    groups = find_groups(model, TIE)
    rows = np.concatenate(groups) if groups else np.zeros(0, dtype=np.int64)
    assert sorted(rows.tolist()) == list(range(len(model.images.ids)))  # a partition
    assert {frozenset(g.tolist()) for g in groups} == {frozenset(c) for c in components}

    checked, result = solve_check(model, TIE)
    names = model.images.names
    assert set(result.kept) == {names[r] for r in largest}
    assert set(result.dropped) == set(names) - set(result.kept)
    assert list(result.dropped) == sorted(result.dropped)
    assert set(checked.images.names) == set(result.kept)
    assert result.groups == len(components)
    assert list(result.sizes) == sorted((len(c) for c in components), reverse=True)


# --- Property 16 -----------------------------------------------------------------------------


def _observations(model: ColmapModel, point_row: int) -> list[tuple[int, int]]:
    pts = model.points3d
    lo, hi = int(pts.track_offsets[point_row]), int(pts.track_offsets[point_row + 1])
    return list(zip(pts.track_image[lo:hi].tolist(), pts.track_p2d[lo:hi].tolist(), strict=True))


@st.composite
def models_and_keep_sets(draw: st.DrawFn) -> tuple[ColmapModel, set[int]]:
    model = draw(tied_models(max_images=12))
    ids = [int(i) for i in model.images.ids]
    return model, draw(st.sets(st.sampled_from(ids)))


# Feature: commit-pipeline, Property 16: The rewritten model stays consistent
@given(case=models_and_keep_sets())
def test_rewritten_model_stays_consistent(case: tuple[ColmapModel, set[int]]) -> None:
    model, keep = case
    out = drop_images(model, np.array(sorted(keep), dtype=np.uint32))

    with tempfile.TemporaryDirectory() as tmp:
        write_model(Path(tmp), out)
        assert_models_equal(read_model(Path(tmp)), out)

    kept_ids = set(out.images.ids.tolist())
    assert kept_ids == keep
    assert out.images.ids.tolist() == [i for i in model.images.ids.tolist() if i in keep]  # original order
    assert set(out.points3d.track_image.tolist()) <= keep
    assert np.all(np.diff(out.points3d.track_offsets) > 0)  # no empty track
    point_ids = set(out.points3d.ids.tolist())
    links = out.images.p2d_point3d
    assert all(int(p) == INVALID_POINT3D or int(p) in point_ids for p in links)

    new_row = {int(pid): row for row, pid in enumerate(out.points3d.ids)}
    for row, pid in enumerate(model.points3d.ids.tolist()):
        kept_obs = [(i, j) for i, j in _observations(model, row) if i in keep]
        if not kept_obs:
            assert pid not in new_row
            continue
        r = new_row[pid]
        assert _observations(out, r) == kept_obs
        assert out.points3d.xyz[r].tobytes() == model.points3d.xyz[row].tobytes()
        assert out.points3d.rgb[r].tobytes() == model.points3d.rgb[row].tobytes()
        assert out.points3d.error[r].tobytes() == model.points3d.error[row].tobytes()

    if out.frames is not None:
        camera = out.frames.data_sensor_type == SENSOR_CAMERA
        assert set(out.frames.data_id[camera].tolist()) <= keep


# --- Property 17 -----------------------------------------------------------------------------


def _snapshot(folder: Path) -> dict[str, bytes]:
    return {p.name: p.read_bytes() for p in sorted(folder.iterdir())}


# Feature: commit-pipeline, Property 17: A model with one Group passes through unchanged
@given(model=tied_models(one_group=True))
def test_one_group_model_passes_through_unchanged(model: ColmapModel) -> None:
    checked, result = solve_check(model, TIE)
    assert_models_equal(checked, model)
    assert result.dropped == ()
    assert result.groups == 1

    with tempfile.TemporaryDirectory() as tmp:
        paths = run_paths(Path(tmp), "one-group")
        mapper_dir = paths.sparse / "0"
        write_model(mapper_dir, model)
        for folder in (paths.frames, paths.match):
            folder.mkdir(parents=True)
            for name in model.images.names:
                (folder / name).write_bytes(name.encode())
        before = {f: _snapshot(f) for f in (paths.frames, paths.match, mapper_dir)}

        settings = CameraSettings(min_kept=1)
        solved, applied = apply_solve_check(paths, mapper_dir, len(model.images.ids), settings)

        assert applied == result
        assert_models_equal(solved, model)
        assert {f: _snapshot(f) for f in (paths.frames, paths.match, mapper_dir)} == before
        assert _snapshot(paths.solved) == before[mapper_dir]  # byte for byte


# --- Kept-count boundaries (task 11.6; Requirements 7.7, 7.8) ------------------------------------


def _tied_and_loose(kept: int, loose: int, *, seed: int = 0) -> ColmapModel:
    """`kept` images tied by 30 points seen by all of them, and `loose` images seen only by one
    point each. Image ids are shuffled so the record order is not the name order."""
    n = kept + loose
    rng = np.random.default_rng(seed)
    ids = [int(i) for i in rng.permutation(np.arange(1, n + 1))]
    tracks = [list(range(kept))] * TIE if kept > 1 else []
    tracks += [[row] for row in range(kept, n)]
    if kept == 1:
        tracks.append([0])
    return model_from_tracks(ids, tracks, unlinked=[0] * n, with_frames=True, seed=seed)


def _run_folder(tmp: Path, model: ColmapModel) -> tuple:
    paths = run_paths(Path(tmp) / "outputs", "c")
    for name in model.images.names:
        for folder in (paths.frames, paths.match):
            folder.mkdir(parents=True, exist_ok=True)
            (folder / name).write_bytes(b"jpg")
    write_model(paths.sparse / "0", model)
    return paths


@pytest.mark.parametrize(
    ("kept", "loose", "selected", "ok"),
    [
        (20, 20, 40, True),  # exactly half, exactly 20
        (19, 19, 38, False),  # half, but fewer than 20
        (20, 21, 41, False),  # 20, but under half
        (20, 0, 41, False),  # placed fewer than selected
        (21, 0, 41, True),
        (0, 0, 40, False),  # no placed image at all
    ],
)
def test_kept_count_boundaries(tmp_path: Path, kept: int, loose: int, selected: int, ok: bool) -> None:
    model = _tied_and_loose(kept, loose)
    paths = _run_folder(tmp_path, model)
    before = {p.name for p in paths.frames.iterdir()} if paths.frames.exists() else set()
    s = CameraSettings()
    if ok:
        _, result = apply_solve_check(paths, paths.sparse / "0", selected, s)
        assert len(result.kept) == kept
        assert list(result.dropped) == sorted(result.dropped)
        assert list(result.kept) == sorted(result.kept)
        assert {p.name for p in paths.frames.iterdir()} == set(result.kept)
        return
    with pytest.raises(SolveCheckError) as info:
        apply_solve_check(paths, paths.sparse / "0", selected, s)
    err = info.value
    assert err.stage == "cameras"
    assert err.description == f"the camera solve kept {kept} of {selected} frames"
    assert len(err.result.kept) == kept
    # Nothing written or deleted on failure.
    assert not paths.solved.exists()
    after = {p.name for p in paths.frames.iterdir()} if paths.frames.exists() else set()
    assert after == before


def test_dropped_names_are_ascending() -> None:
    model = _tied_and_loose(20, 6, seed=5)
    assert model.images.names != sorted(model.images.names)
    _, result = solve_check(model, TIE)
    assert result.groups == 7 and result.sizes == (20, 1, 1, 1, 1, 1, 1)
    assert list(result.dropped) == sorted(result.dropped) and len(result.dropped) == 6
    assert result.counts() == {
        "groups": 7,
        "sizes": [20, 1, 1, 1, 1, 1, 1],
        "kept": 20,
        "dropped": 6,
        "dropped_names": sorted(result.dropped),
    }


def _named(model: ColmapModel, names: list[str]) -> ColmapModel:
    model.images.names[:] = names
    return model


@pytest.mark.parametrize(("loose", "ok"), [(20, True), (21, False)])
def test_cameras_step_report_holds_the_group_fields(tmp_path: Path, loose: int, ok: bool) -> None:
    from PIL import Image

    selected = 20 + loose
    names = [frame_name(i) for i in range(selected)]
    paths = run_paths(tmp_path / "outputs", "c")
    for name in names:
        for folder in (paths.frames, paths.match):
            folder.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (64, 48)).save(folder / name, format="PNG")
    selection = FrameSelection(
        decoded=selected,
        windows=selected,
        indices=tuple(range(selected)),
        scores=(1.0,) * selected,
        names=tuple(names),
        saved_size=(64, 48),
    )
    # Loose images first in the record order, so kept and dropped names interleave.
    model = _named(_tied_and_loose(20, loose, seed=1), names[loose:] + names[:loose])
    colmap = FakeColmap(models={"global_mapper": [model]})
    report = new_step_report("cameras", simulated=True)
    if ok:
        solve_cameras(paths, selection, colmap, CameraSettings(), report)
    else:
        with pytest.raises(SolveCheckError):
            solve_cameras(paths, selection, colmap, CameraSettings(), report)
    data = json.loads(paths.step_report("cameras").read_text())
    assert data["counts"]["solve_check"] == {
        "groups": 1 + loose,
        "sizes": [20] + [1] * loose,
        "kept": 20,
        "dropped": loose,
        "dropped_names": sorted(names[:loose]),
    }
    assert data["status"] == ("success" if ok else "failed")
    assert data["completed"] is ok
    if not ok:
        assert data["error"]["description"] == f"the camera solve kept 20 of {selected} frames"
        # the incremental mapper is tried once after a failed check, and there is no undistortion
        assert colmap.commands[-2:] == ["global_mapper", "mapper"]
