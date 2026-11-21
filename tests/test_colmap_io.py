"""Model_IO tests (Requirements 6.1-6.7, 16.4)."""

from __future__ import annotations

import dataclasses
import re
import struct
import tempfile
from pathlib import Path

import numpy as np
import pytest
from hypothesis import assume, given
from hypothesis import strategies as st

from pipeline.colmap_io import (
    CAMERA_MODELS,
    INVALID_POINT3D,
    SENSOR_CAMERA,
    Cameras,
    ColmapModel,
    Frames,
    Images,
    Points3D,
    Rig,
    read_model,
    write_model,
)
from pipeline.errors import ColmapFormatError
from pipeline.tools import ColmapCli
from tests.strategies import assert_models_equal, colmap_models


def _expected_files(model: ColmapModel) -> set[str]:
    names = {"cameras.bin", "images.bin", "points3D.bin"}
    if model.rigs is not None:
        names.add("rigs.bin")
    if model.frames is not None:
        names.add("frames.bin")
    return names


# Feature: commit-pipeline, Property 11: Model_IO round trip preserves every value
@given(model=colmap_models())
def test_round_trip_preserves_every_value(model: ColmapModel) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp) / "model"
        write_model(folder, model)
        assert {p.name for p in folder.iterdir()} == _expected_files(model)
        assert_models_equal(read_model(folder), model)


# Feature: commit-pipeline, Property 12: Rewriting a written model gives the same bytes
@given(model=colmap_models())
def test_rewrite_gives_the_same_bytes(model: ColmapModel) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        first, second = Path(tmp) / "first", Path(tmp) / "second"
        write_model(first, model)
        write_model(second, read_model(first))
        names = _expected_files(model)
        assert {p.name for p in second.iterdir()} == names
        for name in sorted(names):
            assert (second / name).read_bytes() == (first / name).read_bytes(), name


def _small_model() -> ColmapModel:
    """3 images looking down +z at 20 points, one OPENCV camera, one rig, one frame per image.
    Point k is seen by every image as 2D point k."""
    n_img, n_pt = 3, 20
    rng = np.random.default_rng(7)
    xyz = np.column_stack([rng.uniform(-1, 1, n_pt), rng.uniform(-1, 1, n_pt), rng.uniform(4, 6, n_pt)])
    qvec = np.tile([1.0, 0.0, 0.0, 0.0], (n_img, 1))
    tvec = np.array([[-0.2 * i, 0.0, 0.0] for i in range(n_img)])
    f, cx, cy = 500.0, 320.0, 240.0
    xy = []
    for i in range(n_img):
        cam = xyz + tvec[i]
        xy.append(np.column_stack([f * cam[:, 0] / cam[:, 2] + cx, f * cam[:, 1] / cam[:, 2] + cy]))
    image_ids = np.array([1, 2, 3], dtype=np.uint32)
    point_ids = np.arange(1, n_pt + 1, dtype=np.uint64)
    cameras = Cameras(
        ids=np.array([1], dtype=np.uint32),
        model_ids=np.array([4], dtype=np.int32),
        widths=np.array([640], dtype=np.uint64),
        heights=np.array([480], dtype=np.uint64),
        params=[np.array([f, f, cx, cy, 0.01, -0.002, 0.0, 0.0])],
    )
    p2d_point3d = np.tile(point_ids, n_img)
    p2d_point3d[0] = INVALID_POINT3D  # one unlinked 2D point
    images = Images(
        ids=image_ids,
        qvec=qvec,
        tvec=tvec,
        camera_ids=np.ones(n_img, dtype=np.uint32),
        names=[f"frame_{i:05d}.jpg" for i in range(n_img)],
        p2d_offsets=np.arange(0, (n_img + 1) * n_pt, n_pt, dtype=np.int64),
        p2d_xy=np.vstack(xy),
        p2d_point3d=p2d_point3d,
    )
    track_image, track_p2d, lengths = [], [], []
    for k in range(n_pt):
        seen = [i for i in range(n_img) if not (i == 0 and k == 0)]
        track_image += [int(image_ids[i]) for i in seen]
        track_p2d += [k] * len(seen)
        lengths.append(len(seen))
    points = Points3D(
        ids=point_ids,
        xyz=xyz,
        rgb=rng.integers(0, 256, (n_pt, 3), dtype=np.uint8),
        error=np.full(n_pt, 0.5),
        track_offsets=np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64),
        track_image=np.array(track_image, dtype=np.uint32),
        track_p2d=np.array(track_p2d, dtype=np.uint32),
    )
    rigs = [Rig(rig_id=1, ref_sensor=(SENSOR_CAMERA, 1), sensors=[])]
    frames = Frames(
        ids=image_ids.copy(),
        rig_ids=np.ones(n_img, dtype=np.uint32),
        rig_from_world=np.hstack([qvec, tvec]),
        data_offsets=np.arange(n_img + 1, dtype=np.int64),
        data_sensor_type=np.full(n_img, SENSOR_CAMERA, dtype=np.int32),
        data_sensor_id=np.ones(n_img, dtype=np.uint32),
        data_id=image_ids.astype(np.uint64),
    )
    return ColmapModel(cameras=cameras, images=images, points3d=points, rigs=rigs, frames=frames)


def _declared(text: str, pattern: str) -> int:
    match = re.search(pattern, text)
    assert match, pattern
    return int(match.group(1))


def _records(text: str) -> list[str]:
    return [line for line in text.splitlines() if line and not line.startswith("#")]


@pytest.mark.needs_colmap
def test_real_colmap_reads_what_model_io_writes(tmp_path: Path) -> None:
    model_dir, text_dir = tmp_path / "model", tmp_path / "text"
    write_model(model_dir, _small_model())
    assert {p.name for p in model_dir.iterdir()} == _expected_files(_small_model())
    text_dir.mkdir()
    result = ColmapCli().run(
        "model_converter",
        [("input_path", str(model_dir)), ("output_path", str(text_dir)), ("output_type", "TXT")],
        timeout_s=120,
        log_path=tmp_path / "model_converter.log",
    )
    log = (tmp_path / "model_converter.log").read_text(errors="replace")
    assert result.exit_code == 0 and not result.timed_out, log

    cameras = (text_dir / "cameras.txt").read_text()
    assert _declared(cameras, r"# Number of cameras: (\d+)") == 1
    assert _records(cameras)[0].split()[:4] == ["1", "OPENCV", "640", "480"]

    images = (text_dir / "images.txt").read_text()
    assert _declared(images, r"# Number of images: (\d+)") == 3
    assert len(_records(images)) == 2 * 3  # a pose line and a 2D point line per image

    points = (text_dir / "points3D.txt").read_text()
    assert _declared(points, r"# Number of points: (\d+)") == 20
    assert len(_records(points)) == 20

    # rigs.bin and frames.bin were read too; COLMAP names sensor type 0 CAMERA.
    rigs = (text_dir / "rigs.txt").read_text()
    assert _declared(rigs, r"# Number of rigs: (\d+)") == 1
    assert _records(rigs) == ["1 1 CAMERA 1"]
    frames = (text_dir / "frames.txt").read_text()
    assert _declared(frames, r"# Number of frames: (\d+)") == 3
    assert [line.split()[-3:] for line in _records(frames)] == [["CAMERA", "1", str(i)] for i in (1, 2, 3)]


# --- Properties 13 and 14 (tasks 6.5, 6.6) ----------------------------------------------------


_small_models = colmap_models(max_images=5, max_points=20, max_p2d=6)
_REQUIRED = ("cameras.bin", "images.bin", "points3D.bin")


def _snapshot(folder: Path) -> dict[str, bytes]:
    return {p.name: p.read_bytes() for p in sorted(folder.iterdir())}


# Feature: commit-pipeline, Property 13: Corrupt COLMAP files are refused, naming the file
@given(model=_small_models, data=st.data())
def test_corrupt_files_are_refused_naming_the_file(model: ColmapModel, data: st.DataObject) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp) / "model"
        write_model(folder, model)
        names = sorted(p.name for p in folder.iterdir())
        name = data.draw(st.sampled_from(names), label="file")
        path = folder / name
        original = path.read_bytes()
        kinds = ["truncate", "append", "model_id"] if name == "cameras.bin" else ["truncate", "append"]
        if name in _REQUIRED:
            kinds.append("delete")
        kind = data.draw(st.sampled_from(kinds), label="kind")
        if kind == "delete":
            path.unlink()
        elif kind == "truncate":
            k = data.draw(st.integers(1, len(original)), label="k")
            path.write_bytes(original[:-k])
        elif kind == "append":
            k = data.draw(st.integers(1, 64), label="k")
            path.write_bytes(original + data.draw(st.binary(min_size=k, max_size=k), label="extra"))
        else:
            bad = data.draw(st.integers(-(2**31), 2**31 - 1).filter(lambda v: v not in CAMERA_MODELS), label="model id")
            # cameras.bin: u64 count, then camera_id u32, model_id i32 for the first camera.
            buf = bytearray(original)
            struct.pack_into("<i", buf, 12, bad)
            path.write_bytes(bytes(buf))
        with pytest.raises(ColmapFormatError) as info:
            read_model(folder)
        err = info.value
        assert err.path == path
        assert str(path) in str(err)
        if kind == "delete":
            assert "missing" in err.message
        elif kind in ("truncate", "append"):
            actual = len(path.read_bytes())
            assert re.search(r"expected (at least )?\d+ bytes", err.message), err.message
            assert f"file has {actual}" in err.message
        else:
            cam_id = int(model.cameras.ids[0])
            assert f"camera {cam_id} has model id {bad}" in err.message


def _copy(model: ColmapModel) -> ColmapModel:
    im, pts = model.images, model.points3d
    return dataclasses.replace(
        model,
        images=dataclasses.replace(im, p2d_point3d=im.p2d_point3d.copy()),
        points3d=dataclasses.replace(pts, track_image=pts.track_image.copy(), track_p2d=pts.track_p2d.copy()),
    )


def _corrupt(model: ColmapModel, kind: str, data: st.DataObject) -> tuple[ColmapModel, str, str]:
    """One corruption; returns the bad model, the file the error must name and a message part."""
    bad = _copy(model)
    im, pts = bad.images, bad.points3d
    counts = np.diff(im.p2d_offsets)
    image_row_of_p2d = np.repeat(np.arange(len(im.ids)), counts)
    point_row_of_t = np.repeat(np.arange(len(pts.ids)), np.diff(pts.track_offsets))
    if kind == "p2d_missing_point":
        j = data.draw(st.integers(0, len(im.p2d_point3d) - 1), label="2D point")
        used = set(pts.ids.tolist())
        missing = data.draw(st.integers(0, INVALID_POINT3D - 1).filter(lambda v: v not in used), label="missing id")
        im.p2d_point3d[j] = missing
        row = image_row_of_p2d[j]
        local = j - im.p2d_offsets[row]
        return bad, "images.bin", f"image {int(im.ids[row])} point2D {local} refers to missing 3D point {missing}"
    k = data.draw(st.integers(0, len(pts.track_image) - 1), label="track element")
    pid = int(pts.ids[point_row_of_t[k]])
    t_local = k - int(pts.track_offsets[point_row_of_t[k]])
    if kind == "track_missing_image":
        used = set(im.ids.tolist())
        missing = data.draw(st.integers(0, 2**32 - 1).filter(lambda v: v not in used), label="missing image")
        pts.track_image[k] = missing
        return bad, "points3D.bin", f"3D point {pid} track element {t_local} refers to missing image {missing}"
    iid = int(pts.track_image[k])
    row = int(np.flatnonzero(im.ids == iid)[0])
    if kind == "track_bad_index":
        idx = data.draw(st.integers(int(counts[row]), 2**32 - 1), label="index")
        pts.track_p2d[k] = idx
        return bad, "points3D.bin", f"refers to point2D {idx} of image {iid}, which has {int(counts[row])} 2D points"
    # Disagreement: unlink the 2D point that the track element holds.
    target = int(im.p2d_offsets[row]) + int(pts.track_p2d[k])
    im.p2d_point3d[target] = INVALID_POINT3D
    return (
        bad,
        "points3D.bin",
        (
            f"3D point {pid} track element {t_local} holds image {iid} point2D {int(pts.track_p2d[k])}, "
            "which is linked to no 3D point"
        ),
    )


# Feature: commit-pipeline, Property 14: Bad references are refused and leave the folder untouched
@given(
    model=_small_models,
    kind=st.sampled_from(["p2d_missing_point", "track_missing_image", "track_bad_index", "disagree"]),
    data=st.data(),
)
def test_bad_references_are_refused_and_leave_the_folder_untouched(
    model: ColmapModel, kind: str, data: st.DataObject
) -> None:
    if kind == "p2d_missing_point":
        assume(len(model.images.p2d_point3d) > 0)
    else:
        assume(len(model.points3d.track_image) > 0)
    bad, file_name, message = _corrupt(model, kind, data)
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp) / "model"
        write_model(folder, model)
        (folder / "notes.txt").write_bytes(b"keep me")
        before = _snapshot(folder)
        with pytest.raises(ColmapFormatError) as info:
            write_model(folder, bad)
        assert info.value.path == folder / file_name
        assert message in info.value.message, info.value.message
        assert _snapshot(folder) == before
