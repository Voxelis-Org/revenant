"""Camera_Solver tests (Requirements 5, 8, 16.4)."""

from __future__ import annotations

import dataclasses
import json
import sqlite3
import tempfile
from collections.abc import Callable
from contextlib import closing
from pathlib import Path

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from PIL import Image

from pipeline.colmap_io import ColmapModel, ModelCounts, read_model, write_model
from pipeline.colmap_run import SceneSummary, colmap_commands, move_sparse, pick_model, scene_problems, solve_cameras
from pipeline.errors import StageError
from pipeline.frame_select import FrameSelection, frame_name
from pipeline.paths import RunPaths, run_paths
from pipeline.reports import new_step_report
from pipeline.settings import CameraSettings
from pipeline.tools import ColmapCli
from tests.fakes import FakeColmap, Timeout, fake_undistort, synthetic_model
from tests.strategies import model_from_tracks


@pytest.mark.needs_colmap
def test_real_undistorter_gives_a_flat_layout_that_passes_the_scene_check(tmp_path: Path) -> None:
    paths = run_paths(tmp_path, "undistort")
    names = [f"{i:06d}.jpg" for i in range(3)]
    model = synthetic_model(names, 64, 48, n_points=10)  # one OPENCV camera
    model.cameras.params[0][4:] = [0.01, -0.002, 0.0, 0.0]  # some real distortion
    write_model(paths.solved, model)
    paths.frames.mkdir(parents=True)
    rng = np.random.default_rng(3)
    for name in names:
        Image.fromarray(rng.integers(0, 256, (48, 64, 3), dtype=np.uint8)).save(paths.frames / name, quality=95)
    paths.undistorted.mkdir(parents=True)

    options = colmap_commands(paths, CameraSettings())["image_undistorter"]
    log = paths.colmap_logs / "image_undistorter.log"
    result = ColmapCli().run("image_undistorter", options, timeout_s=120, log_path=log)
    assert result.exit_code == 0 and not result.timed_out, log.read_text(errors="replace")

    # COLMAP 4.x layout: images/ and sparse/*.bin directly under the output folder.
    assert sorted(p.name for p in (paths.undistorted / "images").iterdir()) == names
    bins = {p.name for p in (paths.undistorted / "sparse").glob("*.bin")}
    assert {"cameras.bin", "images.bin", "points3D.bin"} <= bins

    move_sparse(paths.undistorted, paths.scene_sparse)
    assert sorted(p.name for p in paths.scene_images.iterdir()) == names
    assert {p.name for p in paths.scene_sparse.iterdir()} == bins
    assert (paths.undistorted / "stereo").is_dir()  # left behind
    assert scene_problems(paths.scene, model, names, CameraSettings().pose_tolerance) == []
    assert read_model(paths.scene_sparse).cameras.model_ids.tolist() == [1]


# --- Shared helpers for the fake-COLMAP tests ---------------------------------------------------

W, H = 32, 24
N_FRAMES = 20


def _write_image(path: Path, size: tuple[int, int], seed: int = 0) -> None:
    w, h = size
    rng = np.random.default_rng(seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rng.integers(0, 256, (h, w, 3), dtype=np.uint8)).save(path, format="PNG")


def _setup(tmp_path: Path, n: int = N_FRAMES) -> tuple[RunPaths, FrameSelection]:
    paths = run_paths(tmp_path / "outputs", "cams")
    names = [frame_name(3 * i) for i in range(n)]
    for i, name in enumerate(names):
        _write_image(paths.frames / name, (W, H), seed=i)
        _write_image(paths.match / name, (W, H), seed=100 + i)
    selection = FrameSelection(
        decoded=3 * n,
        windows=n,
        indices=tuple(3 * i for i in range(n)),
        scores=tuple(1.0 for _ in range(n)),
        names=tuple(names),
        saved_size=(W, H),
    )
    return paths, selection


def _mapper_models(options: dict[str, str]) -> list[ColmapModel]:
    names = sorted(p.name for p in Path(options["image_path"]).iterdir())
    return [synthetic_model(names, W, H)]


def _tree(paths: RunPaths) -> dict[str, bytes]:
    return {
        str(p.relative_to(paths.root)): p.read_bytes()
        for folder in (paths.frames, paths.match)
        for p in sorted(folder.rglob("*"))
        if p.is_file()
    }


def _solve(paths: RunPaths, selection: FrameSelection, colmap: FakeColmap) -> SceneSummary:
    report = new_step_report("cameras", simulated=True)
    return solve_cameras(paths, selection, colmap, CameraSettings(), report)


def _fail(paths: RunPaths, selection: FrameSelection, colmap: FakeColmap) -> tuple[StageError, dict]:
    before = _tree(paths)
    with pytest.raises(StageError) as info:
        _solve(paths, selection, colmap)
    assert _tree(paths) == before  # frames/ and match/ unchanged on failure
    data = json.loads(paths.step_report("cameras").read_text())
    assert data["status"] == "failed" and data["completed"] is False
    assert data["error"]["stage"] == "cameras"
    assert info.value.stage == "cameras"
    return info.value, data


FULL = [
    "feature_extractor",
    "sequential_matcher",
    "sequential_matcher",
    "view_graph_calibrator",
    "global_mapper",
    "image_undistorter",
]


# --- Property 10 (task 10.3) ------------------------------------------------------------------


# Feature: commit-pipeline, Property 10: The kept COLMAP_Model follows the tie rules
@given(
    rows=st.lists(st.tuples(st.integers(0, 5), st.integers(0, 5)), min_size=1, max_size=8).filter(
        lambda r: any(images >= 1 for images, _ in r)
    ),
    data=st.data(),
)
def test_pick_model_follows_the_tie_rules(rows: list[tuple[int, int]], data: st.DataObject) -> None:
    indices = data.draw(st.lists(st.integers(0, 50), min_size=len(rows), max_size=len(rows), unique=True))
    counts = [(k, ModelCounts(images=i, points3d=p)) for k, (i, p) in zip(indices, rows, strict=True)]
    expected = min(counts, key=lambda c: (-c[1].images, -c[1].points3d, c[0]))[0]
    assert pick_model(counts) == expected
    assert pick_model(list(reversed(counts))) == expected


def test_pick_model_without_placed_images() -> None:
    assert pick_model([]) is None
    assert pick_model([(0, ModelCounts(0, 10)), (1, ModelCounts(0, 0))]) is None
    assert pick_model([(2, ModelCounts(3, 5)), (0, ModelCounts(3, 5)), (1, ModelCounts(3, 4))]) == 0


# --- The COLMAP sequence (task 10.4) ------------------------------------------------------------


def test_exact_command_lines_on_success(tmp_path: Path) -> None:
    paths, selection = _setup(tmp_path)
    colmap = FakeColmap(models={"global_mapper": _mapper_models})
    summary = _solve(paths, selection, colmap)
    assert colmap.commands == FULL
    assert colmap.version_calls == 1
    root = str(paths.root.resolve())
    db = f"{root}/colmap/database.db"
    assert [list(options) for _, options in colmap.calls] == [
        [
            ("database_path", db),
            ("image_path", f"{root}/match"),
            ("ImageReader.single_camera", "1"),
            ("ImageReader.camera_model", "OPENCV"),
            ("FeatureExtraction.use_gpu", "0"),
        ],
        [
            ("database_path", db),
            ("SequentialMatching.overlap", "1"),
            ("SequentialMatching.quadratic_overlap", "0"),
            ("SequentialMatching.loop_detection", "0"),
            ("FeatureMatching.use_gpu", "0"),
        ],
        [
            ("database_path", db),
            ("SequentialMatching.overlap", "10"),
            ("SequentialMatching.quadratic_overlap", "1"),
            ("SequentialMatching.loop_detection", "0"),
            ("FeatureMatching.use_gpu", "0"),
        ],
        [("database_path", db)],
        [("database_path", db), ("image_path", f"{root}/frames"), ("output_path", f"{root}/colmap/sparse")],
        [
            ("image_path", f"{root}/frames"),
            ("input_path", f"{root}/colmap/solved"),
            ("output_path", f"{root}/colmap/undistorted"),
            ("output_type", "COLMAP"),
        ],
    ]
    assert summary.mapper_used == "global_mapper" and summary.placed == N_FRAMES
    logs = sorted(p.name for p in paths.colmap_logs.iterdir())
    assert logs == sorted([*(f"{c}.log" for c in set(FULL)), "sequential_matcher-far.log"])
    data = json.loads(paths.step_report("cameras").read_text())
    assert [c["command"] for c in data["commands"]] == FULL
    assert data["counts"]["fallback"] is None


@pytest.mark.parametrize(("second_kept", "use_second"), [(40, True), (20, False)])
def test_focal_second_pass_keeps_the_best_connected_model(tmp_path: Path, second_kept: int, use_second: bool) -> None:
    paths, selection = _setup(tmp_path, n=40)
    original = np.array([36, 36, 16, 12, 0.1, 0, 0, 0], dtype="<f8")

    def extract(options: dict, _log: Path) -> int:
        with closing(sqlite3.connect(options["database_path"])) as db, db:
            db.execute(
                "CREATE TABLE cameras (camera_id INTEGER, model INTEGER, params BLOB, prior_focal_length INTEGER)"
            )
            db.execute("INSERT INTO cameras VALUES (1, 4, ?, 0)", (original.tobytes(),))
        return 0

    def calibrate(options: dict, _log: Path) -> int:
        database = Path(options["database_path"])
        assert database != paths.database
        with closing(sqlite3.connect(database)) as db, db:
            blob, trusted = db.execute("SELECT params, prior_focal_length FROM cameras").fetchone()
            if database.name == "focal.db":
                assert trusted == 1
                np.testing.assert_allclose(np.frombuffer(blob, dtype="<f8"), [25.6, 25.6, 16, 12, 0, 0, 0, 0])
            else:
                # Calibration mutates its copy. The seeded pass must still read the pre-calibration database.
                db.execute("UPDATE cameras SET params = ?", (np.zeros(8, dtype="<f8").tobytes(),))
        return 0

    def map_views(options: dict) -> list[ColmapModel]:
        second = Path(options["database_path"]).name == "focal.db"
        if not second:
            return [synthetic_model(selection.names[:34], W, H)]
        # Both second-pass candidates place every frame. One has two disjoint groups.
        tracks = [list(range(second_kept))] * 40
        if second_kept < len(selection.names):
            tracks += [list(range(second_kept, len(selection.names)))] * 40
        model = model_from_tracks(list(range(1, 41)), tracks, unlinked=[0] * 40, with_frames=True, seed=2)
        model.images.names = list(selection.names)
        model.cameras.widths[:] = W
        model.cameras.heights[:] = H
        return [model]

    colmap = FakeColmap(
        script={"feature_extractor": extract, "view_graph_calibrator": calibrate},
        models={"global_mapper": map_views},
    )
    summary = _solve(paths, selection, colmap)
    assert summary.kept == (40 if use_second else 34)
    data = json.loads(paths.step_report("cameras").read_text())
    assert data["counts"]["focal_second_pass"] == {
        "first_kept": 34,
        "second_kept": second_kept,
        "seed_focal_px": [25.6, 25.6],
        "used": use_second,
        **(
            {}
            if use_second
            else {"reason": "the second model would keep fewer connected frames or place too few frames"}
        ),
    }
    assert (paths.colmap_logs / "global_mapper-focal.log").is_file()


@pytest.mark.parametrize(
    ("script", "commands", "failed"),
    [
        ({"view_graph_calibrator": 1}, FULL[:4] + ["mapper", "image_undistorter"], "view_graph_calibrator"),
        ({"global_mapper": 2}, FULL[:5] + ["mapper", "image_undistorter"], "global_mapper"),
    ],
)
def test_calibrator_or_mapper_failure_runs_the_fallback_once(
    tmp_path: Path, script: dict, commands: list[str], failed: str
) -> None:
    paths, selection = _setup(tmp_path)
    colmap = FakeColmap(script=script, models={"global_mapper": _mapper_models, "mapper": _mapper_models})
    summary = _solve(paths, selection, colmap)
    assert colmap.commands == commands
    assert summary.mapper_used == "mapper"
    data = json.loads(paths.step_report("cameras").read_text())
    assert data["counts"]["fallback"] == {"failed_command": failed, "exit_code": script[failed]}
    assert data["counts"]["mapper_used"] == "mapper"
    assert data["status"] == "success" and data["completed"] is True


def test_an_empty_global_model_triggers_the_fallback(tmp_path: Path) -> None:
    paths, selection = _setup(tmp_path)
    colmap = FakeColmap(models={"global_mapper": [], "mapper": _mapper_models})
    summary = _solve(paths, selection, colmap)
    assert colmap.commands == FULL[:5] + ["mapper", "image_undistorter"]
    assert summary.mapper_used == "mapper"
    data = json.loads(paths.step_report("cameras").read_text())
    assert data["counts"]["fallback"] == {"failed_command": "global_mapper", "exit_code": 0}
    assert [c["placed"] for c in data["commands"] if c["command"] in ("global_mapper", "mapper")] == [0, N_FRAMES]


def test_both_mappers_failing(tmp_path: Path) -> None:
    paths, selection = _setup(tmp_path)
    colmap = FakeColmap(script={"global_mapper": 1, "mapper": 1})
    err, data = _fail(paths, selection, colmap)
    assert err.description == "COLMAP could not place the frames"
    assert colmap.commands == FULL[:5] + ["mapper"]
    assert [c["exit_code"] for c in data["commands"]] == [0, 0, 0, 0, 1, 1]


@pytest.mark.parametrize(
    ("script", "commands"),
    [
        ({"feature_extractor": Timeout()}, FULL[:1]),
        ({"sequential_matcher": Timeout()}, FULL[:2]),
        ({"view_graph_calibrator": Timeout()}, FULL[:4]),
        ({"global_mapper": Timeout()}, FULL[:5]),
        ({"global_mapper": 1, "mapper": Timeout()}, FULL[:5] + ["mapper"]),
        ({"image_undistorter": Timeout()}, FULL),
    ],
)
def test_a_timeout_stops_every_further_command(tmp_path: Path, script: dict, commands: list[str]) -> None:
    paths, selection = _setup(tmp_path)
    colmap = FakeColmap(script=script, models={"global_mapper": _mapper_models, "mapper": _mapper_models})
    err, data = _fail(paths, selection, colmap)
    assert colmap.commands == commands
    assert err.description == f"{commands[-1]} ran past the 1200 s limit"
    assert err.advice == "film a shorter clip"
    assert [c["command"] for c in data["commands"]] == commands


@pytest.mark.parametrize(("version", "shown"), [("3.9.1", "3.9.1"), (None, "none"), ("4.2.0", "4.2.0")])
def test_wrong_or_missing_version_runs_nothing(tmp_path: Path, version: str | None, shown: str) -> None:
    paths, selection = _setup(tmp_path)
    colmap = FakeColmap(version=version)
    err, data = _fail(paths, selection, colmap)
    assert err.description == f"COLMAP 4.2.1 is required; found {shown}"
    assert err.advice == "install COLMAP 4.2.1"
    assert colmap.commands == []
    assert data["versions"] == {"colmap": version}


@pytest.mark.parametrize(("command", "commands"), [("feature_extractor", FULL[:1]), ("sequential_matcher", FULL[:2])])
def test_extractor_and_matcher_failures(tmp_path: Path, command: str, commands: list[str]) -> None:
    paths, selection = _setup(tmp_path)
    colmap = FakeColmap(script={command: 3})
    err, data = _fail(paths, selection, colmap)
    assert err.description == f"{command} failed with exit code 3"
    assert colmap.commands == commands
    assert data["commands"][-1]["exit_code"] == 3


# --- Property 18 (task 12.3) ------------------------------------------------------------------

UNIVERSE = ("a.jpg", "b.jpg", "c.jpg", "d.jpg")
_subsets = st.lists(st.sampled_from(UNIVERSE), unique=True, max_size=4).map(lambda v: sorted(v))
_OFFSETS = st.sampled_from([0.0, 4e-7, -4e-7, 1e-5, -2e-3])


# Feature: commit-pipeline, Property 18: The scene check flags exactly the mismatches
@given(
    files=_subsets,
    in_model=_subsets.filter(bool),
    kept=_subsets,
    offsets=st.lists(st.tuples(st.integers(0, 6), _OFFSETS), min_size=4, max_size=4),
    wrong_size=st.lists(st.booleans(), min_size=4, max_size=4),
    camera_model=st.sampled_from([1, 1, 4]),
)
def test_scene_check_flags_exactly_the_mismatches(
    files: list[str],
    in_model: list[str],
    kept: list[str],
    offsets: list[tuple[int, float]],
    wrong_size: list[bool],
    camera_model: int,
) -> None:
    solved = synthetic_model(list(UNIVERSE), W, H, n_points=3)
    scene = synthetic_model(in_model, W, H, n_points=3, model_id=camera_model)
    expect = files != in_model or in_model != kept or camera_model != 1
    for row, name in enumerate(in_model):
        ref = UNIVERSE.index(name)
        component, delta = offsets[ref]
        scene.images.qvec[row] = solved.images.qvec[ref]
        scene.images.tvec[row] = solved.images.tvec[ref]
        pose = np.concatenate([scene.images.qvec[row], scene.images.tvec[row]])
        pose[component] += delta
        scene.images.qvec[row], scene.images.tvec[row] = pose[:4], pose[4:]
        expect |= abs(delta) > 1e-6
        expect |= name in files and wrong_size[ref]
    if scene.frames is not None:
        scene.frames.rig_from_world[:] = np.hstack([scene.images.qvec, scene.images.tvec])
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        write_model(root / "sparse" / "0", scene)
        (root / "images").mkdir()
        for name in files:
            size = (W + 1, H) if wrong_size[UNIVERSE.index(name)] else (W, H)
            _write_image(root / "images" / name, size)
        problems = scene_problems(root, solved, kept, 1e-6)
    assert bool(problems) == expect, problems


def test_scene_check_unreadable_model(tmp_path: Path) -> None:
    problems = scene_problems(tmp_path, synthetic_model(["a.jpg"], W, H), ["a.jpg"], 1e-6)
    assert len(problems) == 1 and problems[0].startswith("the scene model could not be read")


# --- Undistortion failures (task 12.4) --------------------------------------------------------


def _undistort_then(change: Callable[[Path], None]) -> Callable[[dict[str, str], Path], int]:
    def run(options: dict[str, str], log_path: Path) -> int:
        fake_undistort(options, log_path)
        change(Path(options["output_path"]))
        return 0

    return run


def _opencv_cameras(out: Path) -> None:
    model = read_model(out / "sparse")
    cams = model.cameras
    params = [np.concatenate([p, np.zeros(4)]) for p in cams.params]
    opencv = dataclasses.replace(cams, model_ids=np.full(len(cams.ids), 4, dtype=np.int32), params=params)
    write_model(out / "sparse", dataclasses.replace(model, cameras=opencv))


def _drop_one_image(out: Path) -> None:
    sorted((out / "images").iterdir())[0].unlink()


def _move_one_pose(out: Path) -> None:
    model = read_model(out / "sparse")
    model.images.tvec[0, 0] += 1e-3
    if model.frames is not None:
        model.frames.rig_from_world[0, 4] += 1e-3
    write_model(out / "sparse", model)


def _write_nothing(options: dict[str, str], log_path: Path) -> int:
    return 0


@pytest.mark.parametrize(
    ("behaviour", "expected"),
    [
        (1, "undistortion failed: image_undistorter exited with code 1"),
        (Timeout(), "image_undistorter ran past the 1200 s limit"),
        (_undistort_then(_opencv_cameras), "is OPENCV, not PINHOLE"),
        (_undistort_then(_drop_one_image), "kept images missing from files in scene/images"),
        (_undistort_then(_move_one_pose), "differs from the solved model by more than 1e-06"),
        (_write_nothing, "undistortion failed: images/ is missing from the undistorter output"),
    ],
)
def test_undistortion_failures(tmp_path: Path, behaviour: object, expected: str) -> None:
    paths, selection = _setup(tmp_path)
    colmap = FakeColmap(script={"image_undistorter": behaviour}, models={"global_mapper": _mapper_models})
    err, data = _fail(paths, selection, colmap)
    assert expected in err.description, err.description
    assert colmap.commands == FULL
    assert "scene_images" not in data["counts"]
    assert data["counts"]["solve_check"]["kept"] == N_FRAMES


def test_a_failed_solve_check_after_global_mapper_tries_the_mapper(tmp_path: Path) -> None:
    # global_mapper places only 10 of 40 frames (too few for the solve check); mapper places all.
    paths, selection = _setup(tmp_path)

    def few(options: dict[str, str]) -> list[ColmapModel]:
        return [synthetic_model(sorted(p.name for p in Path(options["image_path"]).iterdir())[:10], W, H)]

    colmap = FakeColmap(models={"global_mapper": few, "mapper": _mapper_models})
    summary = _solve(paths, selection, colmap)
    assert colmap.commands == FULL[:5] + ["mapper", "image_undistorter"]
    assert summary.mapper_used == "mapper" and summary.kept == N_FRAMES
    data = json.loads(paths.step_report("cameras").read_text())
    # 10 of 20 is under retry_kept_share, so the retry runs the mapper before the Solve_Check.
    assert data["counts"]["fallback"] == {"failed_check": "partial_solve", "kept": 10}
    assert data["counts"]["retry"] == {
        "global_mapper_kept": 10,
        "selected": N_FRAMES,
        "mapper_kept": N_FRAMES,
        "used": "mapper",
    }
    assert data["status"] == "success"


def _first(n: int) -> Callable[[dict[str, str]], list[ColmapModel]]:
    def models(options: dict[str, str]) -> list[ColmapModel]:
        return [synthetic_model(sorted(p.name for p in Path(options["image_path"]).iterdir())[:n], W, H)]

    return models


def test_a_partial_global_solve_that_passes_still_tries_the_mapper(tmp_path: Path) -> None:
    # 28 of 40 passes the Solve_Check (>= 50 %) but is under 80 %: the mapper keeps all 40.
    paths, selection = _setup(tmp_path, 40)
    colmap = FakeColmap(models={"global_mapper": _first(28), "mapper": _mapper_models})
    summary = _solve(paths, selection, colmap)
    assert colmap.commands == FULL[:5] + ["mapper", "image_undistorter"]
    assert summary.mapper_used == "mapper" and summary.kept == 40
    assert len(list(paths.frames.iterdir())) == 40  # nothing was dropped by the first solve
    retry = json.loads(paths.step_report("cameras").read_text())["counts"]["retry"]
    assert retry == {"global_mapper_kept": 28, "selected": 40, "mapper_kept": 40, "used": "mapper"}


@pytest.mark.parametrize("mapper", [24, None])
def test_the_global_solve_stays_when_the_mapper_is_not_better(tmp_path: Path, mapper: int | None) -> None:
    paths, selection = _setup(tmp_path, 40)
    if mapper is None:  # the mapper fails outright
        colmap = FakeColmap(script={"mapper": 1}, models={"global_mapper": _first(28)})
    else:
        colmap = FakeColmap(models={"global_mapper": _first(28), "mapper": _first(mapper)})
    summary = _solve(paths, selection, colmap)
    assert summary.mapper_used == "global_mapper" and summary.kept == 28
    counts = json.loads(paths.step_report("cameras").read_text())["counts"]
    assert counts["retry"] == {"global_mapper_kept": 28, "selected": 40, "mapper_kept": mapper, "used": "global_mapper"}
    assert counts["mapper_used"] == "global_mapper" and counts["fallback"] is None


def test_a_failed_check_after_a_worse_retry_does_not_run_the_mapper_again(tmp_path: Path) -> None:
    paths, selection = _setup(tmp_path, 40)
    colmap = FakeColmap(models={"global_mapper": _first(15), "mapper": _first(10)})
    with pytest.raises(StageError):
        _solve(paths, selection, colmap)
    assert colmap.commands.count("mapper") == 1


def test_a_full_global_solve_does_not_run_the_mapper(tmp_path: Path) -> None:
    paths, selection = _setup(tmp_path, 40)
    colmap = FakeColmap(models={"global_mapper": _first(34)})  # 85 %: no retry
    summary = _solve(paths, selection, colmap)
    assert colmap.commands == FULL and summary.kept == 34
    assert "retry" not in json.loads(paths.step_report("cameras").read_text())["counts"]
