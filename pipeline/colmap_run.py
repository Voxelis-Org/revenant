"""Camera_Solver: COLMAP 4.2.1 on the CPU, the model choice, the mapper fallback, the
Solve_Check, undistortion and the Scene_Folder check.

Requirements 5.1-5.11 and 8.1-8.5 (design: "COLMAP commands"). Every COLMAP call goes through
the injected ColmapTool, has its own log file under `colmap/logs/` and the per-call timeout,
and is recorded in the cameras Step_Report's `commands`, also when it fails. Pillow is
imported inside the function that reads image headers.
"""

from __future__ import annotations

import os
import sqlite3
import time
from collections.abc import Sequence
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np

from pipeline.colmap_io import CAMERA_MODELS, ColmapModel, ModelCounts, read_counts, read_model
from pipeline.errors import ColmapFormatError, StageError, ToolFailure
from pipeline.frame_select import FrameSelection
from pipeline.fsutil import reset_dir
from pipeline.paths import RunPaths
from pipeline.reports import StepReport, finish_step_report, write_step_report
from pipeline.scene import PINHOLE_ID, scene_from_model, upward_coverage_degrees
from pipeline.settings import CameraSettings, settings_dict
from pipeline.solve_check import SolveCheckError, SolveCheckResult, apply_solve_check, find_groups
from pipeline.tools import ColmapTool, CommandResult

ADVICE_FILM = "film slowly with overlap between views, good light and textured surfaces in view"
ADVICE_INSTALL = "install COLMAP 4.2.1"
ADVICE_SHORTER = "film a shorter clip"
ADVICE_UPWARD = (
    "The solved frames have limited upward coverage. If upper walls or the ceiling matter, "
    "include a slow pass with the phone angled up and overlap with the rest of the capture."
)

ADVICE_FEW_FRAMES = (
    "Only {kept} frames were solved; splats from fewer than {floor} frames come out blurry. For a "
    "sharp result, film a slow 30-60 s pass that circles back over the same area."
)

MapperName = Literal["global_mapper", "mapper"]
MAPPERS: tuple[MapperName, ...] = ("global_mapper", "mapper")


def _abs(path: Path) -> str:
    """Absolute path text without touching the filesystem (no symlink resolution)."""
    return os.path.abspath(os.fspath(path))


def colmap_commands(paths: RunPaths, s: CameraSettings) -> dict[str, list[tuple[str, str]]]:
    """The options of every COLMAP command, in order, exactly as in the design. Pure."""
    db = _abs(paths.database)
    return {
        "feature_extractor": [
            ("database_path", db),
            ("image_path", _abs(paths.match)),
            ("ImageReader.single_camera", "1"),
            ("ImageReader.camera_model", s.camera_model),
            ("FeatureExtraction.use_gpu", "0"),
        ],
        "sequential_matcher": [
            ("database_path", db),
            ("SequentialMatching.overlap", str(s.sequential_overlap)),
            ("SequentialMatching.quadratic_overlap", "0"),
            ("SequentialMatching.loop_detection", "0"),
            ("FeatureMatching.use_gpu", "0"),
        ],
        "view_graph_calibrator": [("database_path", db)],
        "global_mapper": [
            ("database_path", db),
            ("image_path", _abs(paths.frames)),
            ("output_path", _abs(paths.sparse)),
        ],
        "mapper": [
            ("database_path", db),
            ("image_path", _abs(paths.frames)),
            ("output_path", _abs(paths.sparse_mapper)),
        ],
        "image_undistorter": [
            ("image_path", _abs(paths.frames)),
            ("input_path", _abs(paths.solved)),
            ("output_path", _abs(paths.undistorted)),
            ("output_type", "COLMAP"),
        ],
    }


def pick_model(counts: Sequence[tuple[int, ModelCounts]]) -> int | None:
    """The model index with the most Placed_Images, then the most 3D points, then the lowest
    index (Requirement 5.5). None when no model has at least 1 Placed_Image. Pure."""
    placed = [(index, c) for index, c in counts if c.images >= 1]
    if not placed:
        return None
    return min(placed, key=lambda item: (-item[1].images, -item[1].points3d, item[0]))[0]


def model_counts(folder: Path) -> list[tuple[int, ModelCounts]]:
    """Counts of every numbered subfolder `<folder>/<k>/`, by increasing k. A subfolder whose
    headers cannot be read counts as a model with no image and no point."""
    if not folder.is_dir():
        return []
    found: list[tuple[int, ModelCounts]] = []
    for sub in folder.iterdir():
        if not (sub.is_dir() and sub.name.isdigit()):
            continue
        try:
            counts = read_counts(sub)
        except ColmapFormatError:
            counts = ModelCounts(images=0, points3d=0)
        found.append((int(sub.name), counts))
    return sorted(found, key=lambda item: item[0])


def _colmap_missing(required: str, found: str | None) -> StageError:
    return StageError("cameras", f"COLMAP {required} is required; found {found or 'none'}", ADVICE_INSTALL)


def check_version(colmap: ColmapTool, s: CameraSettings, report: StepReport) -> str:
    """Requirement 5.9: run before any COLMAP command; records the version found."""
    found = colmap.version()
    report.versions["colmap"] = found
    if found != s.colmap_version:
        raise _colmap_missing(s.colmap_version, found)
    return found


def run_command(
    command: str,
    options: Sequence[tuple[str, str]],
    paths: RunPaths,
    colmap: ColmapTool,
    s: CameraSettings,
    report: StepReport,
    *,
    pass_name: str = "",
) -> CommandResult:
    """Run one COLMAP command with its own log file, record it, and raise on a timeout (5.6).

    A non-zero exit is returned to the caller, which decides between failing and the fallback.
    """
    record: dict = {"command": command, "options": dict(options), "exit_code": None, "seconds": None, "placed": None}
    if pass_name:
        record["pass"] = pass_name
    report.commands.append(record)
    try:
        log_name = f"{command}{'-' + pass_name if pass_name else ''}.log"
        result = colmap.run(command, options, timeout_s=s.tool_timeout_s, log_path=paths.colmap_logs / log_name)
    except ToolFailure as exc:
        record["seconds"] = exc.seconds
        if exc.kind == "missing":
            raise _colmap_missing(s.colmap_version, None) from exc
        raise StageError("cameras", f"{command} failed: {exc}", ADVICE_FILM) from exc
    record["exit_code"] = result.exit_code
    record["seconds"] = result.seconds
    if result.timed_out:
        raise StageError("cameras", f"{command} ran past the {s.tool_timeout_s:g} s limit", ADVICE_SHORTER)
    return result


@dataclass(frozen=True)
class MapperResult:
    model_dir: Path  # the chosen numbered model folder
    mapper_used: MapperName
    models: tuple[int, ...]  # Placed_Image count per model written by the mapper that ran last, by index
    fallback: dict | None  # {"failed_command", "exit_code"} when `mapper` ran, else None


def _run_mapper(
    name: MapperName,
    out_dir: Path,
    options: Sequence[tuple[str, str]],
    paths: RunPaths,
    colmap: ColmapTool,
    s: CameraSettings,
    report: StepReport,
    *,
    pass_name: str = "",
) -> tuple[int, list[tuple[int, ModelCounts]]]:
    """Run one mapper into a freshly emptied `out_dir`; returns (exit code, model counts).
    Models are read only after exit code 0."""
    reset_dir(paths.root, out_dir)
    result = run_command(name, options, paths, colmap, s, report, pass_name=pass_name)
    exit_code = int(result.exit_code if result.exit_code is not None else -1)
    counts = model_counts(out_dir) if exit_code == 0 else []
    if counts:
        report.commands[-1]["placed"] = max(c.images for _, c in counts)
    elif exit_code == 0:
        report.commands[-1]["placed"] = 0
    return exit_code, counts


def run_colmap(paths: RunPaths, colmap: ColmapTool, s: CameraSettings, report: StepReport) -> MapperResult:
    """Version check, features, sequential matching, calibrator + global_mapper, and the
    `mapper` fallback (Requirements 5.1-5.10). Raises a `cameras` StageError on any failure.

    Records `models`, `mapper_used` and `fallback` in `report.counts` once known. The caller
    writes the Step_Report on every exit path.
    """
    check_version(colmap, s, report)
    commands = colmap_commands(paths, s)
    paths.colmap_logs.mkdir(parents=True, exist_ok=True)

    for name in ("feature_extractor", "sequential_matcher"):
        result = run_command(name, commands[name], paths, colmap, s, report)
        if result.exit_code != 0:
            raise StageError("cameras", f"{name} failed with exit code {result.exit_code}", ADVICE_FILM)
    far_matching = _set_options(
        commands["sequential_matcher"],
        **{
            "SequentialMatching.overlap": str(s.sequential_far_overlap),
            "SequentialMatching.quadratic_overlap": "1",
        },
    )
    result = run_command("sequential_matcher", far_matching, paths, colmap, s, report, pass_name="far")
    if result.exit_code != 0:
        raise StageError("cameras", f"far sequential matching failed with exit code {result.exit_code}", ADVICE_FILM)

    calibration = commands["view_graph_calibrator"]
    mapping = commands["global_mapper"]
    if s.focal_second_pass and s.camera_model == "OPENCV" and paths.database.is_file():
        first_db = paths.colmap / "calibrated.db"
        try:
            _copy_camera_database(paths.database, first_db)
        except (OSError, sqlite3.Error) as exc:
            raise StageError("cameras", f"could not copy the COLMAP database: {exc}", "check free disk space") from exc
        calibration = _set_options(calibration, database_path=_abs(first_db))
        mapping = _set_options(mapping, database_path=_abs(first_db))
    fallback: dict | None = None
    result = run_command("view_graph_calibrator", calibration, paths, colmap, s, report)
    if result.exit_code != 0:
        fallback = {"failed_command": "view_graph_calibrator", "exit_code": result.exit_code}
    else:
        exit_code, counts = _run_mapper("global_mapper", paths.sparse, mapping, paths, colmap, s, report)
        chosen = pick_model(counts)
        if exit_code != 0 or chosen is None:
            fallback = {"failed_command": "global_mapper", "exit_code": exit_code}
        else:
            return _chosen(paths.sparse, chosen, counts, "global_mapper", None, report)

    return run_fallback_mapper(paths, colmap, s, report, fallback)


def run_fallback_mapper(
    paths: RunPaths, colmap: ColmapTool, s: CameraSettings, report: StepReport, fallback: dict
) -> MapperResult:
    """The incremental `mapper` into its own empty folder; raises a cameras StageError on failure."""
    commands = colmap_commands(paths, s)
    report.counts["fallback"] = fallback
    exit_code, counts = _run_mapper("mapper", paths.sparse_mapper, commands["mapper"], paths, colmap, s, report)
    report.counts["models"] = [c.images for _, c in counts]
    chosen = pick_model(counts)
    if exit_code != 0 or chosen is None:
        raise StageError("cameras", "COLMAP could not place the frames", ADVICE_FILM)
    return _chosen(paths.sparse_mapper, chosen, counts, "mapper", fallback, report)


def _kept_count(model_dir: Path, s: CameraSettings) -> int:
    """Images the Solve_Check would keep from `model_dir`, without writing or deleting anything."""
    return _largest_group(read_model(model_dir), s)


def _largest_group(model: ColmapModel, s: CameraSettings) -> int:
    return max(map(len, find_groups(model, s.tie_points)), default=0)


def _set_options(options: Sequence[tuple[str, str]], **changes: str) -> list[tuple[str, str]]:
    return list((dict(options) | changes).items())


def _copy_camera_database(source: Path, target: Path) -> None:
    with closing(sqlite3.connect(source.resolve().as_uri() + "?mode=ro", uri=True)) as original:
        with closing(sqlite3.connect(target)) as copy:
            original.backup(copy)


def _seed_focal(database: Path, focal: np.ndarray) -> None:
    with closing(sqlite3.connect(database)) as connection, connection:
        cameras = connection.execute("SELECT camera_id, model, params FROM cameras").fetchall()
        if len(cameras) != 1 or cameras[0][1] != 4:
            raise ValueError("the matched database does not contain a single OPENCV camera")
        camera_id, _, blob = cameras[0]
        params = np.frombuffer(blob, dtype="<f8").copy()
        if len(params) != 8:
            raise ValueError("the matched database contains invalid OPENCV camera parameters")
        params[:2] = focal
        params[4:] = 0
        connection.execute(
            "UPDATE cameras SET params = ?, prior_focal_length = 1 WHERE camera_id = ?",
            (params.tobytes(), camera_id),
        )


def retry_focal_solve(
    paths: RunPaths, colmap: ColmapTool, s: CameraSettings, report: StepReport, mapped: MapperResult, selected: int
) -> MapperResult:
    """Voxelis second pass, seeded from bundle adjustment and gated on connected coverage."""
    if (
        not s.focal_second_pass
        or s.camera_model != "OPENCV"
        or mapped.mapper_used != "global_mapper"
        or not paths.database.is_file()
    ):
        return mapped
    required = max(s.min_kept, s.min_kept_share * selected)
    try:
        first = read_model(mapped.model_dir)
    except ColmapFormatError:
        return mapped  # The normal solve check reports an unreadable model.
    if len(first.images.ids) < required or first.cameras.model_ids.tolist() != [4]:
        return mapped
    focal = first.cameras.params[0][:2]
    if not (np.isfinite(focal).all() and (focal > 0).all()):
        return mapped

    stats = {"first_kept": _largest_group(first, s), "seed_focal_px": focal.tolist(), "used": False}
    report.counts["focal_second_pass"] = stats
    second_db = paths.colmap / "focal.db"
    second_sparse = paths.colmap / "sparse-focal"
    try:
        _copy_camera_database(paths.database, second_db)
        _seed_focal(second_db, focal)
        calibration = run_command(
            "view_graph_calibrator", [("database_path", _abs(second_db))], paths, colmap, s, report, pass_name="focal"
        )
        if calibration.exit_code != 0:
            stats["reason"] = "the second calibration failed"
            return mapped
        mapping = _set_options(
            colmap_commands(paths, s)["global_mapper"], database_path=_abs(second_db), output_path=_abs(second_sparse)
        )
        _, counts = _run_mapper("global_mapper", second_sparse, mapping, paths, colmap, s, report, pass_name="focal")
        chosen = pick_model(counts)
        if chosen is None:
            stats["reason"] = "the second mapper produced no model"
            return mapped
        second = read_model(second_sparse / str(chosen))
        stats["second_kept"] = _largest_group(second, s)
    except (OSError, sqlite3.Error, ValueError, StageError) as exc:
        stats["reason"] = str(exc)
        return mapped
    if len(second.images.ids) < required or stats["second_kept"] < stats["first_kept"]:
        stats["reason"] = "the second model would keep fewer connected frames or place too few frames"
        return mapped
    stats["used"] = True
    return _chosen(second_sparse, chosen, counts, "global_mapper", None, report)


def retry_partial_solve(
    paths: RunPaths, colmap: ColmapTool, s: CameraSettings, report: StepReport, mapped: MapperResult, selected: int
) -> MapperResult:
    """global_mapper can pass the Solve_Check yet split a short clip (kitchen-before, 2026-12-01:
    groups of 31 and 17 of 48, 17 dropped). When it would keep under `retry_kept_share` of the
    selected frames, run the incremental mapper once and keep whichever solve keeps more images.
    Nothing is written to `colmap/solved/` here; the caller applies the Solve_Check to the winner.
    Records `retry` in the counts (the frames each mapper would keep and the one used)."""
    if mapped.mapper_used != "global_mapper" or s.retry_kept_share <= 0:
        return mapped
    try:
        first = _kept_count(mapped.model_dir, s)
    except ColmapFormatError:
        return mapped  # the Solve_Check below reports the unreadable model
    if first >= s.retry_kept_share * selected:
        return mapped
    before = dict(report.counts)
    reason = {"global_mapper_kept": first, "selected": selected}
    try:
        other = run_fallback_mapper(paths, colmap, s, report, {"failed_check": "partial_solve", "kept": first})
        second = _kept_count(other.model_dir, s)
    except (StageError, ColmapFormatError):
        report.counts = {**before, "retry": {**reason, "mapper_kept": None, "used": "global_mapper"}}
        return mapped
    if second > first:
        report.counts["retry"] = {**reason, "mapper_kept": second, "used": "mapper"}
        return other
    report.counts = {**before, "retry": {**reason, "mapper_kept": second, "used": "global_mapper"}}
    return mapped


def _chosen(
    folder: Path,
    chosen: int,
    counts: list[tuple[int, ModelCounts]],
    mapper: MapperName,
    fallback: dict | None,
    report: StepReport,
) -> MapperResult:
    models = tuple(c.images for _, c in counts)
    report.counts["models"] = list(models)
    report.counts["mapper_used"] = mapper
    report.counts["fallback"] = fallback
    report.counts["chosen_model"] = chosen
    return MapperResult(model_dir=folder / str(chosen), mapper_used=mapper, models=models, fallback=fallback)


# --- Undistortion and the Scene_Folder -------------------------------------------------------


def _undistortion_failed(problem: str) -> StageError:
    return StageError("cameras", f"undistortion failed: {problem}", ADVICE_FILM)


def move_sparse(undistorted: Path, scene_sparse0: Path) -> None:
    """Move `<undistorted>/images` to `scene/images` and `<undistorted>/sparse/*.bin` to
    `scene/sparse/0/` (COLMAP 4.x's flat layout). `scene/` is emptied first; `stereo/` and the
    scripts stay behind. ValueError when the undistorter output is incomplete."""
    undistorted, scene_sparse0 = Path(undistorted), Path(scene_sparse0)
    scene = scene_sparse0.parent.parent
    images, sparse = undistorted / "images", undistorted / "sparse"
    if not images.is_dir():
        raise ValueError(f"{images.name}/ is missing from the undistorter output")
    bins = sorted(p for p in sparse.glob("*.bin") if p.is_file()) if sparse.is_dir() else []
    if not bins:
        raise ValueError("sparse/*.bin is missing from the undistorter output")
    reset_dir(scene.parent, scene)
    os.replace(images, scene / "images")
    scene_sparse0.mkdir(parents=True)
    for f in bins:
        os.replace(f, scene_sparse0 / f.name)


def _image_size(path: Path) -> tuple[int, int] | None:
    """(width, height) from the image header, or None when Pillow cannot read it."""
    from PIL import Image, UnidentifiedImageError

    try:
        with Image.open(path) as image:
            return image.size
    except (OSError, UnidentifiedImageError):
        return None


def _names(values: set[str], limit: int = 5) -> str:
    shown = sorted(values)[:limit]
    more = "" if len(values) <= limit else f" and {len(values) - limit} more"
    return ", ".join(shown) + more


def scene_problems(
    scene: Path, solved: ColmapModel, kept: Sequence[str], tol: float, *, model: ColmapModel | None = None
) -> list[str]:
    """Problems of the Scene_Folder against criteria 8.1, 8.2 and 8.4; empty when it is fine.

    Checks: every camera is PINHOLE; the image files, the model's images and `kept` are the
    same name sets; each image's qvec and tvec are within `tol` of `solved`; each image file's
    pixel size equals its camera's width and height (read from the header with Pillow).
    """
    scene = Path(scene)
    images_dir, sparse0 = scene / "images", scene / "sparse" / "0"
    if model is None:
        try:
            model = read_model(sparse0)
        except ColmapFormatError as exc:
            return [f"the scene model could not be read: {exc}"]
    problems: list[str] = []

    cams = model.cameras
    for cam_id, model_id in zip(cams.ids.tolist(), cams.model_ids.tolist(), strict=True):
        if model_id != PINHOLE_ID:
            problems.append(f"camera {cam_id} is {CAMERA_MODELS.get(model_id, (str(model_id),))[0]}, not PINHOLE")

    files = {p.name for p in images_dir.iterdir() if p.is_file()} if images_dir.is_dir() else set()
    in_model, wanted = set(model.images.names), set(kept)
    for what, a, b in (
        ("files in scene/images", files, wanted),
        ("images in scene/sparse/0", in_model, wanted),
    ):
        if a - b:
            problems.append(f"{what} not kept by the solve check: {_names(a - b)}")
        if b - a:
            problems.append(f"kept images missing from {what}: {_names(b - a)}")

    solved_row = {name: row for row, name in enumerate(solved.images.names)}
    camera_size = {
        cam_id: (int(w), int(h))
        for cam_id, w, h in zip(cams.ids.tolist(), cams.widths.tolist(), cams.heights.tolist(), strict=True)
    }
    im = model.images
    for row, name in enumerate(im.names):
        ref = solved_row.get(name)
        if ref is not None:
            got = np.concatenate([im.qvec[row], im.tvec[row]])
            want = np.concatenate([solved.images.qvec[ref], solved.images.tvec[ref]])
            if not np.all(np.abs(got - want) <= tol):
                problems.append(f"the pose of {name} differs from the solved model by more than {tol:g}")
        if name in files:
            size = _image_size(images_dir / name)
            expected = camera_size.get(int(im.camera_ids[row]))
            if size is None:
                problems.append(f"{name} could not be read as an image")
            elif expected is not None and size != expected:
                problems.append(f"{name} is {size[0]}x{size[1]} but its camera is {expected[0]}x{expected[1]}")
    return problems


@dataclass(frozen=True)
class SceneSummary:
    placed: int  # Placed_Images in the chosen model
    kept: int
    points3d: int  # 3D points in scene/sparse/0
    mapper_used: MapperName
    models: tuple[int, ...]  # Placed_Image count per model
    solve: SolveCheckResult


def undistort(paths: RunPaths, colmap: ColmapTool, s: CameraSettings, report: StepReport) -> None:
    """`image_undistorter` into an emptied `colmap/undistorted/`, then `move_sparse` (8.1, 8.5)."""
    reset_dir(paths.root, paths.undistorted)
    options = colmap_commands(paths, s)["image_undistorter"]
    result = run_command("image_undistorter", options, paths, colmap, s, report)
    if result.exit_code != 0:
        raise _undistortion_failed(f"image_undistorter exited with code {result.exit_code}")
    try:
        move_sparse(paths.undistorted, paths.scene_sparse)
    except (OSError, ValueError) as exc:
        raise _undistortion_failed(str(exc)) from exc


def solve_cameras(
    paths: RunPaths, selection: FrameSelection, colmap: ColmapTool, s: CameraSettings, report: StepReport
) -> SceneSummary:
    """The cameras step: COLMAP, the Solve_Check, undistortion and the scene check.

    `colmap/` and `scene/` are emptied first, so nothing from an earlier run remains (2.6).
    The cameras Step_Report is written on every exit path (5.8, 7.8). It records `success`
    with `completed: true`, the scene image count and 3D point count only after
    `scene_problems` returns nothing (8.3, 8.5).
    """
    start = time.monotonic()
    report.simulated = bool(report.simulated or getattr(colmap, "simulated", False))
    report.settings = settings_dict(s)
    report.inputs = {"frames": "frames", "match": "match", "selected": len(selection.names)}
    report.completed = False
    try:
        for folder in (paths.colmap, paths.scene):
            reset_dir(paths.root, folder)
        mapped = run_colmap(paths, colmap, s, report)
        mapped = retry_focal_solve(paths, colmap, s, report, mapped, len(selection.names))
        mapped = retry_partial_solve(paths, colmap, s, report, mapped, len(selection.names))
        placed = read_counts(mapped.model_dir).images
        report.counts["placed"] = placed
        try:
            solved, result = apply_solve_check(paths, mapped.model_dir, len(selection.names), s)
        except SolveCheckError as exc:
            report.counts["solve_check"] = exc.result.counts()
            if mapped.mapper_used != "global_mapper" or "retry" in report.counts:
                raise  # the incremental mapper already ran (or was the first choice)
            # global_mapper can split a clip into many small Groups (test2-b on Modal: 32 of 150
            # kept, measured 2026-11-20) where the incremental mapper keeps one; try it once.
            # If the fallback also fails, the first solve check's error and fields stand.
            first = dict(report.counts)
            reason = {"failed_check": "solve_check", "kept": len(exc.result.kept)}
            try:
                mapped = run_fallback_mapper(paths, colmap, s, report, reason)
                placed = read_counts(mapped.model_dir).images
                solved, result = apply_solve_check(paths, mapped.model_dir, len(selection.names), s)
            except StageError:
                report.counts = {**first, "fallback": reason, "fallback_failed": True}
                raise exc from None
            report.counts["placed"] = placed
        report.counts["solve_check"] = result.counts()

        undistort(paths, colmap, s, report)
        try:
            model = read_model(paths.scene_sparse)
            problems = scene_problems(paths.scene, solved, result.kept, s.pose_tolerance, model=model)
            if problems:
                raise _undistortion_failed("; ".join(problems))
            scene = scene_from_model(paths.scene, model)
        except ColmapFormatError as exc:
            raise _undistortion_failed(f"the scene model could not be read: {exc}") from exc
        coverage = upward_coverage_degrees(scene, s.min_up_agreement)
        report.counts["upward_coverage_degrees"] = coverage
        warnings = []
        if len(scene.names) < s.min_good_frames:  # short SceneDiff clips: 21-31 solved (2026-12-01)
            warnings.append(ADVICE_FEW_FRAMES.format(kept=len(scene.names), floor=s.min_good_frames))
        if coverage is not None and coverage < s.min_upward_degrees:
            warnings.append(ADVICE_UPWARD)
        if warnings:
            report.counts["capture_warning"] = " ".join(warnings)
        point_count = len(model.points3d.ids)
        report.counts["scene_images"] = len(scene.names)
        report.counts["scene_points3d"] = point_count
    except BaseException as exc:
        finish_step_report(report, status="failed", seconds=time.monotonic() - start, error=exc)
        write_step_report(paths, report)
        raise
    finish_step_report(report, status="success", seconds=time.monotonic() - start, error=None)
    report.completed = True
    write_step_report(paths, report)
    return SceneSummary(
        placed=placed,
        kept=len(result.kept),
        points3d=point_count,
        mapper_used=mapped.mapper_used,
        models=mapped.models,
        solve=result,
    )
