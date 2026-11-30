"""Every path of a run, built from the Commit_Name and fixed folder names only.

Requirements 1.7, 2.1, 10.1. No part of the video path or video file name is ever used here.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

COMMIT_NAME = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
RUN_ID = re.compile(r"^[a-z0-9][a-z0-9-]{0,63}$")
STEPS = ("frames", "cameras", "train", "clean", "check")


@dataclass(frozen=True)
class RunPaths:
    root: Path  # outputs/<commit>
    frames: Path
    match: Path
    colmap: Path
    colmap_logs: Path
    database: Path
    sparse: Path
    sparse_mapper: Path
    solved: Path
    undistorted: Path
    scene: Path
    scene_images: Path
    scene_sparse: Path  # scene/sparse/0
    splat: Path
    trained: Path
    clean: Path
    clean_view: Path  # splat/clean.sog, the viewing copy (pipeline/splat_view.py); may be absent
    reports: Path
    report: Path

    def step_report(self, step: str) -> Path:
        if step not in STEPS:
            raise ValueError(f"unknown step {step!r}; expected one of {', '.join(STEPS)}")
        return self.reports / f"{step}.json"


def _check_commit_name(commit_name: str) -> None:
    if not isinstance(commit_name, str) or COMMIT_NAME.fullmatch(commit_name) is None:
        raise ValueError(f"--name must match {COMMIT_NAME.pattern}, got {commit_name!r}")


def run_paths(outputs_root: Path, commit_name: str) -> RunPaths:
    """The Run_Folder `outputs_root/<commit_name>` and every fixed path inside it."""
    _check_commit_name(commit_name)
    root = Path(outputs_root) / commit_name
    colmap = root / "colmap"
    scene = root / "scene"
    splat = root / "splat"
    reports = root / "reports"
    return RunPaths(
        root=root,
        frames=root / "frames",
        match=root / "match",
        colmap=colmap,
        colmap_logs=colmap / "logs",
        database=colmap / "database.db",
        sparse=colmap / "sparse",
        sparse_mapper=colmap / "sparse_mapper",
        solved=colmap / "solved",
        undistorted=colmap / "undistorted",
        scene=scene,
        scene_images=scene / "images",
        scene_sparse=scene / "sparse" / "0",
        splat=splat,
        trained=splat / "trained.ply",
        clean=splat / "clean.ply",
        clean_view=splat / "clean.sog",
        reports=reports,
        report=root / "report.json",
    )


def volume_run_dir(commit_name: str, run_id: str) -> PurePosixPath:
    """`runs/<commit>/<run_id>` on the Run_Volume."""
    _check_commit_name(commit_name)
    if not isinstance(run_id, str) or RUN_ID.fullmatch(run_id) is None:
        raise ValueError(f"run id must match {RUN_ID.pattern}, got {run_id!r}")
    return PurePosixPath("runs") / commit_name / run_id


def outputs_root() -> Path:
    """`<repo root>/outputs`, found from this file's location (editable install)."""
    return Path(__file__).resolve().parents[1] / "outputs"


DIFFS_FOLDER = "_diffs"  # starts with "_", so no Commit_Name can collide with it


NAME_JOIN = "__"  # joins the two names of a diff folder, so no diffed Commit_Name may hold it


def diff_dir(outputs_root: Path, older: str, newer: str) -> Path:
    """`outputs/_diffs/<older>__<newer>/`; ValueError on a bad name, a name holding "__" (the
    pairs a__x + b and a + x__b would share one folder) or the same name twice."""
    _check_commit_name(older)
    _check_commit_name(newer)
    for name in (older, newer):
        if NAME_JOIN in name:
            raise ValueError(f"commit names holding {NAME_JOIN!r} cannot be diffed, got {name!r}")
    if older == newer:
        raise ValueError("a diff needs two different commits")
    return Path(outputs_root) / DIFFS_FOLDER / f"{older}{NAME_JOIN}{newer}"


def cameras_job_id(video_sha256: str) -> str:
    """The volume job id of a remote frames + cameras step: `cam-<first 16 hex of the SHA-256>`."""
    if not re.fullmatch(r"[0-9a-f]{64}", video_sha256):
        raise ValueError("expected a SHA-256 hex digest")
    return f"cam-{video_sha256[:16]}"


def diff_job_id(older: str) -> str:
    """The volume job id (under the newer commit) of a diff against `older`."""
    _check_commit_name(older)
    return f"vs-{hashlib.sha256(older.encode()).hexdigest()[:16]}"
