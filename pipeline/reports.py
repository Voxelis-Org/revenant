"""Step_Reports (`reports/<step>.json`) and the Report (`report.json`).

Requirements 2.4, 2.8, 15.1-15.3, 15.8. Reports are built from explicit fields only: no code
here reads `os.environ`, and no caller may pass an environment mapping into a report.
"""

from __future__ import annotations

import dataclasses
import json
import re
import traceback
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from pipeline.errors import StageError
from pipeline.fsutil import atomic_write_json
from pipeline.paths import STEPS, RunPaths

StepStatus = Literal["success", "failed"]
RunStatus = Literal["completed", "cameras_done", "ready_to_train", "failed"]
RUN_STATUSES = ("completed", "cameras_done", "ready_to_train", "failed")
SHA256_HEX = re.compile(r"^[0-9a-f]{64}$")


def utc_now() -> str:
    """ISO 8601 UTC with a `Z` suffix, to the second."""
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


@dataclass
class StepReport:
    step: str  # frames | cameras | train | clean | check
    status: StepStatus = "failed"  # only finish_step_report sets "success" (2.8)
    completed: bool = False  # cameras only: the Scene_Folder passed criteria 8.1, 8.2, 8.4
    simulated: bool = False
    video_sha256: str = ""
    started_at: str = ""  # ISO 8601 UTC
    seconds: float = 0.0  # wall clock, >= 0
    inputs: dict = field(default_factory=dict)  # file names relative to the Run_Folder, counts in
    settings: dict = field(default_factory=dict)  # settings_dict of the step's dataclass
    counts: dict = field(default_factory=dict)  # step-specific, listed per requirement
    versions: dict = field(default_factory=dict)  # {"ffmpeg": "...", "colmap": "4.2.1", ...}
    commands: list[dict] = field(default_factory=list)  # cameras: {command, options, exit_code, seconds, placed}
    error: dict | None = None  # {"stage", "description", "advice"} or {"stage", "type", "description"}
    peak_rss_bytes: int | None = None  # clean and check (13.16, 14.11)
    memory_budget_bytes: int | None = None


@dataclass
class StepRecord:
    ran: bool = False
    reused: bool = False
    seconds: float | None = None  # null when the step did not run or was reused (15.3)


@dataclass
class Artifact:
    path: str  # relative to the Run_Folder, "splat/clean.ply"
    sha256: str
    size_bytes: int
    gaussians: int
    sh_degree: int
    kind: str = "gaussian_ply"


def _no_steps() -> dict[str, StepRecord]:
    return {step: StepRecord() for step in STEPS}


@dataclass
class Report:
    commit_name: str
    video_name: str  # the video's file name without its folder
    video_sha256: str  # 64 lowercase hex
    status: RunStatus | None = None  # null while the run is in progress (2.4)
    failure: dict | None = None  # {"stage", "description"} when failed (15.4, 15.9)
    simulated: bool = False
    run_id: str | None = None
    run_ids: list[str] = field(default_factory=list)
    duration_s: float | None = None
    decoded_frames: int | None = None
    selected_frames: int | None = None
    placed_images: int | None = None
    kept_images: int | None = None
    trained_gaussians: int | None = None
    cleaned_gaussians: int | None = None
    steps: dict[str, StepRecord] = field(default_factory=_no_steps)
    artifact: Artifact | None = None
    started_at: str = ""
    finished_at: str | None = None
    capture_warning: str | None = None
    outside_capture_gaussians: int | None = None
    preset: str | None = None  # `revenant commit --preset` (T11); None in reports from before it
    train_options: list[str] = field(default_factory=list)  # `--train-option KEY=VALUE` as typed


def new_step_report(step: str, simulated: bool, *, video_sha256: str = "") -> StepReport:
    """A Step_Report that records failure until `finish_step_report` says otherwise."""
    if step not in STEPS:
        raise ValueError(f"unknown step {step!r}; expected one of {', '.join(STEPS)}")
    return StepReport(step=step, simulated=bool(simulated), video_sha256=video_sha256, started_at=utc_now())


def error_record(step: str, error: StageError | BaseException) -> dict:
    """The `error` field: a Stage_Error's three parts, or the type, message and traceback of any other error."""
    if isinstance(error, StageError):
        return {"stage": error.stage, "description": error.description, "advice": error.advice}
    return {
        "stage": step,
        "type": type(error).__name__,
        "description": str(error),
        "traceback": "".join(traceback.format_exception(error)),
    }


def finish_step_report(
    r: StepReport,
    *,
    status: StepStatus,
    seconds: float,
    error: StageError | Exception | None,
) -> StepReport:
    """Set the outcome. `success` never carries an error; `failed` always does."""
    if status not in ("success", "failed"):
        raise ValueError(f"status must be 'success' or 'failed', got {status!r}")
    if status == "success" and error is not None:
        raise ValueError("a successful step report cannot carry an error")
    if status == "failed" and error is None:
        raise ValueError("a failed step report needs its error")
    r.status = status
    r.seconds = max(0.0, float(seconds))
    r.error = None if error is None else error_record(r.step, error)
    if status == "failed":
        r.completed = False
    return r


def write_step_report(paths: RunPaths, r: StepReport) -> None:
    atomic_write_json(paths.step_report(r.step), dataclasses.asdict(r))


def _read_json_object(path: Path) -> dict | None:
    try:
        data = json.loads(Path(path).read_bytes())
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def read_step_report(paths: RunPaths, step: str) -> dict | None:
    """The Step_Report as a dict; None if it is missing or not a valid JSON object."""
    return _read_json_object(paths.step_report(step))


def write_report(paths: RunPaths, r: Report) -> None:
    if SHA256_HEX.fullmatch(r.video_sha256) is None:
        raise ValueError("video_sha256 must be 64 lowercase hex characters")
    if r.status is not None and r.status not in RUN_STATUSES:
        raise ValueError(f"unknown run status {r.status!r}")
    if set(r.steps) != set(STEPS):
        raise ValueError(f"steps must hold exactly {', '.join(STEPS)}")
    atomic_write_json(paths.report, dataclasses.asdict(r))


def read_report(paths: RunPaths) -> dict | None:
    """The Report as a dict; None if it is missing or not a valid JSON object."""
    return _read_json_object(paths.report)


def recorded_video_shas(paths: RunPaths) -> set[str]:
    """Every non-empty `video_sha256` recorded in `report.json` and in `reports/*.json`."""
    found: set[str] = set()
    candidates = [paths.report]
    if paths.reports.is_dir():
        candidates += sorted(paths.reports.glob("*.json"))
    for path in candidates:
        data = _read_json_object(path)
        if data is None:
            continue
        sha = data.get("video_sha256")
        if isinstance(sha, str) and sha:
            found.add(sha)
    return found
