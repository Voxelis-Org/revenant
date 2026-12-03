"""Orchestration: reuse, the five steps, the Spend_Gate and the Report.

Requirements 1, 2, 9.1-9.5, 10.6, 11.1, 11.6, 11.8, 11.9, 15. `run_commit` never prints and
never exits; it returns a RunOutcome whose lines and exit code the CLI passes on. The Spend_Gate
is checked once, through `approved(env)`, before `tools.modal_factory` is called. `env` is only
read, never written (9.5), and never copied into a report (15.8).
"""

from __future__ import annotations

import copy
import dataclasses
import hashlib
import secrets
import shlex
import time
from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import Enum
from pathlib import Path
from typing import BinaryIO, Literal

from pipeline.colmap_run import solve_cameras
from pipeline.errors import StageError, ToolFailure, UsageError
from pipeline.frame_select import FrameSelection, frames_counts, select_and_save
from pipeline.fsutil import atomic_open, inside, reset_dir, sha256_file
from pipeline.paths import COMMIT_NAME, RUN_ID, RunPaths, run_paths
from pipeline.probe import VideoInfo, probe_counts, probe_video
from pipeline.reports import (
    Artifact,
    Report,
    StepRecord,
    finish_step_report,
    new_step_report,
    read_report,
    read_step_report,
    recorded_video_shas,
    utc_now,
    write_report,
    write_step_report,
)
from pipeline.settings import Settings, settings_dict
from pipeline.spend_gate import ENV_VAR, approved
from pipeline.tools import Tools, TrainCallResult, UsageTracker

EXIT_OK, EXIT_FAILED, EXIT_USAGE, EXIT_READY = 0, 1, 2, 3
SCENE_FILES = ("cameras.bin", "images.bin", "points3D.bin")  # Requirement 2.5
ADVICE_TRAIN = "run the same command again; if it fails twice, film again with steadier motion"
ADVICE_DOWNLOAD = "run the same command again"
LOG_FOLDER = "logs"  # ffmpeg and child-process logs, inside the Run_Folder (2.1)
RESUMABLE_STAGES = ("train", "clean", "check")  # a failed run that got this far may have a finished training


@dataclass(frozen=True)
class RunRequest:
    video: Path
    video_arg: str  # the video argument as the Owner typed it, for the continue command (9.3)
    commit_name: str
    until: Literal["cameras"] | None
    local: bool = False
    preset: str = "default"  # `--preset`, recorded in the report and kept in the continue command
    train_options: tuple[str, ...] = ()  # `--train-option KEY=VALUE` as typed, for the same reasons


@dataclass(frozen=True)
class RunOutcome:
    exit_code: Literal[0, 1, 2, 3]
    stdout: tuple[str, ...]
    stderr: tuple[str, ...]


class FolderState(Enum):
    EMPTY = "empty"
    CAMERAS_DONE = "cameras_done"
    REDO = "redo"


def _holds_files(root: Path) -> bool:
    return root.is_dir() and any(p.is_file() or p.is_symlink() for p in root.rglob("*"))


def folder_state(paths: RunPaths, sha: str) -> FolderState:
    """What the Run_Folder holds for this video. Raises UsageError (2.7) when it holds a
    different video's SHA-256, or files with no recorded SHA-256. Writes nothing."""
    recorded = recorded_video_shas(paths)
    commit = paths.root.name
    if recorded - {sha} or (not recorded and _holds_files(paths.root)):
        raise UsageError(f"outputs/{commit} belongs to a different video; choose a new --name")
    if not recorded:
        return FolderState.EMPTY
    return FolderState.CAMERAS_DONE if cameras_complete(paths, sha) else FolderState.REDO


def cameras_complete(paths: RunPaths, sha: str) -> bool:
    """The three conditions of 2.5: a successful cameras Step_Report for this video, the three
    model files in scene/sparse/0/, and at least one image in scene/images/."""
    report = read_step_report(paths, "cameras")
    if report is None or report.get("status") != "success" or report.get("video_sha256") != sha:
        return False
    if not all((paths.scene_sparse / name).is_file() for name in SCENE_FILES):
        return False
    return paths.scene_images.is_dir() and any(p.is_file() for p in paths.scene_images.iterdir())


def new_run_id(existing: Collection[str], now: datetime, token: str) -> str:
    """`YYYYMMDD-HHMMSS-<6 hex>` in UTC (10.6). `token` is tried first; while the id is taken
    (or the token is not 6 lowercase hex), a fresh random token is drawn."""
    stamp = now.astimezone(UTC).strftime("%Y%m%d-%H%M%S")
    taken = set(existing)
    candidate = token
    while True:
        if len(candidate) == 6 and all(c in "0123456789abcdef" for c in candidate):
            run_id = f"{stamp}-{candidate}"
            if run_id not in taken and RUN_ID.fullmatch(run_id):
                return run_id
        candidate = secrets.token_hex(3)


# --- helpers -------------------------------------------------------------------------------


def _with_run_logs(tools: Tools, paths: RunPaths) -> Tools:
    """Copies of the decoder and child runner that log into `<Run_Folder>/logs/` when they take a
    log folder and none was chosen. The caller's objects are not changed."""
    changes = {}
    for name in ("decoder", "child_runner"):
        tool = getattr(tools, name)
        if hasattr(tool, "log_dir") and tool.log_dir is None:
            tool = copy.copy(tool)
            tool.log_dir = paths.root / LOG_FOLDER
            changes[name] = tool
    return dataclasses.replace(tools, **changes) if changes else tools


def _version(fn: Callable[[], str | None]) -> str | None:
    try:
        return fn()
    except ToolFailure:
        return None


def _failure_lines(stage: str, error: BaseException, paths: RunPaths) -> tuple[str, ...]:
    report = f"report: {paths.report.absolute()}"
    if isinstance(error, StageError):
        return (f"{error.stage}: {error.description}", f"advice: {error.advice}", report)
    return (f"{stage}: {type(error).__name__}: {error}", report)


def _failure_record(stage: str, error: BaseException) -> dict:
    if isinstance(error, StageError):
        return {"stage": error.stage, "description": error.description}
    return {"stage": stage, "description": f"{type(error).__name__}: {error}"}


ADVICE_SHORT_CLIP = (
    "The clip is {seconds:.0f} s long; under {floor:.0f} s rarely gives the views a sharp splat needs. "
    "Film a slow 30-60 s pass that circles back over the same area."
)


def _join_warnings(*warnings: object) -> str | None:
    text = " ".join(w for w in warnings if isinstance(w, str) and w)
    return text or None


def short_clip_warning(duration_s: float | None, floor_s: float) -> str | None:
    """Capture advice for a clip shorter than `floor_s` seconds (T20), else None. Pure."""
    if duration_s is None or not duration_s < floor_s:
        return None
    return ADVICE_SHORT_CLIP.format(seconds=duration_s, floor=floor_s)


def _counts_from_frames(report: Report, counts: dict | None) -> None:
    counts = counts or {}
    probe = counts.get("probe") or {}
    report.duration_s = probe.get("duration_s")
    report.decoded_frames = counts.get("decoded")
    report.selected_frames = counts.get("selected")
    report.capture_warning = _join_warnings(counts.get("capture_warning"))


def _counts_from_cameras(report: Report, counts: dict | None) -> None:
    counts = counts or {}
    report.placed_images = counts.get("placed")
    solve = counts.get("solve_check") or {}
    report.kept_images = solve.get("kept")
    # after the frames step's advice (a short clip), so both are kept
    report.capture_warning = _join_warnings(report.capture_warning, counts.get("capture_warning"))


class _Run:
    """The state of one run_commit call."""

    def __init__(
        self, req: RunRequest, paths: RunPaths, tools: Tools, settings: Settings, sha: str, clock: Callable[[], float]
    ) -> None:
        self.req, self.paths, self.settings, self.sha, self.clock = req, paths, settings, sha, clock
        self.tracker = UsageTracker()
        t = _with_run_logs(tools, paths)
        w = self.tracker.wrap
        self.ffprobe, self.decoder, self.colmap = w(t.ffprobe), w(t.decoder), w(t.colmap)
        self.child_runner = w(t.child_runner)
        self.modal_factory = w(t.modal_factory)
        self.local_train = w(t.local_train) if t.local_train is not None else None
        self.raw_child_runner = t.child_runner
        self.reused_simulated = False
        self.child_simulated = False
        self.cameras_reused = False
        previous = read_report(paths) or {}
        self.previous = previous
        run_ids = [r for r in previous.get("run_ids") or [] if isinstance(r, str)]
        self.report = Report(
            commit_name=req.commit_name,
            video_name=Path(req.video).name,
            video_sha256=sha,
            run_ids=run_ids,
            started_at=utc_now(),
            preset=req.preset,
            train_options=list(req.train_options),
        )
        self.reuse_note: str | None = None
        self.stage = "probe"

    @property
    def simulated(self) -> bool:
        return self.tracker.simulated or self.reused_simulated or self.child_simulated

    def write_report(self) -> None:
        self.report.simulated = self.simulated
        write_report(self.paths, self.report)

    def finish(self, status: str) -> None:
        self.report.status = status  # type: ignore[assignment]
        self.report.finished_at = utc_now()
        self.write_report()

    # --- local steps ---

    def reuse_cameras(self) -> None:
        self.cameras_reused = True
        for step, copy_counts in (("frames", _counts_from_frames), ("cameras", _counts_from_cameras)):
            data = read_step_report(self.paths, step) or {}
            self.reused_simulated |= bool(data.get("simulated"))
            copy_counts(self.report, data.get("counts"))
            self.report.steps[step] = StepRecord(ran=False, reused=True, seconds=None)
            cap = (data.get("settings") or {}).get("frame_cap") if step == "frames" else None
            if isinstance(cap, int) and cap != self.settings.frames.frame_cap:
                self.reuse_note = (
                    f"frames and cameras reused from an earlier run with frame cap {cap} (this preset asks "
                    f"{self.settings.frames.frame_cap}); use a new --name to select frames again"
                )

    def frames_step(self) -> FrameSelection:
        s = self.settings
        start = self.clock()
        step = new_step_report("frames", self.simulated, video_sha256=self.sha)
        step.settings = settings_dict(s.frames)
        step.inputs = {"video_name": self.report.video_name}
        self.report.steps["frames"] = StepRecord(ran=True)
        error: BaseException | None = None
        try:
            self.stage = "probe"
            info: VideoInfo = probe_video(self.req.video, self.ffprobe, s.probe)
            step.counts["probe"] = probe_counts(info)  # recorded before any frame is decoded (3.1)
            self.report.duration_s = info.duration_s
            if warning := short_clip_warning(info.duration_s, s.probe.short_clip_s):
                step.counts["capture_warning"] = warning
                self.report.capture_warning = warning
            step.versions = {"ffprobe": _version(self.ffprobe.version), "ffmpeg": _version(self.decoder.version)}
            self.stage = "frames"
            selection = select_and_save(self.req.video, info, self.paths, self.decoder, s.frames)
            step.counts.update(frames_counts(info, selection))
            self.report.decoded_frames = selection.decoded
            self.report.selected_frames = len(selection.indices)
        except BaseException as exc:  # an interrupt (Ctrl-C, SIGTERM) is a failure too
            error = exc
            raise
        finally:
            seconds = max(0.0, self.clock() - start)
            step.simulated = self.simulated
            finish_step_report(step, status="failed" if error else "success", seconds=seconds, error=error)
            write_step_report(self.paths, step)
            self.report.steps["frames"].seconds = seconds
        return selection

    def cameras_step(self, selection: FrameSelection) -> None:
        self.stage = "cameras"
        start = self.clock()
        self.report.steps["cameras"] = StepRecord(ran=True)
        step = new_step_report("cameras", self.simulated, video_sha256=self.sha)
        try:
            summary = solve_cameras(self.paths, selection, self.colmap, self.settings.cameras, step)
        finally:
            self.report.steps["cameras"].seconds = max(0.0, self.clock() - start)
            _counts_from_cameras(self.report, step.counts)
        self.report.placed_images = summary.placed
        self.report.kept_images = summary.kept

    def unfinished_run(self) -> str | None:
        """The run id of the previous command on this commit when it stopped after its training
        may have finished on Modal: same video and cameras (reused), not completed, and failed (or
        killed) no earlier than the train step. Whether Modal finished it is asked separately."""
        prev = self.previous
        run_id = prev.get("run_id")
        if self.req.local or not self.cameras_reused or not isinstance(run_id, str) or RUN_ID.fullmatch(run_id) is None:
            return None
        if run_id not in self.report.run_ids or prev.get("video_sha256") != self.sha:
            return None
        failure = prev.get("failure") if isinstance(prev.get("failure"), dict) else {}
        train = read_step_report(self.paths, "train") or {}
        counts = train.get("counts")
        if isinstance(counts, dict) and counts.get("run_id") == run_id and counts.get("resume_unusable") is True:
            return None
        if prev.get("status") is None or (prev.get("status") == "failed" and failure.get("stage") in RESUMABLE_STAGES):
            return run_id
        return None

    def splat_steps(self) -> tuple[str, ...]:
        """Train, then clean and validate the resulting splat."""
        paths = self.paths
        self.stage = "train"
        modal, finished, resumed = None, None, ()
        candidate = self.unfinished_run()
        if candidate is not None:
            self.report.run_id = candidate  # keep the checkpoint if the lookup is interrupted or unavailable
            try:
                modal = self.tracker.wrap(self.modal_factory())
                ask = getattr(modal, "finished_training", None)
                if ask is not None:
                    finished = ask(self.req.commit_name, candidate, settings_dict(self.settings.train))
            except Exception as exc:
                raise StageError(
                    "train", f"could not check Modal training run {candidate} ({type(exc).__name__})", ADVICE_DOWNLOAD
                ) from exc
        verified_download = False
        if finished is not None:
            run_id = candidate
            resumed = (f"resumed run {run_id}: its training had already finished on Modal",)
            try:
                verified_download = sha256_file(inside(paths.root, paths.trained)) == finished.sha256
            except OSError:
                pass  # missing or unreadable; download it again
        else:
            run_id = new_run_id(self.report.run_ids, datetime.now(UTC), secrets.token_hex(3))
            self.report.run_ids = [*self.report.run_ids, run_id]
        self.report.run_id = run_id
        self.write_report()  # the run id is recorded before the upload (10.6)
        # Stale results of an earlier run go first, so a failed train leaves no trained.ply (11.8).
        if not verified_download:
            inside(paths.root, paths.trained).unlink(missing_ok=True)
        stale_files = (
            paths.clean,
            paths.clean_view,
            *(paths.step_report(s) for s in ("train", "clean", "check")),
        )
        for stale in stale_files:
            inside(paths.root, stale).unlink(missing_ok=True)

        self.train_step(run_id, modal=modal, finished=finished, verified_download=verified_download)
        clean = self.child_step("clean")
        self.report.trained_gaussians = clean.get("input")
        self.report.cleaned_gaussians = clean.get("kept")
        self.report.outside_capture_gaussians = clean.get("outside_capture")
        check = self.child_step("check")
        if check.get("ok") is not True:
            raise RuntimeError("the check child process exited with code 0 but did not accept the result")
        self.report.artifact = Artifact(
            path=str(paths.clean.relative_to(paths.root)),
            sha256=check["sha256"],
            size_bytes=int(check["size_bytes"]),
            gaussians=int(check["gaussians"]),
            sh_degree=int(check["sh_degree"]),
        )
        return (
            *resumed,
            f"clean splat: {paths.clean.absolute()}",
            f"gaussians: {int(check['gaussians'])}",
            f"report: {paths.report.absolute()}",
        )

    def train_step(
        self,
        run_id: str,
        *,
        modal: object | None,
        finished: TrainCallResult | None,
        verified_download: bool,
    ) -> None:
        """Train or resume the run, downloading the splat if a verified copy is unavailable."""
        paths, commit = self.paths, self.req.commit_name
        start = self.clock()
        self.report.steps["train"] = StepRecord(ran=True)
        step = new_step_report("train", self.simulated, video_sha256=self.sha)
        step.settings = settings_dict(self.settings.train)
        step.inputs = {"scene_images": "scene/images", "scene_sparse": "scene/sparse/0"}
        step.counts["run_id"] = run_id
        error: BaseException | None = None
        try:
            try:
                if self.req.local:
                    if self.local_train is None:
                        raise RuntimeError("the local trainer is unavailable")
                    trainer = self.local_train(paths.scene, paths.trained, step.settings)
                    digest = sha256_file(paths.trained)
                    step.versions = dict(trainer.get("versions", {}))
                    step.counts = {**trainer, "run_id": run_id, "sha256": digest}
                    return
                if modal is None:
                    modal = self.tracker.wrap(self.modal_factory())
                # A Modal tool that can run clean and check remotely does so (AGENTS.md rule 3).
                remote_runner = getattr(modal, "remote_child_runner", None)
                if remote_runner is not None:
                    runner = remote_runner(commit, run_id)
                    self.child_runner, self.raw_child_runner = self.tracker.wrap(runner), runner
                if finished is not None:
                    result = finished
                else:
                    modal.upload_scene(paths.scene, commit, run_id)
                    result = modal.train(commit, run_id, settings_dict(self.settings.train))
            except Exception as exc:
                raise _train_failed(run_id, exc) from exc
            trainer = dict(result.report) if isinstance(result.report, Mapping) else {}
            versions = trainer.get("versions")
            step.versions = dict(versions) if isinstance(versions, Mapping) else {}
            step.counts = {
                **trainer,
                "run_id": run_id,
                "sha256": result.sha256,
                "downloaded_sha256": None,
                "resumed": finished is not None,
            }
            if verified_download:
                step.counts.update(downloaded_sha256=result.sha256, download_reused=True)
                return
            digest = hashlib.sha256()
            try:
                with atomic_open(paths.trained) as f:
                    try:
                        modal.download_splat(commit, run_id, _HashingWriter(f, digest))
                    except FileNotFoundError:
                        step.counts["resume_unusable"] = True
                        raise
                    step.counts["downloaded_sha256"] = digest.hexdigest()
                    if digest.hexdigest() != result.sha256:
                        step.counts["resume_unusable"] = True
                        # Raised inside the atomic write, so the download is unlinked (11.9).
                        raise _DownloadMismatch
            except _DownloadMismatch:
                raise StageError("train", f"the download of run {run_id} did not match", ADVICE_DOWNLOAD) from None
            except Exception as exc:
                raise _train_failed(run_id, exc) from exc
        except BaseException as exc:  # an interrupt (Ctrl-C, SIGTERM) is a failure too
            error = exc
            raise
        finally:
            seconds = max(0.0, self.clock() - start)
            step.simulated = self.simulated
            finish_step_report(step, status="failed" if error else "success", seconds=seconds, error=error)
            write_step_report(paths, step)
            self.report.steps["train"].seconds = seconds

    def child_step(self, step: Literal["clean", "check"]) -> dict:
        """Run one child process and return the counts of the Step_Report it wrote."""
        self.stage = step
        start = self.clock()
        self.report.steps[step] = StepRecord(ran=True)
        simulated = self.simulated or bool(getattr(self.raw_child_runner, "simulated", False))
        interrupted = None
        try:
            code = self.child_runner.run(step, self.paths.root, simulated)
        except KeyboardInterrupt as exc:
            interrupted = exc
            raise
        finally:
            self.report.steps[step].seconds = max(0.0, self.clock() - start)
            if interrupted is not None:
                self.record_child_failure(step, simulated, interrupted)
        data = read_step_report(self.paths, step)
        if data is not None and data.get("video_sha256") == self.sha:
            self.child_simulated |= bool(data.get("simulated"))
            error = data.get("error")
            if code == 0 and data.get("status") == "success":
                return data.get("counts") or {}
            if code == 1 and data.get("status") == "failed" and isinstance(error, dict) and "advice" in error:
                raise StageError(error.get("stage", step), str(error.get("description")), str(error.get("advice")))
        # A child that exited 70, was killed or left no report: the parent records it (design).
        how = f"was killed by signal {-code}" if code < 0 else f"exited with code {code}"
        exc = RuntimeError(f"the {step} child process {how}")
        self.record_child_failure(step, simulated, exc, exit_code=code)
        raise exc

    def record_child_failure(
        self, step: str, simulated: bool, error: BaseException, *, exit_code: int | None = None
    ) -> None:
        report = new_step_report(step, simulated, video_sha256=self.sha)
        if exit_code is not None:
            report.counts["exit_code"] = exit_code
        finish_step_report(report, status="failed", seconds=self.report.steps[step].seconds or 0.0, error=error)
        write_step_report(self.paths, report)


class _DownloadMismatch(Exception):
    pass


class _HashingWriter:
    """Writes to `out` and hashes the same bytes."""

    def __init__(self, out: BinaryIO, digest: hashlib._Hash) -> None:
        self.out, self.digest = out, digest

    def write(self, data: bytes) -> int:
        self.digest.update(data)
        return self.out.write(data)


def _train_failed(run_id: str, exc: BaseException) -> StageError:
    message = str(exc) or type(exc).__name__
    return StageError("train", f"training run {run_id} failed: {message}", ADVICE_TRAIN)


def _usage(message: str) -> RunOutcome:
    return RunOutcome(EXIT_USAGE, (), (message,))


def run_commit(
    req: RunRequest,
    *,
    outputs_root: Path,
    tools: Tools,
    settings: Settings,
    env: Mapping[str, str],
    clock: Callable[[], float] = time.monotonic,
) -> RunOutcome:
    """Run one commit. Exit 2 writes nothing; every other outcome writes the Report first."""
    if not isinstance(req.commit_name, str) or COMMIT_NAME.fullmatch(req.commit_name) is None:
        return _usage(f"--name must match {COMMIT_NAME.pattern}, got {req.commit_name!r}")
    try:
        paths = run_paths(Path(outputs_root), req.commit_name)
        sha = sha256_file(Path(req.video))
    except OSError:
        return _usage(f"cannot read video: {req.video_arg}")
    try:
        state = folder_state(paths, sha)
    except UsageError as exc:
        return _usage(str(exc))

    paths.root.mkdir(parents=True, exist_ok=True)
    run = _Run(req, paths, tools, settings, sha, clock)
    if state is not FolderState.CAMERAS_DONE:
        run.write_report()  # status null, before the frames step (2.4)
    try:
        if state is FolderState.CAMERAS_DONE:
            run.reuse_cameras()
        else:
            if state is FolderState.REDO:
                # Nothing of the earlier frames and cameras steps may remain (2.6).
                for folder in (paths.frames, paths.match, paths.colmap, paths.scene):
                    reset_dir(paths.root, folder)
            selection = run.frames_step()
            run.cameras_step(selection)

        scene = paths.scene.absolute()
        advice = tuple(x for x in (run.report.capture_warning, run.reuse_note) if x)
        if req.until == "cameras":
            if run.unfinished_run() is None:
                run.finish("cameras_done")
            return RunOutcome(EXIT_OK, (f"cameras done: {scene}", f"report: {paths.report.absolute()}", *advice), ())

        run.stage = "train"
        if not req.local and not approved(env):  # the one Spend_Gate check of a Modal run (9.1)
            if run.unfinished_run() is None:
                run.finish("ready_to_train")
            again = f"{ENV_VAR}=1 uv run revenant commit {shlex.quote(req.video_arg)} --name {req.commit_name}"
            if settings.train.prior_mode != "none":
                again += f" --priors {shlex.quote(settings.train.prior_mode)}"
            if req.preset != "default":
                again += f" --preset {shlex.quote(req.preset)}"
            for option in req.train_options:
                again += f" --train-option {shlex.quote(option)}"
            return RunOutcome(EXIT_READY, (f"ready to train: {scene}", f"to continue: {again}", *advice), ())

        lines = run.splat_steps()
        run.finish("completed")
        return RunOutcome(EXIT_OK, (*lines, *advice), ())
    except KeyboardInterrupt:
        # Recorded so the next run of the same command knows where this one stopped; the CLI
        # turns the interrupt into its exit code after the Modal apps have been stopped.
        if state is not FolderState.CAMERAS_DONE or run.report.run_id is not None:
            run.report.failure = {"stage": run.stage, "description": "interrupted"}
            run.finish("failed")
        raise
    except Exception as exc:
        run.report.failure = _failure_record(run.stage, exc)
        run.finish("failed")
        return RunOutcome(EXIT_FAILED, (), _failure_lines(run.stage, exc, paths))
