"""The real ModalTool: upload a scene, train once on Modal, download the trained splat.

Requirements 10.1, 10.5, 11.1, 11.6. The constructor imports `infra.modal.app`, whose first
statements check the Spend_Gate again before `import modal`, so constructing a client without
approval raises SpendNotApproved and loads no Modal code. Every remote path comes from
`pipeline.paths.volume_run_dir`, which validates the Commit_Name and the run id first.

Credentials: none are read here. Modal's own client finds them in `~/.modal.toml` or the
`MODAL_TOKEN_*` variables; nothing in this module reads, logs or returns them.

The errors of Modal calls (including FunctionTimeoutError at 3600 s) propagate unchanged;
`pipeline.run` turns them into the train Stage_Error with the run id (Requirement 11.8).
"""

from __future__ import annotations

import io
import json
import os
import re
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path, PurePosixPath
from typing import BinaryIO

from pipeline.paths import cameras_job_id, run_paths, volume_run_dir
from pipeline.reports import SHA256_HEX, read_report
from pipeline.run import SCENE_FILES
from pipeline.settings import FrameSettings
from pipeline.splat_view import view_name
from pipeline.tools import TrainCallResult

DEPLOYED_APP_ENV = "REVENANT_MODAL_APP"  # set only inside the hosted site's job containers
REQUEST_FILE = "request.json"  # the train settings a run was started with (see finished_training)


class ModalClient:
    simulated = False

    def __init__(self) -> None:
        import infra.modal.app as modal_app  # re-checks the Spend_Gate before `import modal`

        self._app = modal_app

    def upload_scene(self, scene: Path, commit_name: str, run_id: str) -> None:
        """Put `scene/images/` and `scene/sparse/0/` under `runs/<commit>/<run_id>/scene/`."""
        remote = volume_run_dir(commit_name, run_id) / "scene"
        scene = Path(scene)
        images, sparse = scene / "images", scene / "sparse" / "0"
        for local in (images, sparse):
            if not local.is_dir():
                raise FileNotFoundError(f"scene folder is missing {local}")
        with self._app.runs_volume.batch_upload() as batch:
            batch.put_directory(str(images), str(remote / "images"))
            batch.put_directory(str(sparse), str(remote / "sparse" / "0"))

    def train(self, commit_name: str, run_id: str, settings: dict) -> TrainCallResult:
        """One `train.remote` call inside an ephemeral run of the app (images build on first use).

        The settings go to `request.json` next to the scene first, so `finished_training` can
        later tell whether a training on the volume is the one this command asks for."""
        expected = str(volume_run_dir(commit_name, run_id))
        request = json.dumps(_plain(settings), sort_keys=True).encode()
        with self._app.runs_volume.batch_upload(force=True) as batch:
            batch.put_file(io.BytesIO(request), f"{expected}/{REQUEST_FILE}")
        geometry = _prepare_geometry(commit_name, run_id, settings.get("prior_mode", "none"))
        with _run_app(self._app.app):
            extra = {"prior_info": geometry} if geometry else {}
            out = _remote(self._app, "train").remote(commit_name, run_id, dict(settings), **extra)
        if not isinstance(out, dict) or not {"sha256", "report", "volume_path"} <= out.keys():
            raise RuntimeError("the Trainer returned no sha256, report and volume_path")
        if out["volume_path"] != expected:
            raise RuntimeError(f"the Trainer wrote to {out['volume_path']!r}, expected {expected!r}")
        return TrainCallResult(sha256=str(out["sha256"]), report=dict(out["report"]), volume_path=expected)

    def finished_training(self, commit_name: str, run_id: str, settings: dict) -> TrainCallResult | None:
        """The result of a training of this run that already finished on the volume with these
        settings, or None. A local command that died after Modal finished (a closed laptop, a
        killed batch, a failed download) can then go on without paying for the training again."""
        remote = volume_run_dir(commit_name, run_id)
        try:
            request = json.loads(_read_all(self._app.runs_volume, remote / REQUEST_FILE))
            if request != _plain(settings):
                return None
            report = json.loads(_read_all(self._app.runs_volume, remote / "train.json"))
        except (FileNotFoundError, json.JSONDecodeError, UnicodeDecodeError):
            return None
        sha = report.get("sha256") if isinstance(report, dict) else None
        if not isinstance(sha, str) or SHA256_HEX.fullmatch(sha) is None:
            return None
        return TrainCallResult(sha256=sha, report=report, volume_path=str(remote))

    def download_splat(self, commit_name: str, run_id: str, out: BinaryIO) -> None:
        """Stream `runs/<commit>/<run_id>/splat/trained.ply` into `out`, chunk by chunk."""
        remote = volume_run_dir(commit_name, run_id) / "splat" / "trained.ply"
        for chunk in self._app.runs_volume.read_file(str(remote)):
            out.write(chunk)

    def remote_child_runner(self, commit_name: str, run_id: str) -> ModalChildRunner:
        """A ChildRunner that runs clean and check on Modal next to the trained splat."""
        return ModalChildRunner(self._app, commit_name, run_id)


def deployed_app() -> str | None:
    """The deployed Modal app whose functions this process calls, or None for ephemeral runs.

    The hosted site (infra/modal/site.py, docs/site.md) runs the CLI inside its own job container
    and sets DEPLOYED_APP_ENV there: its functions are then looked up by name in that deployed app
    instead of starting an ephemeral `app.run()` from inside Modal."""
    name = os.environ.get(DEPLOYED_APP_ENV, "")
    return name or None


def _remote(module: object, name: str) -> object:
    """`module.<name>`, or the function `name` of the deployed app when one is set."""
    deployed = deployed_app()
    if deployed is None:
        return getattr(module, name)
    import modal

    return modal.Function.from_name(deployed, name)


@contextmanager
def _run_app(app: object) -> Iterator[None]:
    """Let Modal disconnect on Ctrl-C and propagate the interrupt if its context suppresses it.
    With a deployed app (see `deployed_app`) its functions already exist, so nothing is started."""
    if deployed_app() is not None:
        yield
        return
    import modal

    interrupted = None
    with modal.enable_output(), app.run():
        try:
            yield
        except KeyboardInterrupt as exc:
            interrupted = exc
            raise
    if interrupted is not None:
        raise interrupted


def _plain(value: object) -> object:
    """JSON types only (tuples become lists), so settings compare equal after a round trip."""
    return json.loads(json.dumps(value, sort_keys=True))


def _read_all(volume: object, remote: PurePosixPath) -> bytes:
    return b"".join(volume.read_file(str(remote)))


def _prepare_geometry(commit: str, run_id: str, mode: str, *, placed: bool = False) -> dict | None:
    """Record what ran now, so a stale prior from an earlier placement cannot be picked up."""
    if mode == "none":
        return None
    if mode not in ("depth", "walls"):
        raise ValueError(f"invalid prior mode {mode!r}")
    report = {"requested": mode, "used": "none"}
    try:
        from infra.modal import geometry

        with _run_app(geometry.app):
            depth = _remote(geometry, "depth_priors").remote(commit, run_id, placed)
            report["depth"] = depth
            if not depth["fitted_frames"]:
                report["warning"] = "Depth priors did not fit the camera solve."
            else:
                report["used"] = "depth"
                if mode == "walls":
                    walls = _remote(geometry, "wall_priors").remote(commit, run_id, placed)
                    report["walls"] = walls
                    if walls.get("changed_frames", walls["refined_patches"]):
                        report["used"] = "walls"
                    else:
                        report["warning"] = "No wall patches passed the multi-view agreement check."
    except Exception as exc:
        step = "Wall refinement" if report["used"] == "depth" else "Depth priors"
        report["warning"] = f"{step} unavailable ({type(exc).__name__})."
    warning = f" {report['warning']}" if report.get("warning") else ""
    print(f"geometry: requested {mode}, using {report['used']}.{warning}", flush=True)
    return report


class ModalChildRunner:
    """Runs a clean or check step in Modal's `child_step` function on the volume copy of the run.

    Before the step, the local `report.json` is uploaded so the child records the video's SHA-256.
    Afterwards the Step_Report is written to the local `reports/` and, after a successful clean,
    `splat/clean.ply` is streamed into the local Run_Folder (atomic, hash checked by the check step).
    """

    simulated = False

    def __init__(self, modal_app: object, commit_name: str, run_id: str) -> None:
        self._app = modal_app
        self.commit_name, self.run_id = commit_name, run_id
        self.remote = volume_run_dir(commit_name, run_id)

    def run(self, step: str, run_root: Path, simulated: bool) -> int:
        from pipeline.fsutil import atomic_write_json

        if step not in ("clean", "check"):
            raise ValueError(f"step must be 'clean' or 'check', got {step!r}")
        run_root = Path(run_root)
        app = self._app
        local_report = run_root / "report.json"
        if local_report.is_file():
            with app.runs_volume.batch_upload(force=True) as batch:
                batch.put_file(str(local_report), str(self.remote / "report.json"))
        with _run_app(app.app):
            out = _remote(app, "child_step").remote(self.commit_name, self.run_id, step)
        if isinstance(out.get("report"), dict):
            atomic_write_json(run_root / "reports" / f"{step}.json", out["report"])
        code = int(out["exit_code"])
        if step == "clean" and code == 0:
            _download(app.runs_volume, self.remote / "splat" / "clean.ply", run_root / "splat" / "clean.ply")
            _download_view_copy(app.runs_volume, self.remote / "splat", run_root / "splat", out.get("report"))
        if step == "check" and code == 0:
            from pipeline.fsutil import sha256_file

            counts = (out.get("report") or {}).get("counts") or {}
            if sha256_file(run_root / "splat" / "clean.ply") != counts.get("sha256"):
                return 70  # the local clean.ply is not the file Modal checked: the parent records it
        return code


# --- frames, cameras, registration and diff on Modal (AGENTS.md rule 3) ---------------------

_SAFE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


def _volume_files(volume: object, prefix: PurePosixPath) -> list[PurePosixPath]:
    """Paths (relative to `prefix`) of every file under `prefix` on the volume."""
    out = []
    for entry in volume.listdir(str(prefix), recursive=True):
        if entry.type.name != "FILE":
            continue
        path = PurePosixPath(entry.path.lstrip("/"))
        out.append(path.relative_to(prefix) if path.is_relative_to(prefix) else path)
    return out


def _download_view_copy(
    volume: object, remote_dir: PurePosixPath, local_dir: Path, report: object, ply: str = "clean.ply"
) -> None:
    """Download the SOG viewing copy of `ply` (pipeline/splat_view.py) when the step made one
    (report["counts"]["view_copy"]), and keep it only if its SHA-256 matches. Best effort: the
    commit or diff never depends on it."""
    from pipeline.fsutil import sha256_file

    view = ((report or {}).get("counts") or {}).get("view_copy") if isinstance(report, dict) else None
    name = view_name(ply)
    local = Path(local_dir) / name
    local.unlink(missing_ok=True)
    if not isinstance(view, dict) or not isinstance(view.get("sha256"), str):
        return
    try:
        _download(volume, remote_dir / name, local)
    except Exception as exc:  # a viewing copy is optional
        print(f"clean: viewing copy not downloaded ({type(exc).__name__}: {exc})", flush=True)
        local.unlink(missing_ok=True)
        return
    if sha256_file(local) != view["sha256"]:
        local.unlink(missing_ok=True)


def _download(volume: object, remote: PurePosixPath, local: Path) -> None:
    from pipeline.fsutil import atomic_open

    with atomic_open(local) as f:
        if remote.suffix == ".ply":
            # Let Modal write PLY blocks as they arrive. Ordered streaming stalled on room-sized files.
            volume.read_file_into_fileobj(str(remote), f)
        else:
            for chunk in volume.read_file(str(remote)):
                f.write(chunk)


def _camera_report(volume: object, path: PurePosixPath, video_sha256: str, status: str) -> dict | None:
    try:
        report = json.loads(_read_all(volume, path))
    except (FileNotFoundError, json.JSONDecodeError, UnicodeDecodeError):
        return None
    if isinstance(report, dict) and report.get("video_sha256") == video_sha256 and report.get("status") == status:
        return report
    return None


def _cached_camera_files(
    volume: object, prefix: PurePosixPath, video_sha256: str, frame_cap: int
) -> list[PurePosixPath] | None:
    """Find a completed camera solve with its original frames and both COLMAP models."""
    summary = _camera_report(volume, prefix / "report.json", video_sha256, "cameras_done")
    if summary is None or summary.get("commit_name") != prefix.name:
        return None
    frames = _camera_report(volume, prefix / "reports" / "frames.json", video_sha256, "success")
    settings = frames.get("settings") if frames is not None else None
    if not isinstance(settings, dict) or settings.get("frame_cap") != frame_cap:
        return None
    cameras = _camera_report(volume, prefix / "reports" / "cameras.json", video_sha256, "success")
    if cameras is None or cameras.get("completed") is not True:
        return None
    counts = cameras.get("counts")
    solve_check = counts.get("solve_check") if isinstance(counts, dict) else None
    dropped = solve_check.get("dropped", 0) if isinstance(solve_check, dict) else 0
    selected = summary.get("selected_frames")
    if type(selected) is not int or type(dropped) is not int or not 0 <= dropped < selected:
        return None

    try:
        files = _volume_files(volume, prefix)
    except FileNotFoundError:
        return None
    names = {rel.as_posix() for rel in files}
    required = {"report.json", "reports/frames.json", "reports/cameras.json"}
    required.update(f"{folder}/{name}" for folder in ("scene/sparse/0", "colmap/solved") for name in SCENE_FILES)
    if not required <= names:
        return None
    picked = {rel.name for rel in files if rel.parent.as_posix() == "frames"}
    matched = {rel.name for rel in files if rel.parent.as_posix() == "match"}
    placed = {rel.name for rel in files if rel.parent.as_posix() == "scene/images"}
    if (
        not placed
        or not placed <= picked
        or picked != matched
        or len(picked) != selected - dropped  # solve check removes dropped originals and their matching copies
        or len(placed) != summary.get("kept_images")
    ):
        return None
    return files


def remote_cameras(
    video: Path, commit_name: str, video_sha256: str, run_root: Path, frame_cap: int | None = None
) -> tuple[int, list[str], list[str]]:
    """Reuse or run frames and cameras on Modal, then download the completed scene and reports."""
    import infra.modal.app as modal_app

    job = cameras_job_id(video_sha256)
    remote = volume_run_dir(commit_name, job)
    prefix = remote / "outputs" / commit_name
    volume = modal_app.runs_volume
    cap = FrameSettings().frame_cap if frame_cap is None else frame_cap
    files = _cached_camera_files(volume, prefix, video_sha256, cap)
    if files is None:
        name = video.name if _SAFE_NAME.fullmatch(video.name) else "video" + "".join(video.suffixes[-1:])
        with volume.batch_upload(force=True) as batch:
            batch.put_file(str(video), str(remote / "video" / name))
        with _run_app(modal_app.app):
            out = _remote(modal_app, "cameras_step").remote(commit_name, job, name, frame_cap)
        if int(out["exit_code"]) == 0:
            files = _cached_camera_files(volume, prefix, video_sha256, cap)
            if files is None:
                return 1, [], ["cameras: Modal returned an incomplete solve. Run the same command to try again."]
        else:
            files = _volume_files(volume, prefix)
    else:
        out = {"exit_code": 0, "stdout": [], "stderr": []}

    root = Path(run_root)

    def download(rel: PurePosixPath) -> None:
        _download(volume, prefix / rel, root / rel)

    # The camera step report makes the local folder reusable. Publish it only after all
    # payload and other reports have been downloaded.
    payload_dirs = ("scene/", "frames/", "match/", "colmap/solved/", "colmap/logs/", "logs/")
    payload = [rel for rel in files if rel.as_posix().startswith(payload_dirs)]
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(download, payload))
    cameras_report = PurePosixPath("reports/cameras.json")
    for rel in files:
        if rel.parent.as_posix() == "reports" and rel != cameras_report:
            download(rel)
    for rel in (PurePosixPath("report.json"), cameras_report):
        if rel in files:
            download(rel)

    local_report = str((root / "report.json").absolute())

    def local(line: str) -> str:  # the container's report path means nothing on this machine
        return f"report: {local_report}" if line.startswith("report: ") else line

    return int(out["exit_code"]), [local(x) for x in out["stdout"]], [local(x) for x in out["stderr"]]


def _restore_colour_frames(volume: object, root: Path) -> None:
    """Download originals missing from older remote-camera runs before placing the newer commit."""
    paths = run_paths(root.parent, root.name)
    missing = sorted(p.name for p in paths.match.iterdir() if p.is_file() and not (paths.frames / p.name).is_file())
    if not missing:
        return
    advice = f"{root.name}: original colour frames are missing; reconstruct the clip with a new commit name"
    sha = (read_report(paths) or {}).get("video_sha256")
    if not isinstance(sha, str) or SHA256_HEX.fullmatch(sha) is None:
        raise FileNotFoundError(advice)
    remote = volume_run_dir(root.name, cameras_job_id(sha)) / "outputs" / root.name / "frames"

    def restore(name: str) -> None:
        _download(volume, remote / name, paths.frames / name)

    try:
        with ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(restore, missing))
    except FileNotFoundError:
        raise FileNotFoundError(advice) from None


def remote_diff(
    older_root: Path,
    older_run: str,
    newer_root: Path,
    newer_run: str,
    out_dir: Path,
    redo_registration: bool = False,
    train_settings: dict | None = None,
    *,
    repeat_before: dict | None = None,
) -> dict:
    """On Modal: register the newer commit into the older one's frame (joint solve), train the
    newer commit again on the joint poses in that frame (place.py), clean it, and diff. Writes
    registration.json, placed.json, diff.json, and when made diff.ply, newer_aligned.ply and
    older_shown.ply into `out_dir`. placed.json is written as soon as the placed training ends,
    so a command that dies during the cleanup or the diff does not pay for that training again."""
    import secrets

    import infra.modal.app as modal_app
    from infra.reconstruction import used_prior_mode
    from pipeline.fsutil import atomic_write_json
    from pipeline.paths import diff_job_id
    from pipeline.settings import Settings, settings_dict

    older, newer = Path(older_root).name, Path(newer_root).name
    job = diff_job_id(older)
    remote = volume_run_dir(newer, job)
    out_dir = Path(out_dir)
    defaults = settings_dict(Settings().train)
    settings = {**defaults, **(train_settings or {}), "prior_mode": used_prior_mode(Path(older_root))}
    # The joint solve and the placed training are the slow parts; both are reused while the
    # commits' runs (and, for the training, its settings) stay the same.
    previous = out_dir / "registration.json"
    reuse = None
    if previous.is_file() and not redo_registration:
        data = json.loads(previous.read_text())
        same_runs = data.get("older_run") == older_run and data.get("newer_run") == newer_run
        if same_runs and data.get("reg_id") and (data.get("placed") or not data.get("ok")):
            reuse = data
    placed_file = out_dir / "placed.json"
    placed_prev = json.loads(placed_file.read_text()) if placed_file.is_file() else {}
    if reuse is None:
        _restore_colour_frames(modal_app.runs_volume, Path(newer_root))
        with modal_app.runs_volume.batch_upload(force=True) as batch:
            for side, root in (("older", older_root), ("newer", newer_root)):
                batch.put_directory(str(Path(root) / "match"), str(remote / "input" / side / "match"))
                batch.put_directory(str(Path(root) / "colmap" / "solved"), str(remote / "input" / side / "solved"))
            batch.put_directory(str(Path(newer_root) / "frames"), str(remote / "input" / "newer" / "frames"))
    for name in ("diff.ply", "newer_aligned.ply", "older_shown.ply"):
        (out_dir / name).unlink(missing_ok=True)
    geometry_matched = True
    with _run_app(modal_app.app):
        if reuse is None:
            registration = dict(
                _remote(modal_app, "register_step").remote(newer, job),
                older_run=older_run,
                newer_run=newer_run,
                reg_id=secrets.token_hex(6),
            )
            atomic_write_json(out_dir / "registration.json", registration)
        else:
            registration = reuse
        if not registration.get("ok"):
            result = {"ok": False, "reason": registration.get("reason"), "counts": {}}
        else:
            cached = placed_prev.get("settings")
            same_placed = (
                placed_prev.get("reg_id") == registration["reg_id"]
                and isinstance(cached, dict)
                and {**defaults, **cached} == settings
            )
            trained = placed_prev.get("train") if same_placed else None
            reuse_placed = trained is not None and placed_prev.get("clean") is not None
            geometry = (
                None if trained is not None else _prepare_geometry(newer, job, settings["prior_mode"], placed=True)
            )
            if geometry and geometry["used"] != settings["prior_mode"]:
                geometry_matched = False
                placed_file.unlink(missing_ok=True)
                result = {
                    "ok": False,
                    "reason": (
                        f"Could not match the older commit's {settings['prior_mode']} geometry. {geometry['warning']}"
                    ),
                    "counts": {},
                }
            else:
                if not reuse_placed:
                    placed = {"reg_id": registration["reg_id"], "settings": settings, "train": trained, "clean": None}
                    if trained is None:
                        extra = {"prior_info": geometry} if geometry else {}
                        placed["train"] = _remote(modal_app, "train_placed").remote(newer, job, settings, **extra)
                        atomic_write_json(placed_file, json.loads(json.dumps(placed, default=str)))
                    placed["clean"] = _remote(modal_app, "clean_placed").remote(newer, job)
                    atomic_write_json(placed_file, json.loads(json.dumps(placed, default=str)))
                options = {"repeat_before": repeat_before} if repeat_before is not None else {}
                result = _remote(modal_app, "diff_step").remote(older, older_run, newer, job, **options)
                if result.get("ok"):  # SOG copies for the web viewer (T19), on the CPU clean image
                    try:
                        result["view_copies"] = _remote(modal_app, "diff_view_copies").remote(newer, job)
                    except Exception as exc:  # optional: the diff stands without them
                        result["view_copies"] = {"error": f"{type(exc).__name__}: {exc}"}
    atomic_write_json(out_dir / "diff.json", result)
    present = {p.as_posix() for p in _volume_files(modal_app.runs_volume, remote)}
    views = result.get("view_copies") if isinstance(result.get("view_copies"), dict) else {}
    for name in ("diff.ply", "newer_aligned.ply", "older_shown.ply"):
        if geometry_matched and registration.get("ok") and name in present:
            _download(modal_app.runs_volume, remote / name, out_dir / name)
            _download_view_copy(
                modal_app.runs_volume, remote, out_dir, {"counts": {"view_copy": views.get(name)}}, name
            )
        else:
            (out_dir / view_name(name)).unlink(missing_ok=True)
    return {"registration": registration, "diff": result}


def remote_render_views(older: str, older_run: str, newer: str, out_dir: Path, count: int = 6) -> list[Path]:
    """Sheets of a finished diff rendered on Modal (photo, older, newer, diff) from `count` of the
    older commit's cameras, saved as `out_dir/views/<frame>.png`."""
    import infra.modal.app as modal_app
    from pipeline.fsutil import atomic_write_bytes
    from pipeline.paths import diff_job_id

    with _run_app(modal_app.app):
        sheets = _remote(modal_app, "render_views").remote(older, older_run, newer, diff_job_id(older), count)
    saved = []
    for name, data in sorted(sheets.items()):
        if not _SAFE_NAME.fullmatch(name):
            raise RuntimeError(f"render_views returned a bad file name {name!r}")
        path = Path(out_dir) / "views" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_bytes(path, data)
        saved.append(path)
    return saved
