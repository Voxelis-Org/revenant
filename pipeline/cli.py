"""Git-style commands, local CUDA projects, and the Modal backend."""

from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import threading
import time
from collections.abc import Iterator, Sequence
from contextlib import contextmanager, nullcontext
from pathlib import Path

from pipeline.errors import ToolFailure, UsageError
from pipeline.fsutil import atomic_write_json, file_lock, reset_dir, sha256_file
from pipeline.paths import COMMIT_NAME, NAME_JOIN, diff_dir, outputs_root, run_paths
from pipeline.project import OUTPUTS_ENV, Project, find_project, init_project
from pipeline.reports import Report, read_report, utc_now, write_report
from pipeline.run import FolderState, RunRequest, folder_state, run_commit
from pipeline.settings import DEFAULT_PRESET, PRESETS, PRIOR_MODES, parse_train_options, preset_settings
from pipeline.spend_gate import ENV_VAR, approved
from pipeline.tools import ColmapCli, FfmpegDecoder, FfprobeTool, ModalTool, SubprocessChildRunner, Tools

EXIT_USAGE = 2
EXIT_READY = 3
EXIT_INTERRUPTED = 130  # 128 + SIGINT, as a shell reports Ctrl-C
INTERRUPTED = "interrupted: run the same command again to continue"
REMOTE_CAMERAS = True  # tests turn this off and use fakes locally


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="revenant", description="Revenant: git for places.")
    sub = parser.add_subparsers(dest="command", required=True, metavar="command")
    init = sub.add_parser("init", help="initialize a local GPU project in this folder")
    init.add_argument("directory", type=Path, nargs="?", default=Path("."), help="project folder (default: current)")
    init.add_argument("--name", help="place name (default: derived from the folder name)")
    doctor = sub.add_parser("doctor", help="check local tools and run a tiny CUDA training smoke test")
    doctor.add_argument("--priors", choices=PRIOR_MODES, default="none", help="also check optional geometry setup")
    commit = sub.add_parser("commit", help="turn one video of a place into a commit")
    commit.add_argument("video", help="path to the video file")
    commit.add_argument("--name", required=True, help=f"the Commit_Name, matching {COMMIT_NAME.pattern}")
    commit.add_argument("--until", choices=["cameras"], help="stop after the cameras step (no training)")
    commit.add_argument("--priors", choices=PRIOR_MODES, default="none", help="optional depth or wall-refined geometry")
    commit.add_argument(
        "--preset",
        choices=list(PRESETS),
        default=DEFAULT_PRESET,
        help="frame cap / training steps / splat cap: fast 120/7k/1M, default 150/15k/1M, quality 200/30k/2M",
    )
    commit.add_argument(
        "--train-option",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="override one training setting, e.g. exposure_lr=0 or holdout_every=8 (repeatable)",
    )
    diff = sub.add_parser("diff", help="what changed between two completed commits")
    diff.add_argument("older", help="the older commit's name")
    diff.add_argument("newer", help="the newer commit's name")
    diff.add_argument("--redo-registration", action="store_true", help="solve the alignment again")
    diff.add_argument(
        "--repeat-before", metavar="COMMIT", help="check geometric changes against an aligned repeat of the older state"
    )
    diff.add_argument("--views", type=int, default=0, metavar="N", help="also render N check sheets (views/)")
    serve = sub.add_parser("serve", help="serve the API and web app on 127.0.0.1")
    gui = sub.add_parser("gui", help="serve the web app and open it in your browser")
    for command in (serve, gui):
        command.add_argument("--port", type=_port, default=8780, help="port on 127.0.0.1 (default 8780)")
        command.add_argument(
            "--max-jobs", type=_count, metavar="N", help="job limit including follow-up diffs (Modal default: 5)"
        )
    for command in (commit, diff, serve, gui):
        command.add_argument(
            "--local", action="store_true", help="use this machine for all steps (default in a project)"
        )
    log = sub.add_parser("log", help="a place's history, newest first, like `git log` (reads only)")
    log.add_argument("place", nargs="?", help="the place (default: every place)")
    show = sub.add_parser("show", help="one commit, or what changed in <older>..<newer>, like `git show` (reads only)")
    show.add_argument("target", help="a commit name, or <older>..<newer>")
    mcp = sub.add_parser("mcp", help="MCP server on stdio for Kiro and other agents (reads only)")
    mcp.add_argument(
        "--outputs", type=Path, metavar="DIR", help="the outputs folder (default: $REVENANT_OUTPUTS or ./outputs)"
    )
    fsck = sub.add_parser("fsck", help="check outputs/ for broken, stale or stray files, like `git fsck` (reads only)")
    fsck.add_argument("--verify-hashes", action="store_true", help="hash every clean splat against its check report")
    fsck.add_argument("--json", action="store_true", help="print the findings as JSON")
    fsck.add_argument("--outputs", type=Path, metavar="DIR", help="the outputs folder (default: ./outputs)")
    return parser


def _whole(text: str, low: int, high: int | None) -> int:
    try:
        value = int(text)
    except ValueError:
        value = None
    if value is None or value < low or (high is not None and value > high):
        span = f"{low}-{high}" if high is not None else f"{low} or more"
        raise argparse.ArgumentTypeError(f"expected a whole number {span}, got {text!r}")
    return value


def _port(text: str) -> int:
    return _whole(text, 0, 65535)


def _count(text: str) -> int:
    return _whole(text, 0, None)


def _modal_factory() -> ModalTool:
    """Imported here, never at module import time: only reached after the Spend_Gate passes."""
    from infra.modal.client import ModalClient

    return ModalClient()


def real_tools() -> Tools:
    """The real ffprobe, ffmpeg, COLMAP, child runner and (lazily) Modal client. `run_commit`
    points the decoder and child-runner logs into the Run_Folder."""
    return Tools(
        ffprobe=FfprobeTool(),
        decoder=FfmpegDecoder(),
        colmap=ColmapCli(),
        modal_factory=_modal_factory,
        child_runner=SubprocessChildRunner(),
    )


def _readable_file(path: Path) -> bool:
    if not path.is_file():
        return False
    try:
        with open(path, "rb") as f:
            f.read(1)
    except OSError:
        return False
    return True


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:  # usage line already printed to stderr (1.8)
        return exc.code if isinstance(exc.code, int) else EXIT_USAGE

    job_command = args.command in ("commit", "diff")
    serve_command = args.command in ("serve", "gui")
    try:
        with _terminate_as_interrupt(job_command or serve_command):
            return _dispatch(args)
    except (UsageError, OSError, ToolFailure) as exc:
        print(str(exc), file=sys.stderr)
        return EXIT_USAGE
    except KeyboardInterrupt:
        if not job_command:
            raise
        print(INTERRUPTED, file=sys.stderr)
        return EXIT_INTERRUPTED


@contextmanager
def _terminate_as_interrupt(active: bool) -> Iterator[None]:
    """Unwind CLI jobs and the server on termination, allowing cleanup after the first signal."""
    signals = [signal.SIGINT, signal.SIGTERM]
    if hasattr(signal, "SIGHUP"):
        signals.append(signal.SIGHUP)
    if not active or threading.current_thread() is not threading.main_thread():
        yield
        return

    def interrupt(signum: int, frame: object) -> None:
        for s in signals:
            signal.signal(s, signal.SIG_IGN)
        raise KeyboardInterrupt

    previous = {s: signal.signal(s, interrupt) for s in signals}
    try:
        yield
    finally:
        for s, handler in previous.items():
            signal.signal(s, handler)


def _dispatch(args: argparse.Namespace) -> int:
    if args.command == "init":
        return _init(args.directory, args.name)
    if args.command == "doctor":
        from infra.local import doctor

        doctor(args.priors)
        return 0
    override = os.environ.get(OUTPUTS_ENV)
    project = None if override or (args.command == "mcp" and args.outputs) else find_project(Path.cwd())
    root = Path(override).resolve() if override else (project.outputs if project else outputs_root())
    local = project is not None or getattr(args, "local", False)
    if args.command == "diff":
        return _diff(
            args.older,
            args.newer,
            args.redo_registration,
            args.views,
            root=root,
            local=local,
            repeat_before=args.repeat_before,
        )
    if args.command in ("serve", "gui"):
        from api.server import serve

        max_jobs = args.max_jobs if local or args.max_jobs is not None else 5
        if local or args.command == "gui":
            return serve(root, args.port, max_jobs, os.environ, local=local, open_browser=args.command == "gui")
        return serve(root, args.port, max_jobs, os.environ)
    if args.command in ("log", "show"):
        return _history(args.command, args.place if args.command == "log" else args.target, root)
    if args.command == "mcp":
        from api.mcp import serve_stdio

        return serve_stdio(args.outputs or root)
    if args.command == "fsck":
        from api.fsck import main as fsck  # lazy, like serve: reads only, exit 1 when it finds errors

        return fsck(args.outputs or root, verify_hashes=args.verify_hashes, as_json=args.json)
    return _commit(args, root, project, local=local)


def _init(directory: Path, name: str | None) -> int:
    from api import store
    from api.common import Conflict, NotFound

    project = init_project(directory, name)
    try:
        store.create_place(project.outputs, project.place)
    except Conflict:
        try:
            store.read_place(project.outputs, project.place)
        except NotFound as exc:
            raise UsageError(exc.message) from exc
    print(f"Revenant project {project.place!r} at {project.directory}")
    print("Run `revenant doctor` to check the workstation, or `revenant gui` to open the project.")
    return 0


def _commit(args: argparse.Namespace, root: Path, project: Project | None, *, local: bool) -> int:
    if COMMIT_NAME.fullmatch(args.name) is None:
        print(f"--name must match {COMMIT_NAME.pattern}, got {args.name!r}", file=sys.stderr)
        return EXIT_USAGE
    if NAME_JOIN in args.name:
        print(f"--name cannot hold {NAME_JOIN!r} (diff folders join two names), got {args.name!r}", file=sys.stderr)
        return EXIT_USAGE
    video = Path(args.video)
    if not _readable_file(video):
        print(f"cannot read video: {args.video}", file=sys.stderr)
        return EXIT_USAGE

    try:
        options = parse_train_options(args.train_option)
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return EXIT_USAGE
    settings = preset_settings(args.preset, prior_mode=args.priors, train_options=options)
    if REMOTE_CAMERAS and not local:
        code = _remote_cameras(video, args.name, root, settings.frames.frame_cap)
        if code is not None:
            return code
    req = RunRequest(
        video=video,
        video_arg=args.video,
        commit_name=args.name,
        until=args.until,
        local=local,
        preset=args.preset,
        train_options=tuple(args.train_option),
    )
    tools = real_tools()
    with _local_lock(root, local), _local_lock(root, local, f"commit-{args.name}"):
        if project:
            from api.common import UPLOADS_FOLDER

            upload = root / UPLOADS_FOLDER / args.name
            if upload.is_dir() and not (root / args.name / "report.json").is_file():
                if video.resolve().parent != upload.resolve():
                    raise UsageError(f"{args.name!r} is reserved for a video added through the web app")
        if local and args.until is None:
            from infra.local import check_cuda, geometry_weights, train

            print(f"Local GPU: {check_cuda()}", flush=True)
            if args.priors != "none":
                geometry_weights()
            tools.local_train = train
        outcome = run_commit(req, outputs_root=root, tools=tools, settings=settings, env=os.environ)
        if outcome.exit_code == 0 and project and args.until is None:
            from api import store
            from api.common import ApiError

            try:
                if store.place_of(root, args.name) is None:
                    store.add_commit(root, project.place, args.name, completed=True)
            except ApiError as exc:
                raise UsageError(f"Commit finished, but could not add it to {project.place!r}: {exc.message}") from exc
    for line in outcome.stdout:
        print(line)
    for line in outcome.stderr:
        print(line, file=sys.stderr)
    return outcome.exit_code


def _local_lock(root: Path, local: bool, name: str = "work"):
    return file_lock(root / "_locks" / name) if local and os.name == "posix" else nullcontext()


def _history(command: str, target: str | None, root: Path) -> int:
    """`revenant log [place]` and `revenant show <commit> | <older>..<newer>`: read-only, no Modal,
    no spend (spec place-history, Requirement 3). Exit 0 shown, 1 not found, 2 bad name or range."""
    from api import history, store
    from api.common import BadRequest, NotFound

    color = sys.stdout.isatty() and not os.environ.get("NO_COLOR")
    try:
        if command == "log":
            places = [target] if target is not None else [p["place"] for p in store.list_places(root)]
            if not places:
                print("No places yet. Create one in the web app (`revenant serve`) from finished commits.")
            texts = [history.format_log(history.place_log(root, p), color=color) for p in places]
            print("\n".join(texts), end="")
        elif history.RANGE_SEP in (target or ""):
            older, newer = history.parse_range(target)
            summary = history.change_summary(store.diff_report(root, older, newer))
            summary["older"], summary["newer"] = older, newer
            history.region_views(root, summary)  # adds each region's check sheets when the solve matches
            views = [diff_dir(root, older, newer) / "views" / v for v in summary["views"]]
            web = history.diff_web_url(older, newer) if summary["status"] == "diff" else None
            print(history.format_summary(summary, color=color, views=views, web_url=web), end="")
        else:
            print(history.format_commit(history.commit_card(root, target or ""), color=color), end="")
    except (BadRequest, ValueError) as exc:
        print(getattr(exc, "message", None) or str(exc), file=sys.stderr)
        return EXIT_USAGE
    except NotFound as exc:
        print(exc.message, file=sys.stderr)
        return 1
    return 0


def _remote_cameras(video: Path, name: str, root: Path, frame_cap: int) -> int | None:
    """Frames and cameras on Modal unless the local Run_Folder already holds them. None to go on."""
    paths = run_paths(root, name)
    sha = sha256_file(video)
    try:
        state = folder_state(paths, sha)
    except UsageError as exc:
        print(str(exc), file=sys.stderr)
        return EXIT_USAGE
    if state is FolderState.CAMERAS_DONE:
        return None
    if not approved(os.environ):
        print(f"frames and cameras run on Modal: set {ENV_VAR}=1, or pass --local to run them here")
        return EXIT_READY
    from infra.modal.client import remote_cameras

    paths.root.mkdir(parents=True, exist_ok=True)
    if read_report(paths) is None:
        # Keep the video's identity even if the download or a later reset of reports/ is interrupted.
        write_report(paths, Report(name, video.name, sha, started_at=utc_now()))
    for folder in (paths.frames, paths.match, paths.colmap, paths.scene, paths.reports):
        reset_dir(paths.root, folder)
    code, out, err = remote_cameras(video, name, sha, paths.root, frame_cap)
    if code != 0:
        for line in out:
            print(line)
        for line in err:
            print(line, file=sys.stderr)
        return code
    return None


def _diff(
    older: str,
    newer: str,
    redo_registration: bool,
    views: int,
    *,
    root: Path,
    local: bool,
    repeat_before: str | None = None,
) -> int:
    for name in (older, newer):
        if COMMIT_NAME.fullmatch(name) is None:
            print(f"commit names must match {COMMIT_NAME.pattern}, got {name!r}", file=sys.stderr)
            return EXIT_USAGE
    try:
        out_dir = diff_dir(root, older, newer)
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return EXIT_USAGE
    with _local_lock(root, local):
        return _compare(older, newer, redo_registration, views, root, out_dir, local=local, repeat_before=repeat_before)


def _repeat_placement(root: Path, older: str, newer: str, repeat: str, local: bool) -> dict:
    if repeat in (older, newer):
        raise UsageError("--repeat-before needs a third, independently filmed capture of the older state")
    try:
        folder = diff_dir(root, older, repeat)
    except ValueError as exc:
        raise UsageError(str(exc)) from exc
    reports = {name: read_report(run_paths(root, name)) or {} for name in (older, newer, repeat)}
    reference = reports[repeat]
    if reference.get("status") != "completed" or not reference.get("run_id"):
        raise UsageError(f"{repeat} is not a completed commit")
    if reference.get("video_sha256") in (reports[older].get("video_sha256"), reports[newer].get("video_sha256")):
        raise UsageError("--repeat-before needs a third, independently filmed capture of the older state")
    try:
        summary = json.loads((folder / "report.json").read_text())
        reg = summary["registration"]
        placed = summary["placed"]
        if (
            summary["backend"] == ("local" if local else "modal")
            and reg["ok"]
            and reg["placed"]
            and placed["reg_id"] == reg["reg_id"]
            and reg["older_run"] == reports[older]["run_id"]
            and reg["newer_run"] == reference["run_id"]
        ):
            return {
                "commit": repeat,
                "run_id": reference["run_id"],
                "reg_id": reg["reg_id"],
                "matrix": reg["matrix"],
                "joint_to_older": reg["joint_to_older"],
            }
    except (OSError, KeyError, ValueError, TypeError):
        pass
    raise UsageError(f"align the repeat capture on the same backend first with `revenant diff {older} {repeat}`")


def _compare(
    older: str,
    newer: str,
    redo_registration: bool,
    views: int,
    root: Path,
    out_dir: Path,
    *,
    local: bool,
    repeat_before: str | None = None,
) -> int:
    runs = {}
    for name in (older, newer):
        report = read_report(run_paths(root, name)) or {}
        if report.get("status") != "completed" or not report.get("run_id"):
            print(f"{name} is not a completed commit; run `revenant commit` for it first", file=sys.stderr)
            return EXIT_USAGE
        runs[name] = report["run_id"]
    repeat = _repeat_placement(root, older, newer, repeat_before, local) if repeat_before is not None else None
    if not local and not approved(os.environ):
        print(f"the diff runs on Modal: set {ENV_VAR}=1")
        return EXIT_READY
    older_root, newer_root = run_paths(root, older).root, run_paths(root, newer).root
    if local:
        from infra.local import local_diff as diff_backend
    else:
        from infra.modal.client import remote_diff as diff_backend

    out_dir.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    try:
        options = {"repeat_before": repeat} if repeat is not None else {}
        result = diff_backend(older_root, runs[older], newer_root, runs[newer], out_dir, redo_registration, **options)
    except Exception as exc:
        if not local:
            raise
        print(f"Local diff failed: {exc}", file=sys.stderr)
        return 1
    reg, diff = result["registration"], result["diff"]
    placed = out_dir / "placed.json"
    summary = {
        "older": older,
        "newer": newer,
        "older_run": runs[older],
        "newer_run": runs[newer],
        "backend": "local" if local else "modal",
        "status": "diff" if diff.get("ok") else "no_diff",
        "reason": None if diff.get("ok") else (diff.get("reason") or reg.get("reason")),
        "seconds": time.monotonic() - start,
        "registration": {k: v for k, v in reg.items() if k != "commands"},
        "placed": json.loads(placed.read_text()) if placed.is_file() and reg.get("ok") else None,
        "counts": diff.get("counts", {}),
        "views": [],
    }
    if repeat is not None:
        summary["repeat_before"] = repeat
    atomic_write_json(out_dir / "report.json", json.loads(json.dumps(summary, default=str)))
    if not diff.get("ok"):
        print(f"no diff: {summary['reason']}")
        print(f"report: {(out_dir / 'report.json').absolute()}")
        return 1
    if views > 0:
        try:
            if local:
                from infra.local import local_render_views

                rendered = local_render_views(older_root, out_dir, views)
            else:
                from infra.modal.client import remote_render_views

                rendered = remote_render_views(older, runs[older], newer, out_dir, views)
        except Exception as exc:
            print(f"check sheets unavailable ({type(exc).__name__}); the 3D diff is ready", file=sys.stderr)
        else:
            summary["views"] = [p.name for p in rendered]
            atomic_write_json(out_dir / "report.json", json.loads(json.dumps(summary, default=str)))
            for path in rendered:
                print(f"view: {path.absolute()}")
    c = summary["counts"]
    print(f"diff: {(out_dir / 'diff.ply').absolute()}")
    print(
        f"added: {c['added']}, removed: {c['removed']}, unfilmed: {c['unfilmed']}, "
        f"regions: {c['region_counts']}, same surface {c['same_share']:.0%}"
    )
    if c.get("alignment_uncertain"):
        fine = c.get("fine_alignment", {})
        moved = sum(v * v for v in fine.get("shift", [0, 0, 0])) ** 0.5
        print(
            "warning: the two commits did not line up well (fine alignment moved the newer one "
            f"{moved:.3g} units, {fine.get('turn_deg', 0):.1f} degrees); "
            "changes may be missed or invented. Film both videos along the same path."
        )
    print(f"report: {(out_dir / 'report.json').absolute()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
