"""The command line: `revenant commit <video> --name <commit> [--until cameras] [--local]`,
`revenant diff <older> <newer>` and `revenant serve [--port 8780] [--max-jobs 5]`, plus the
read-only history commands `revenant log [place]`, `revenant show <commit> | <older>..<newer>`
and `revenant mcp` (spec place-history).

Frames and cameras run on Modal by default (AGENTS.md rule 3: heavy work stays off the Mac);
`--local` runs them here with the local ffmpeg and COLMAP. The diff (registration + change
detection) always runs on Modal.

Requirements 1.2-1.6, 1.8, 1.9. The name and the video path are checked before any folder
is created. This is the one place in `pipeline/` that reaches into `infra/`: the Modal
factory imports `infra.modal.client` lazily, and only `run_commit` calls the factory, after
the Spend_Gate has passed. `serve` imports `api.server` lazily too (docs/api.md).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections.abc import Sequence
from pathlib import Path

from pipeline.errors import UsageError
from pipeline.fsutil import atomic_write_json, reset_dir, sha256_file
from pipeline.paths import COMMIT_NAME, NAME_JOIN, diff_dir, outputs_root, run_paths
from pipeline.reports import read_report
from pipeline.run import FolderState, RunRequest, folder_state, run_commit
from pipeline.settings import PRIOR_MODES, Settings, TrainSettings
from pipeline.spend_gate import ENV_VAR, approved
from pipeline.tools import ColmapCli, FfmpegDecoder, FfprobeTool, ModalTool, SubprocessChildRunner, Tools

EXIT_USAGE = 2
EXIT_READY = 3
REMOTE_CAMERAS = True  # tests turn this off and use fakes locally


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="revenant", description="Revenant: git for places.")
    sub = parser.add_subparsers(dest="command", required=True, metavar="command")
    commit = sub.add_parser("commit", help="turn one video of a place into a commit")
    commit.add_argument("video", help="path to the video file")
    commit.add_argument("--name", required=True, help=f"the Commit_Name, matching {COMMIT_NAME.pattern}")
    commit.add_argument("--until", choices=["cameras"], help="stop after the cameras step (no training)")
    commit.add_argument("--local", action="store_true", help="run frames and cameras on this machine, not Modal")
    commit.add_argument("--priors", choices=PRIOR_MODES, default="none", help="optional depth or wall-refined geometry")
    diff = sub.add_parser("diff", help="what changed between two completed commits (runs on Modal)")
    diff.add_argument("older", help="the older commit's name")
    diff.add_argument("newer", help="the newer commit's name")
    diff.add_argument("--redo-registration", action="store_true", help="solve the alignment again")
    diff.add_argument("--views", type=int, default=0, metavar="N", help="also render N check sheets (views/)")
    serve = sub.add_parser("serve", help="serve the API on 127.0.0.1")
    serve.add_argument("--port", type=_port, default=8780, help="port on 127.0.0.1 (default 8780)")
    serve.add_argument(
        "--max-jobs", type=_count, default=5, metavar="N", help="jobs this server accepts, follow-up diffs included"
    )
    log = sub.add_parser("log", help="a place's history, newest first, like `git log` (reads only)")
    log.add_argument("place", nargs="?", help="the place (default: every place)")
    show = sub.add_parser("show", help="one commit, or what changed in <older>..<newer>, like `git show` (reads only)")
    show.add_argument("target", help="a commit name, or <older>..<newer>")
    mcp = sub.add_parser("mcp", help="MCP server on stdio for Kiro and other agents (reads only)")
    mcp.add_argument(
        "--outputs", type=Path, metavar="DIR", help="the outputs folder (default: $REVENANT_OUTPUTS or ./outputs)"
    )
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

    if args.command == "diff":
        return _diff(args.older, args.newer, args.redo_registration, args.views)
    if args.command == "serve":
        from api.server import serve  # lazy: no `api` import for the other commands

        return serve(outputs_root(), args.port, args.max_jobs, os.environ)
    if args.command in ("log", "show"):
        return _history(args.command, args.place if args.command == "log" else args.target)
    if args.command == "mcp":
        from api.mcp import serve_stdio  # lazy, like serve: stdout carries only the protocol

        root = args.outputs or (Path(os.environ["REVENANT_OUTPUTS"]) if os.environ.get("REVENANT_OUTPUTS") else None)
        return serve_stdio(root or outputs_root())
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

    if REMOTE_CAMERAS and not args.local:
        code = _remote_cameras(video, args.name)
        if code is not None:
            return code
    req = RunRequest(video=video, video_arg=args.video, commit_name=args.name, until=args.until)
    settings = Settings(train=TrainSettings(prior_mode=args.priors))
    outcome = run_commit(req, outputs_root=outputs_root(), tools=real_tools(), settings=settings, env=os.environ)
    for line in outcome.stdout:
        print(line)
    for line in outcome.stderr:
        print(line, file=sys.stderr)
    return outcome.exit_code


def _history(command: str, target: str | None) -> int:
    """`revenant log [place]` and `revenant show <commit> | <older>..<newer>`: read-only, no Modal,
    no spend (spec place-history, Requirement 3). Exit 0 shown, 1 not found, 2 bad name or range."""
    from api import history, store  # lazy: `revenant commit` never imports `api`
    from api.common import BadRequest, NotFound

    root = outputs_root()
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


def _remote_cameras(video: Path, name: str) -> int | None:
    """Frames and cameras on Modal unless the local Run_Folder already holds them. None to go on."""
    paths = run_paths(outputs_root(), name)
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
    for folder in (paths.frames, paths.match, paths.colmap, paths.scene, paths.reports):
        reset_dir(paths.root, folder)
    code, out, err = remote_cameras(video, name, sha, paths.root)
    if code != 0:
        for line in out:
            print(line)
        for line in err:
            print(line, file=sys.stderr)
        return code
    return None


def _diff(older: str, newer: str, redo_registration: bool = False, views: int = 0) -> int:
    for name in (older, newer):
        if COMMIT_NAME.fullmatch(name) is None:
            print(f"commit names must match {COMMIT_NAME.pattern}, got {name!r}", file=sys.stderr)
            return EXIT_USAGE
    try:
        out_dir = diff_dir(outputs_root(), older, newer)
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return EXIT_USAGE
    runs = {}
    for name in (older, newer):
        report = read_report(run_paths(outputs_root(), name)) or {}
        if report.get("status") != "completed" or not report.get("run_id"):
            print(f"{name} is not a completed commit; run `revenant commit` for it first", file=sys.stderr)
            return EXIT_USAGE
        runs[name] = report["run_id"]
    if not approved(os.environ):
        print(f"the diff runs on Modal: set {ENV_VAR}=1")
        return EXIT_READY
    from infra.modal.client import remote_diff

    out_dir.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    result = remote_diff(
        run_paths(outputs_root(), older).root,
        runs[older],
        run_paths(outputs_root(), newer).root,
        runs[newer],
        out_dir,
        redo_registration,
    )
    reg, diff = result["registration"], result["diff"]
    placed = out_dir / "placed.json"
    summary = {
        "older": older,
        "newer": newer,
        "older_run": runs[older],
        "newer_run": runs[newer],
        "status": "diff" if diff.get("ok") else "no_diff",
        "reason": None if diff.get("ok") else (diff.get("reason") or reg.get("reason")),
        "seconds": time.monotonic() - start,
        "registration": {k: v for k, v in reg.items() if k != "commands"},
        "placed": json.loads(placed.read_text()) if placed.is_file() and reg.get("ok") else None,
        "counts": diff.get("counts", {}),
        "views": [],
    }
    atomic_write_json(out_dir / "report.json", json.loads(json.dumps(summary, default=str)))
    if not diff.get("ok"):
        print(f"no diff: {summary['reason']}")
        print(f"report: {(out_dir / 'report.json').absolute()}")
        return 1
    if views > 0:
        from infra.modal.client import remote_render_views

        try:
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
    print(f"report: {(out_dir / 'report.json').absolute()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
