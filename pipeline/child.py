"""Entry point of the clean and check child processes (Requirements 13.11, 13.16, 14.10, 14.11).

    python -m pipeline.child {clean|check} <run_root> [--simulated]

Each step runs in a fresh process, so the peak resident memory it records belongs to that
step alone (design: "Peak memory of a child process"). The child writes its own Step_Report.
Exit codes: 0 success, 1 a Stage_Error recorded in the Step_Report, 70 any other error.
It holds no Modal client and imports nothing from `infra/`.
"""

from __future__ import annotations

import argparse
import dataclasses
import importlib.metadata
import resource
import sys
import time
import traceback
from collections.abc import Sequence
from pathlib import Path

from pipeline.cleanup import clean_splat
from pipeline.errors import StageError
from pipeline.paths import RunPaths, run_paths
from pipeline.reports import (
    StepReport,
    finish_step_report,
    new_step_report,
    read_report,
    write_step_report,
)
from pipeline.settings import Settings, settings_dict
from pipeline.splat_check import check_error, check_splat
from pipeline.splat_view import view_copy_report
from pipeline.tools import KDTreeFactory, scipy_kdtree

EXIT_OK = 0
EXIT_STAGE_ERROR = 1
EXIT_OTHER = 70  # EX_SOFTWARE


def peak_rss_bytes() -> int:
    """Peak resident memory of this process. ru_maxrss is bytes on macOS and KiB on Linux."""
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(r) if sys.platform == "darwin" else int(r) * 1024


def _versions() -> dict[str, str]:
    """Library versions, read from package metadata so that nothing extra is imported."""
    out = {"python": sys.version.split()[0]}
    for name in ("numpy", "scipy"):
        try:
            out[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            pass
    return out


def _video_sha(paths: RunPaths) -> str:
    report = read_report(paths)
    sha = report.get("video_sha256") if report else None
    return sha if isinstance(sha, str) else ""


def _run_clean(paths: RunPaths, settings: Settings, factory: KDTreeFactory, report: StepReport) -> None:
    s = settings.clean
    report.settings = settings_dict(s)
    report.inputs = {"trained": "splat/trained.ply", "scene_sparse": "scene/sparse/0"}
    report.memory_budget_bytes = s.memory_budget_bytes
    counts = clean_splat(paths.trained, paths.clean, s, factory, scene_dir=paths.scene)
    report.counts.update(dataclasses.asdict(counts))
    # The web viewer's SOG copy (T19), best effort: never fails the clean step.
    report.counts["view_copy"] = view_copy_report(paths.clean)


def _run_check(paths: RunPaths, settings: Settings, factory: KDTreeFactory, report: StepReport) -> None:
    s = settings.check
    report.settings = settings_dict(s)
    report.inputs = {"clean": "splat/clean.ply", "scene_sparse": "scene/sparse/0"}
    report.memory_budget_bytes = s.memory_budget_bytes
    result = check_splat(paths.clean, paths.scene_sparse, s, factory)
    report.counts.update(
        ok=result.ok,
        reasons=list(result.reasons),
        gaussians=result.gaussians,
        sh_degree=result.sh_degree,
        sha256=result.sha256,
        size_bytes=result.size_bytes,
        missing=list(result.missing),
    )
    if not result.ok:
        raise check_error(result)


_STEPS = {"clean": _run_clean, "check": _run_check}


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m pipeline.child")
    p.add_argument("step", choices=tuple(_STEPS))
    p.add_argument("run_root", type=Path)
    p.add_argument("--simulated", action="store_true")
    return p


def main(
    argv: Sequence[str],
    *,
    settings: Settings | None = None,
    kdtree_factory: KDTreeFactory | None = None,
) -> int:
    """Run one step and write its Step_Report. `settings` and `kdtree_factory` are for
    in-process tests; the real child uses the defaults and scipy's KD-tree."""
    try:
        args = _parser().parse_args(list(argv))
    except SystemExit:
        return EXIT_OTHER
    try:
        root = Path(args.run_root)
        paths = run_paths(root.parent, root.name)
    except ValueError as exc:
        print(f"{args.step}: {exc}", file=sys.stderr)
        return EXIT_OTHER

    settings = settings or Settings()
    factory = kdtree_factory or scipy_kdtree
    simulated = bool(args.simulated or getattr(factory, "simulated", False))
    start = time.monotonic()
    try:
        report = new_step_report(args.step, simulated, video_sha256=_video_sha(paths))
        report.versions = _versions()
    except Exception:
        traceback.print_exc()
        return EXIT_OTHER

    status, error, code = "success", None, EXIT_OK
    try:
        _STEPS[args.step](paths, settings, factory, report)
    except StageError as exc:
        status, error, code = "failed", exc, EXIT_STAGE_ERROR
        print(f"{exc.stage}: {exc.description}", file=sys.stderr)
    except Exception as exc:
        status, error, code = "failed", exc, EXIT_OTHER
        traceback.print_exc()

    peak = peak_rss_bytes()
    report.peak_rss_bytes = peak
    if report.memory_budget_bytes is not None:
        report.counts["over_budget"] = peak > report.memory_budget_bytes
    try:
        finish_step_report(report, status=status, seconds=time.monotonic() - start, error=error)  # type: ignore[arg-type]
        write_step_report(paths, report)
    except Exception:
        traceback.print_exc()
        return EXIT_OTHER
    return code


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
