"""Whether a commit can serve as the repeat capture of a diff (`revenant diff --repeat-before`).

A repeat is a third, independently filmed capture of the older state, already aligned to the
older commit by `revenant diff <older> <repeat>` on the same backend (docs/registration-and-diff.md).
The CLI and the API (`POST /diffs` with `repeat_before`, docs/api.md) refuse the same selections
with the same messages before anything is queued or spent. Only local files are read: the
commits' report.json and the alignment's report.json, registration.json and, for the local
backend, its cached placed splat. Stdlib only.
"""

from __future__ import annotations

import json
from pathlib import Path

from pipeline.colmap_io import REQUIRED_FILES
from pipeline.paths import diff_dir, run_paths
from pipeline.reports import read_report

BACKENDS = ("modal", "local")
TRANSFORMS = ("matrix", "joint_to_older")
INDEPENDENT = "--repeat-before needs a third, independently filmed capture of the older state"

# Refusal codes; the API returns them in the error message and the candidate list (docs/api.md).
SAME_CAPTURE = "same_capture"  # the repeat is the older or newer commit, or a copy of its video
BAD_NAME = "bad_name"  # the names cannot form the alignment folder <older>__<repeat>
MISSING = "missing"  # no commit report for the repeat
NOT_COMPLETED = "not_completed"
NOT_ALIGNED = "not_aligned"  # no alignment summary, or the alignment did not place the repeat
OTHER_BACKEND = "other_backend"  # aligned, but on the other backend
STALE = "stale_alignment"  # aligned from earlier runs, or its cached placement changed


class RepeatRefused(ValueError):
    """A repeat capture that cannot be used; `code` is one of the refusal codes above."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


def _read_object(path: Path) -> dict:
    try:
        data = json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def align_command(older: str, repeat: str, backend: str) -> str:
    return f"revenant diff {older} {repeat}" + (" --local" if backend == "local" else "")


def local_placement_cached(folder: Path, reg_id: str) -> bool:
    """The local backend's cached placement of the alignment in `folder` is complete and belongs
    to registration `reg_id` (infra/local.py reads it from `_local/placed`)."""
    cache = Path(folder) / "_local"
    placed = cache / "placed"
    sparse = placed / "scene" / "sparse" / "0"
    return (
        _read_object(cache / "placed.json").get("reg_id") == reg_id
        and (placed / "clean.ply").is_file()
        and all((sparse / entry).is_file() for entry in REQUIRED_FILES)
    )


def repeat_placement(root: Path, older: str, newer: str, repeat: str, backend: str) -> dict:
    """The `repeat_before` metadata a diff of `older` -> `newer` on `backend` records for `repeat`:
    {"commit", "run_id", "reg_id", "matrix", "joint_to_older"}. Raises RepeatRefused otherwise."""
    if backend not in BACKENDS:
        raise ValueError(f"backend must be one of {BACKENDS}, got {backend!r}")
    if repeat in (older, newer):
        raise RepeatRefused(SAME_CAPTURE, INDEPENDENT)
    try:
        folder = diff_dir(root, older, repeat)
    except ValueError as exc:
        raise RepeatRefused(BAD_NAME, str(exc)) from None
    reports = {}
    for name in (older, newer, repeat):
        try:
            reports[name] = read_report(run_paths(root, name)) or {}
        except ValueError as exc:
            raise RepeatRefused(BAD_NAME, str(exc)) from None
    reference = reports[repeat]
    if not reference:
        raise RepeatRefused(MISSING, f"{repeat} is not a completed commit: it has no report in outputs/")
    if reference.get("status") != "completed" or not reference.get("run_id"):
        raise RepeatRefused(NOT_COMPLETED, f"{repeat} is not a completed commit")
    shas = {reports[older].get("video_sha256"), reports[newer].get("video_sha256")} - {None, ""}
    if reference.get("video_sha256") in shas:
        raise RepeatRefused(SAME_CAPTURE, INDEPENDENT)

    align = align_command(older, repeat, backend)
    summary = {} if folder.is_symlink() else _read_object(folder / "report.json")
    if not summary:
        raise RepeatRefused(NOT_ALIGNED, f"align the repeat capture on the same backend first with `{align}`")
    if summary.get("backend") != backend:
        other = summary.get("backend") if summary.get("backend") in BACKENDS else "another backend"
        raise RepeatRefused(
            OTHER_BACKEND,
            f"{older} -> {repeat} was aligned on {other}, but this diff runs on {backend}; "
            f"align the repeat capture on {backend} first with `{align}`",
        )
    reg: dict = summary["registration"] if isinstance(summary.get("registration"), dict) else {}
    placed: dict = summary["placed"] if isinstance(summary.get("placed"), dict) else {}
    reg_id = reg.get("reg_id")
    if (
        reg.get("ok") is not True
        or not reg.get("placed")
        or not isinstance(reg_id, str)
        or placed.get("reg_id") != reg_id
        or not all(isinstance(reg.get(key), list) for key in TRANSFORMS)
    ):
        raise RepeatRefused(
            NOT_ALIGNED,
            f"the alignment {older} -> {repeat} did not place the repeat capture; "
            f"a repeat needs a successful alignment (`{align}`)",
        )
    if reg.get("older_run") != reports[older].get("run_id") or reg.get("newer_run") != reference["run_id"]:
        raise RepeatRefused(
            STALE,
            f"the alignment {older} -> {repeat} was made from earlier runs of these commits; "
            f"align again with `{align}`",
        )
    if backend == "local":
        cached = local_placement_cached(folder, reg_id)
    else:
        # A stopped Modal rerun can leave a new registration beside the old summary.
        latest = _read_object(folder / "registration.json")
        cached = not latest or (
            latest.get("reg_id") == reg_id and all(latest.get(key) == reg[key] for key in TRANSFORMS)
        )
    if not cached:
        raise RepeatRefused(
            STALE,
            f"the cached {backend} placement of {repeat} is missing or has changed; align again with `{align}`",
        )
    return {
        "commit": repeat,
        "run_id": reference["run_id"],
        "reg_id": reg_id,
        "matrix": reg["matrix"],
        "joint_to_older": reg["joint_to_older"],
    }


def repeat_candidates(root: Path, older: str, newer: str, names: list[str], backend: str) -> list[dict]:
    """For each of `names` other than `older` and `newer`: {"commit", "eligible", "code", "reason"}
    (code and reason null when eligible). Never raises RepeatRefused."""
    out = []
    for name in names:
        if name in (older, newer):
            continue
        try:
            repeat_placement(root, older, newer, name, backend)
        except RepeatRefused as exc:
            out.append({"commit": name, "eligible": False, "code": exc.code, "reason": exc.message})
        else:
            out.append({"commit": name, "eligible": True, "code": None, "reason": None})
    return out
