"""Places, commits and diffs on disk under outputs/ (docs/api.md: Storage, Shapes, Modules).

Every function takes `root`, the outputs folder, and raises `api.common` errors. Names are
checked with `check_name` (BadRequest) before any path is built from them. Place manifests
(`root/_places/<place>.json`) are written with `atomic_write_json`, and every read-modify-write
of a manifest is serialized across writers. Reads take no lock: a manifest is
always replaced whole, so a reader sees the old or the new file, never half of one.

A manifest is valid when it is a JSON object whose "place" equals its file name, whose
"created_at" is a string and whose "commits" is a list of distinct Commit_Names. Anything
else is treated as damaged: `list_places` and `place_of` skip it, `read_place`, `add_commit`
and `remove_commit` answer NotFound (the message names the damaged file), and `create_place`
answers Conflict instead of overwriting it.
"""

from __future__ import annotations

import json
import os
import re
import threading
from collections.abc import Sequence
from contextlib import nullcontext
from pathlib import Path

import numpy as np

from api.common import (
    DIFF_FILES,
    DIFF_VIEW_FILES,
    PLACES_FOLDER,
    UPLOADS_FOLDER,
    VIDEO_EXTENSIONS,
    BadRequest,
    Conflict,
    Forbidden,
    NotFound,
    check_name,
)
from pipeline.colmap_io import REQUIRED_FILES, read_model
from pipeline.fsutil import atomic_write_json, file_lock, inside
from pipeline.paths import COMMIT_NAME, DIFFS_FOLDER, NAME_JOIN, STEPS, diff_dir
from pipeline.reports import utc_now
from pipeline.scene import camera_centres, quat_to_rotation

MAX_POINTS = 60_000  # sparse points sent to the viewer; more are subsampled with a fixed seed
SUMMARY_FIELDS = ("run_id", "started_at", "finished_at", "cleaned_gaussians", "video_name", "failure")
DIFF_COUNT_FIELDS = ("added", "removed", "unfilmed", "same_share", "region_counts")

# Files a client may fetch from a commit folder or a diff folder. ASCII only, no extra segments.
_IMAGE = r"[A-Za-z0-9][A-Za-z0-9_.-]{0,250}\.(?:jpg|jpeg|png)"
_COMMIT_FILE = re.compile(
    rf"splat/clean\.(?:ply|sog)|scene/images/{_IMAGE}|frames/{_IMAGE}"
    rf"|reports/(?:{'|'.join(map(re.escape, STEPS))})\.json"
)
_VIEW_NAME = re.compile(r"[0-9]{1,12}\.png")
_DIFF_FILE = re.compile(rf"(?:{'|'.join(map(re.escape, DIFF_FILES + DIFF_VIEW_FILES))})|views/[0-9]{{1,12}}\.png")


def fresh_view(ply: Path) -> bool:
    """True when the SOG viewing copy next to `ply` (same stem) is there and not older than it:
    a copy of an earlier splat is never offered for a new one."""
    sog = ply.with_suffix(".sog")
    try:
        return sog.is_file() and ply.is_file() and sog.stat().st_mtime_ns >= ply.stat().st_mtime_ns
    except OSError:
        return False


_LOCK = threading.Lock()


# --- helpers -------------------------------------------------------------------------------------


def _read_json(path: Path) -> dict | None:
    """The JSON object in `path`; None when it is missing, unreadable, not JSON or not an object."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):  # UnicodeDecodeError and JSONDecodeError are ValueErrors
        return None
    return data if isinstance(data, dict) else None


def _manifest_path(root: Path, place: str) -> Path:
    return Path(root) / PLACES_FOLDER / f"{place}.json"


def _manifest_lock(root: Path):
    return file_lock(Path(root) / "_locks" / "places") if os.name == "posix" else nullcontext()


def _valid_manifest(data: dict | None, place: str) -> bool:
    if data is None or data.get("place") != place or not isinstance(data.get("created_at"), str):
        return False
    commits = data.get("commits")
    if not isinstance(commits, list):
        return False
    names_ok = all(isinstance(c, str) and COMMIT_NAME.fullmatch(c) for c in commits)
    return names_ok and len(set(commits)) == len(commits)


def _load_manifest(root: Path, place: str) -> dict:
    """The valid manifest of `place` (name already checked); NotFound when missing or damaged."""
    path = _manifest_path(root, place)
    if not path.exists():
        raise NotFound(f"place {place!r} not found")
    data = _read_json(path)
    if not _valid_manifest(data, place):
        raise NotFound(f"place {place!r} not found: its manifest {PLACES_FOLDER}/{place}.json is damaged")
    return data


def _manifests(root: Path) -> list[dict]:
    """Every valid manifest under `root/_places`, sorted by place name."""
    folder = Path(root) / PLACES_FOLDER
    if not folder.is_dir():
        return []
    out = []
    for path in sorted(folder.iterdir()):
        place = path.name[: -len(".json")] if path.name.endswith(".json") else ""
        if COMMIT_NAME.fullmatch(place) and path.is_file():
            data = _read_json(path)
            if _valid_manifest(data, place):
                out.append(data)
    return out


def _commit_places(root: Path) -> dict[str, str]:
    """Commit name -> its place, from every valid manifest (the first place by name wins)."""
    out: dict[str, str] = {}
    for m in _manifests(root):
        for c in m["commits"]:
            out.setdefault(c, m["place"])
    return out


def _place_item(m: dict) -> dict:
    commits = list(m["commits"])
    base = commits[0] if commits else None
    return {"place": m["place"], "created_at": m["created_at"], "base": base, "commits": commits}


def _summary(root: Path, name: str, place: str | None) -> dict:
    folder = Path(root) / name
    report = _read_json(folder / "report.json")
    out: dict = {"name": name, "place": place, "status": "pending", "has_splat": False, "has_view": False}
    out.update(dict.fromkeys(SUMMARY_FIELDS))
    if report is not None:
        status = report.get("status")
        out["status"] = status if isinstance(status, str) else "pending"
        out["has_splat"] = (folder / "splat" / "clean.ply").is_file()
        out["has_view"] = fresh_view(folder / "splat" / "clean.ply")
        out.update({k: report.get(k) for k in SUMMARY_FIELDS})
    return out


def _diff_folder(root: Path, older: str, newer: str) -> Path:
    check_name("older", older)
    check_name("newer", newer)
    try:
        return diff_dir(root, older, newer)
    except ValueError as exc:
        raise BadRequest(str(exc)) from None


def _diff_summary(folder: Path, report: dict, older: str, newer: str) -> dict:
    counts = report.get("counts")
    counts = counts if isinstance(counts, dict) else {}
    return {
        "older": older,
        "newer": newer,
        "status": report.get("status"),
        "reason": report.get("reason"),
        "seconds": report.get("seconds"),
        "has_ply": (folder / "diff.ply").is_file(),
        "counts": {k: counts.get(k) for k in DIFF_COUNT_FIELDS},
        "repeat_before": _repeat_name(report),
    }


def _repeat_name(report: dict) -> str | None:
    """The repeat capture a diff was checked against; None for two-capture diffs and old reports."""
    rb = report.get("repeat_before")
    name = rb.get("commit") if isinstance(rb, dict) else None
    return name if isinstance(name, str) and COMMIT_NAME.fullmatch(name) else None


def _names_other_pair(report: dict, older: str, newer: str) -> bool:
    """True when the report names a different pair than its folder was looked up by. Folder names
    are ambiguous ("a__x__b" is both a__x -> b and a -> x__b); the report's fields decide. A report
    without the fields is taken at its folder's word."""
    return any(key in report and report[key] != want for key, want in (("older", older), ("newer", newer)))


def _diff_report(root: Path, older: str, newer: str) -> tuple[Path, dict]:
    folder = _diff_folder(root, older, newer)
    report = _read_json(folder / "report.json")
    if report is None or _names_other_pair(report, older, newer):
        raise NotFound(f"no diff of {older!r} and {newer!r}")
    return folder, report


def _allowed_file(base: Path, rel: object, pattern: re.Pattern[str], what: str) -> Path:
    """`base/rel` resolved, when `rel` matches `pattern` and the file exists inside `base`."""
    if not isinstance(rel, str) or pattern.fullmatch(rel) is None:
        raise NotFound(f"{what} has no file {rel!r} to serve")
    try:
        target = inside(base, base / rel)
    except ValueError:
        raise Forbidden(f"{what}: {rel} points outside its folder") from None
    if not target.is_file():
        raise NotFound(f"{what} has no file {rel!r}")
    return target


# --- places --------------------------------------------------------------------------------------


def list_places(root: Path) -> list[dict]:
    """place_item of every place with a valid manifest, by place name. Damaged manifests are skipped."""
    return [_place_item(m) for m in _manifests(root)]


def read_place(root: Path, place: str) -> dict:
    """place_detail: commits as commit_summary (without "job", the app adds it) in manifest order,
    and diff_summary of every pair (older before newer in the manifest) whose diff report exists.

    BadRequest for a bad name; NotFound when the manifest is missing or damaged."""
    check_name("place", place)
    m = _load_manifest(root, place)
    commits = m["commits"]
    diffs = []
    for i, older in enumerate(commits):
        for newer in commits[i + 1 :]:
            if NAME_JOIN in older or NAME_JOIN in newer:
                continue  # such a pair cannot be diffed (pipeline.paths.diff_dir)
            folder = diff_dir(root, older, newer)
            report = _read_json(folder / "report.json")
            if report is not None and not _names_other_pair(report, older, newer):
                diffs.append(_diff_summary(folder, report, older, newer))
    detail = _place_item(m)
    detail["commits"] = [_summary(root, c, place) for c in commits]
    detail["diffs"] = diffs
    return detail


def create_place(root: Path, place: str, commits: Sequence[str] = ()) -> dict:
    """A new place, adopting `commits` (oldest first) that are completed and in no other place.

    BadRequest: bad place or commit name, `commits` not a list, a commit listed twice, or a
    commit without a report.json whose status is "completed". Conflict: the place exists (a
    damaged manifest counts, it is never overwritten) or a commit belongs to another place."""
    check_name("place", place)
    if not isinstance(commits, list | tuple):
        raise BadRequest("commits must be a list of commit names")
    names = [check_name("commit", c) for c in commits]
    if len(set(names)) != len(names):
        dup = next(c for c in names if names.count(c) > 1)
        raise BadRequest(f"commit {dup!r} is listed more than once")
    path = _manifest_path(root, place)
    with _LOCK, _manifest_lock(root):
        if path.exists():
            raise Conflict(f"place {place!r} already exists")
        for c in names:
            report = _read_json(Path(root) / c / "report.json")
            if report is None or report.get("status") != "completed":
                raise BadRequest(f"{c!r} is not a completed commit")
        taken = _commit_places(root)
        for c in names:
            if c in taken:
                raise Conflict(f"commit {c!r} already belongs to place {taken[c]!r}")
        atomic_write_json(path, {"place": place, "created_at": utc_now(), "commits": names})
    return read_place(root, place)


def add_commit(root: Path, place: str, commit: str, *, completed: bool = False) -> dict:
    """Append an upload reservation or attach a finished CLI commit."""
    check_name("place", place)
    with _LOCK, _manifest_lock(root):
        m = _load_manifest(root, place)
        check_name("commit", commit)
        taken = _commit_places(root)
        if completed and taken.get(commit) == place:
            return read_place(root, place)
        if commit in taken:
            raise Conflict(f"commit {commit!r} already belongs to place {taken[commit]!r}")
        folder = Path(root) / commit
        if completed:
            report = _read_json(folder / "report.json")
            if not report or report.get("status") != "completed":
                raise BadRequest(f"{commit!r} is not a completed commit")
        elif folder.exists() or folder.is_symlink():
            raise Conflict(f"commit name {commit!r} is already used by outputs/{commit}")
        m["commits"] = [*m["commits"], commit]
        atomic_write_json(_manifest_path(root, place), m)
    return read_place(root, place)


def remove_commit(root: Path, place: str, commit: str) -> dict:
    """Take `commit` out of the manifest of `place`. Its outputs are never deleted.

    NotFound: no such place, or the commit is not in it. BadRequest: a bad name."""
    check_name("place", place)
    check_name("commit", commit)
    with _LOCK, _manifest_lock(root):
        m = _load_manifest(root, place)
        if commit not in m["commits"]:
            raise NotFound(f"commit {commit!r} is not in place {place!r}")
        m["commits"] = [c for c in m["commits"] if c != commit]
        atomic_write_json(_manifest_path(root, place), m)
    return read_place(root, place)


def place_of(root: Path, commit: str) -> str | None:
    """The place whose valid manifest lists `commit`, or None."""
    check_name("commit", commit)
    return _commit_places(root).get(commit)


# --- commits -------------------------------------------------------------------------------------


def commit_summary(root: Path, name: str) -> dict:
    """commit_summary of `name`; never NotFound. Without a report.json that holds a JSON object,
    status is "pending", has_splat false and the Report fields null. A Report whose status is
    null (run in progress) also reads "pending". BadRequest for a bad name."""
    check_name("commit", name)
    return _summary(root, name, place_of(root, name))


def list_commits(root: Path) -> list[dict]:
    """commit_summary of every folder `root/<Commit_Name>` holding a valid report.json, plus the
    commits named in place manifests that have none yet ("pending"), by name, each once."""
    root = Path(root)
    places = _commit_places(root)
    names = set(places)
    for d in root.iterdir() if root.is_dir() else []:
        if COMMIT_NAME.fullmatch(d.name) and d.is_dir() and _read_json(d / "report.json") is not None:
            names.add(d.name)
    return [_summary(root, n, places.get(n)) for n in sorted(names)]


def commit_report(root: Path, name: str) -> dict:
    """report.json with step seconds filled from reports/<step>.json for reused steps (marked
    `from_earlier_run`), plus `loss_log` (train), `dropped_names` (cameras' solve check) and
    `has_splat` (splat/clean.ply is there).

    NotFound when report.json is missing or not a JSON object."""
    check_name("commit", name)
    folder = Path(root) / name
    r = _read_json(folder / "report.json")
    if r is None:
        raise NotFound(f"commit {name!r} has no report")
    steps = r.get("steps")
    steps = r["steps"] = steps if isinstance(steps, dict) else {}
    for step in STEPS:
        rec = steps.get(step)
        rec = rec if isinstance(rec, dict) else {}
        if rec.get("seconds") is None:
            step_report = _read_json(folder / "reports" / f"{step}.json")
            if step_report is not None:
                rec["seconds"] = step_report.get("seconds")
                rec["from_earlier_run"] = True
        steps[step] = rec
    train = _read_json(folder / "reports" / "train.json") or {}
    counts = train.get("counts", {})
    r["loss_log"] = counts.get("loss_log") if isinstance(counts, dict) else None
    r["geometry"] = counts.get("geometry") if isinstance(counts, dict) else None
    try:
        cameras = _read_json(folder / "reports" / "cameras.json")
        r["dropped_names"] = cameras["counts"]["solve_check"]["dropped_names"]
    except (KeyError, TypeError):
        r["dropped_names"] = None
    r["has_splat"] = (folder / "splat" / "clean.ply").is_file()
    r["has_view"] = fresh_view(folder / "splat" / "clean.ply")  # splat/clean.sog for the viewer (T19)
    return r


def commit_sparse(root: Path, name: str) -> dict:
    """The camera solve `scene/sparse/0` as JSON: points (subsampled to MAX_POINTS with seed 0)
    and colours flattened, camera centres, forward and picture-up axes, sorted image names, and total points.

    NotFound when the model or one of its required files is missing."""
    check_name("commit", name)
    sparse = Path(root) / name / "scene" / "sparse" / "0"
    if not all((sparse / f).is_file() for f in REQUIRED_FILES):
        raise NotFound(f"commit {name!r} has no camera solve")
    model = read_model(sparse)
    xyz, rgb = model.points3d.xyz, model.points3d.rgb
    if len(xyz) > MAX_POINTS:
        keep = np.random.default_rng(0).choice(len(xyz), MAX_POINTS, replace=False)
        xyz, rgb = xyz[keep], rgb[keep]
    im = model.images
    w2c = np.tile(np.eye(4), (len(im.ids), 1, 1))
    w2c[:, :3, :3] = quat_to_rotation(im.qvec)
    w2c[:, :3, 3] = im.tvec
    centres = camera_centres(w2c)
    forward = w2c[:, 2, :3]  # camera +z in world coordinates (row 2 of R)
    order = np.argsort(im.names)
    return {
        "points": np.round(xyz, 4).ravel().tolist(),
        "colors": rgb.ravel().tolist(),
        "cameras": np.round(centres[order], 4).ravel().tolist(),
        "forward": np.round(forward[order], 4).ravel().tolist(),
        "up": np.round(-w2c[order, 1, :3], 4).ravel().tolist(),
        "names": [im.names[i] for i in order],
        "total_points": int(len(model.points3d.xyz)),
    }


def commit_file(root: Path, name: str, rel: str) -> Path:
    """The resolved path of `root/<name>/<rel>` for `rel` one of `splat/clean.ply`,
    `scene/images/<img>`, `frames/<img>` (.jpg .jpeg .png) or `reports/<step>.json`.

    NotFound: any other `rel` or a missing file. Forbidden: it resolves outside the commit folder."""
    check_name("commit", name)
    return _allowed_file(Path(root) / name, rel, _COMMIT_FILE, f"commit {name!r}")


# --- diffs ---------------------------------------------------------------------------------------


def diff_summary(root: Path, older: str, newer: str) -> dict:
    """diff_summary of `root/_diffs/<older>__<newer>/report.json` (missing counts are null).

    BadRequest: bad names or the same name twice. NotFound: no valid report.json, or one whose
    "older"/"newer" fields name another pair that shares the folder name."""
    folder, report = _diff_report(root, older, newer)
    return _diff_summary(folder, report, older, newer)


def list_diffs(root: Path) -> list[dict]:
    """diff_summary of every folder under `_diffs` with a valid report.json, sorted by (older,
    newer). The names come from the report's "older" and "newer" fields, never from splitting the
    folder name; a report whose names are not two different Commit_Names, or do not name its own
    folder, is skipped (it could not be fetched by those names)."""
    folder = Path(root) / DIFFS_FOLDER
    out = []
    for d in folder.iterdir() if folder.is_dir() else []:
        report = _read_json(d / "report.json")
        if report is None:
            continue
        older, newer = report.get("older"), report.get("newer")
        try:
            expected = _diff_folder(root, older, newer)
        except BadRequest:
            continue
        if expected.name == d.name:
            out.append(_diff_summary(d, report, older, newer))
    return sorted(out, key=lambda s: (s["older"], s["newer"]))


def diff_report(root: Path, older: str, newer: str) -> dict:
    """The diff's report.json with its available comparison views, sorted by filename."""
    folder, report = _diff_report(root, older, newer)
    sog = [n for n, ply in zip(DIFF_VIEW_FILES, DIFF_FILES, strict=True) if fresh_view(folder / ply)]
    return {**report, "views": _diff_views(folder, report), "view_files": sog}


def _diff_views(folder: Path, report: dict) -> list[str]:
    if report.get("status") != "diff":
        return []
    views = folder / "views"
    if "views" in report:
        names = report["views"]
        if not isinstance(names, list):
            return []
    else:  # Older successful runs published the report before rendering the views.
        if not views.is_dir():
            return []
        report_mtime = (folder / "report.json").stat().st_mtime_ns
        names = [p.name for p in views.iterdir() if p.is_file() and p.stat().st_mtime_ns >= report_mtime]
    return sorted(
        {name for name in names if isinstance(name, str) and _VIEW_NAME.fullmatch(name) and (views / name).is_file()}
    )


def diff_file(root: Path, older: str, newer: str, rel: str) -> Path:
    """The resolved path of a file of the diff: one of `api.common.DIFF_FILES` or `views/<digits>.png`.

    Check sheets must be published for the current diff. A folder without a report can still
    serve its PLYs. A missing file or a report naming another pair is NotFound. A file that
    resolves outside the diff folder is Forbidden."""
    folder = _diff_folder(root, older, newer)
    report = _read_json(folder / "report.json")
    if report is not None and _names_other_pair(report, older, newer):
        raise NotFound(f"no diff of {older!r} and {newer!r}")
    if isinstance(rel, str) and rel.startswith("views/") and rel[6:] not in _diff_views(folder, report or {}):
        raise NotFound(f"diff {older}__{newer} has no current check sheet {rel!r}")
    return _allowed_file(folder, rel, _DIFF_FILE, f"diff {older}__{newer}")


# --- uploads -------------------------------------------------------------------------------------


def upload_path(root: Path, commit: str, ext: str) -> Path:
    """`root/_uploads/<commit>/video<ext>`; BadRequest unless `ext` is in VIDEO_EXTENSIONS.
    Nothing is created."""
    check_name("commit", commit)
    if ext not in VIDEO_EXTENSIONS:
        raise BadRequest(f"video extension must be one of {', '.join(VIDEO_EXTENSIONS)}, got {ext!r}")
    return Path(root) / UPLOADS_FOLDER / commit / f"video{ext}"
