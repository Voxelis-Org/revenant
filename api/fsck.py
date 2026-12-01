"""`revenant fsck`: git fsck for places. Reads `outputs/` and reports what is broken, stale or left over.

`check(root, verify_hashes=...)` walks the outputs folder once and returns an FsckReport: one
Finding per problem (severity, the commit, diff, place, job, upload or file it is about, a
plain-language message and how to fix it) and the disk usage of every commit and diff, largest
first. `main` prints it for the CLI, one line per finding like `git fsck`, or as JSON.

Read-only: nothing under `root` is written, renamed or deleted, no job is queued, and neither
`infra` nor `modal` is imported. Splat hashes (`verify_hashes`) are read in 1 MiB chunks
(`pipeline.fsutil.sha256_file`), never loaded whole. There is no --fix: each hint says what to
run or remove by hand.

Severities: `error` is something a reader of the history will trip over (a missing report or
splat, a hash that no longer matches, a manifest naming a commit that is gone); `warning` is
stale or left-over state that works but misleads or wastes space; `info` is normal but worth
knowing (a commit stopped after cameras, a commit in no place, a job the server will fail).
"""

from __future__ import annotations

import dataclasses
import json
import os
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from api.common import DIFF_FILES, JOB_ID, JOBS_FOLDER, PLACES_FOLDER, UPLOADS_FOLDER
from api.jobs import ACTIVE, STATES
from pipeline.colmap_io import REQUIRED_FILES
from pipeline.errors import PlyFormatError
from pipeline.fsutil import inside, sha256_file
from pipeline.paths import COMMIT_NAME, DIFFS_FOLDER, NAME_JOIN, diff_dir
from pipeline.reports import RUN_STATUSES, SHA256_HEX
from pipeline.splat_ply import parse_header

Severity = Literal["error", "warning", "info"]
SEVERITIES = ("error", "warning", "info")
# pipeline.fsutil._temp_path: `.<name>.tmp-<pid>-<6 hex>` next to the file being written.
TEMP_NAME = re.compile(r"^\.(?P<name>.+)\.tmp-(?P<pid>[0-9]+)-[0-9a-f]{6}$")
RUN_FOLDERS = ("reports", "splat", "frames", "match", "colmap", "scene", "logs")  # pipeline.paths.run_paths
SPECIAL = (DIFFS_FOLDER, PLACES_FOLDER, JOBS_FOLDER, UPLOADS_FOLDER)


@dataclass(frozen=True)
class Finding:
    severity: Severity
    check: str  # short kebab-case name of the check, e.g. "hash-mismatch"
    kind: str  # commit | diff | place | job | upload | file | outputs
    id: str  # the commit, diff folder, place, job id, upload name or path relative to root
    message: str
    fix: str


@dataclass(frozen=True)
class Usage:
    kind: str  # commit | diff
    id: str
    bytes: int


@dataclass
class FsckReport:
    root: str
    findings: list[Finding] = field(default_factory=list)
    usage: list[Usage] = field(default_factory=list)  # commits and diffs, largest first
    totals: dict[str, int] = field(default_factory=dict)  # bytes: commits, diffs, uploads, jobs, places, other, all
    checked: dict[str, int] = field(default_factory=dict)  # commits, diffs, places, jobs, uploads, hashes

    def count(self, severity: Severity) -> int:
        return sum(1 for f in self.findings if f.severity == severity)

    @property
    def ok(self) -> bool:
        return self.count("error") == 0

    def to_dict(self) -> dict:
        out = dataclasses.asdict(self)
        out["summary"] = {s: self.count(s) for s in SEVERITIES}
        out["ok"] = self.ok
        return out


# --- reading -------------------------------------------------------------------------------------

_MISSING = object()  # the file is not there
_BAD = object()  # the file is there but is not a JSON object


def _read(path: Path) -> object:
    """The JSON object in `path`, or `_MISSING`, or `_BAD` (unreadable, not JSON, not an object)."""
    try:
        data = json.loads(path.read_bytes())
    except FileNotFoundError:
        return _MISSING
    except (OSError, ValueError):
        return _BAD
    return data if isinstance(data, dict) else _BAD


def _obj(data: object) -> dict:
    return data if isinstance(data, dict) else {}


def _str(v: object) -> str | None:
    return v if isinstance(v, str) and v else None


def _int(v: object) -> int | None:
    return v if isinstance(v, int) and not isinstance(v, bool) else None


def _pid_alive(pid: int) -> bool:
    """Whether a process with this id exists (signal 0 sends nothing)."""
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except (PermissionError, OSError):
        return True
    return True


def _human(n: int) -> str:
    size = float(n)
    for unit in ("B", "KiB", "MiB", "GiB"):
        if size < 1024 or unit == "GiB":
            return f"{int(size)} {unit}" if unit == "B" else f"{size:.1f} {unit}"
        size /= 1024
    return f"{n} B"  # not reached


class _Checker:
    def __init__(self, root: Path, verify_hashes: bool) -> None:
        self.root = root
        self.verify = verify_hashes
        self.findings: list[Finding] = []
        self.hashes = 0
        self.commits: dict[str, dict | None] = {}  # commit folder -> its report (None: missing or bad)
        self.not_commits: list[str] = []
        self.place_commits: dict[str, list[str]] = {}  # commit -> places listing it
        self.jobs: list[dict] = []
        self.diffs = 0
        self.places = 0
        self.uploads = 0

    def add(self, severity: Severity, check: str, kind: str, ident: str, message: str, fix: str) -> None:
        self.findings.append(Finding(severity, check, kind, ident, message, fix))

    # --- jobs first: the other checks ask whether something is still in progress ---

    def active_commit(self, commit: str) -> bool:
        return any(j.get("state") in ACTIVE and j.get("commit") == commit for j in self.jobs)

    def active_diff(self, older: str, newer: str) -> bool:
        return any(j.get("state") in ACTIVE and j.get("older") == older and j.get("newer") == newer for j in self.jobs)

    def read_jobs(self) -> None:
        folder = self.root / JOBS_FOLDER
        if not folder.is_dir():
            return
        for path in sorted(folder.glob("*.json")):
            if path.name.startswith("."):
                continue
            data = _read(path)
            job = _obj(data)
            valid = (
                data is not _BAD
                and JOB_ID.fullmatch(path.stem) is not None
                and job.get("id") == path.stem
                and job.get("state") in STATES
            )
            if not valid:
                self.add(
                    "warning",
                    "bad-job",
                    "job",
                    path.stem,
                    f"{JOBS_FOLDER}/{path.name} is not a job record the server can read; it is ignored",
                    f"look at it and remove {JOBS_FOLDER}/{path.name} (and its .log) if it is not needed",
                )
                continue
            self.jobs.append(job)
            if job["state"] in ACTIVE:
                what = job.get("commit") or f"{job.get('older')}..{job.get('newer')}"
                self.add(
                    "info",
                    "stuck-job",
                    "job",
                    path.stem,
                    f"{job.get('kind')} job for {what} is still marked {job['state']}; "
                    "if no server is running it stopped part-way",
                    "start `revenant serve` once: it marks such jobs failed (never reruns them); submit it again",
                )

    # --- commits ---

    def scan_commits(self) -> None:
        for entry in sorted(self.root.iterdir()):
            if entry.name in SPECIAL or entry.name.startswith("_") or entry.is_symlink() or not entry.is_dir():
                continue
            if COMMIT_NAME.fullmatch(entry.name) is None:
                continue
            report_path = entry / "report.json"
            run_like = any((entry / sub).is_dir() for sub in RUN_FOLDERS)
            if not report_path.exists() and not run_like:
                self.not_commits.append(entry.name)
                continue
            self.commits[entry.name] = None
            self.check_commit(entry.name, entry)

    def check_commit(self, name: str, folder: Path) -> None:
        data = _read(folder / "report.json")
        if data is _MISSING:
            if self.active_commit(name):
                self.add("info", "commit-in-progress", "commit", name, "has no report.json yet; its job is active", "")
                return
            self.add(
                "error",
                "missing-report",
                "commit",
                name,
                "report.json is missing, so the API and `revenant log` cannot show this commit",
                f"rerun `revenant commit <video> --name {name}` (spends Modal), or remove outputs/{name}",
            )
            return
        if data is _BAD:
            self.add(
                "error",
                "bad-report",
                "commit",
                name,
                "report.json is not a readable JSON object",
                f"rerun `revenant commit <video> --name {name}` (spends Modal) to write it again",
            )
            return
        report: dict = data  # type: ignore[assignment]
        self.commits[name] = report
        status = report.get("status")
        if status is None:
            if self.active_commit(name):
                return
            self.add(
                "warning",
                "interrupted",
                "commit",
                name,
                "the run never finished (status is null and no job is running)",
                f"rerun `revenant commit <video> --name {name}`; finished steps are reused",
            )
            return
        if status not in RUN_STATUSES:
            self.add(
                "error",
                "bad-status",
                "commit",
                name,
                f"report.json has an unknown status {status!r}",
                f"rerun `revenant commit <video> --name {name}` to write a valid report",
            )
            return
        if status == "failed":
            failure = _obj(report.get("failure"))
            stage, why = _str(failure.get("stage")) or "?", _str(failure.get("description")) or "no reason recorded"
            self.add(
                "warning",
                "failed-commit",
                "commit",
                name,
                f"the run failed at {stage}: {why}",
                "follow the capture advice in report.json (`revenant show " + name + "`), then commit again",
            )
            return
        if status != "completed":
            self.add(
                "info",
                "not-trained",
                "commit",
                name,
                f"status {status}: stopped before training, so it has no splat",
                f"finish it with `revenant commit <video> --name {name}` (spends Modal)",
            )
            return
        self.check_splats(name, folder, report)

    def check_splats(self, name: str, folder: Path, report: dict) -> None:
        artifact = _obj(report.get("artifact"))
        rel = _str(artifact.get("path")) or "splat/clean.ply"
        try:
            clean = inside(folder, folder / rel)
        except ValueError:
            self.add(
                "error",
                "bad-artifact",
                "commit",
                name,
                f"report.json names a splat {rel!r} outside the commit folder",
                f"rerun `revenant commit <video> --name {name}`",
            )
            return
        rerun = f"rerun `revenant commit <video> --name {name}` (spends Modal; cameras are reused)"
        if not clean.is_file():
            self.add("error", "missing-splat", "commit", name, f"the completed commit has no {rel}", rerun)
        else:
            self.check_ply(name, rel, clean, _int(artifact.get("gaussians")), "error", rerun)
            recorded = _int(artifact.get("size_bytes"))
            size = clean.stat().st_size
            if recorded is not None and recorded != size:
                self.add(
                    "error",
                    "size-mismatch",
                    "commit",
                    name,
                    f"{rel} is {size:,} bytes but report.json recorded {recorded:,}: the splat changed after its check",
                    rerun,
                )
            self.check_hash(name, folder, rel, clean, artifact, rerun)
        trained = folder / "splat" / "trained.ply"
        if _int(report.get("trained_gaussians")) is not None:
            if not trained.is_file():
                self.add(
                    "warning",
                    "missing-trained",
                    "commit",
                    name,
                    "splat/trained.ply is missing; the clean splat still works, but cleanup cannot be rerun",
                    f"only needed to clean again: {rerun}",
                )
            else:
                want = _int(report.get("trained_gaussians"))
                fix = f"only needed to clean again: {rerun}"
                self.check_ply(name, "splat/trained.ply", trained, want, "warning", fix)

    def check_ply(self, name: str, rel: str, path: Path, want: int | None, severity: Severity, fix: str) -> None:
        """Header only (at most 64 KiB): it parses and holds the Gaussian count the report recorded."""
        try:
            header = parse_header(path)
        except (PlyFormatError, OSError) as exc:
            self.add(severity, "bad-ply", "commit", name, f"{rel} has no valid PLY header ({exc})", fix)
            return
        count = header.elements[0][1]
        if want is not None and count != want:
            self.add(
                severity,
                "count-mismatch",
                "commit",
                name,
                f"{rel} holds {count:,} Gaussians but the report recorded {want:,}",
                fix,
            )

    def check_hash(self, name: str, folder: Path, rel: str, clean: Path, artifact: dict, fix: str) -> None:
        recorded = _str(artifact.get("sha256"))
        check_counts = _obj(_obj(_read(folder / "reports" / "check.json")).get("counts"))
        checked = _str(check_counts.get("sha256"))
        if recorded and checked and recorded != checked:
            self.add(
                "warning",
                "reports-disagree",
                "commit",
                name,
                "report.json and reports/check.json record different splat hashes",
                fix,
            )
        want = recorded or checked
        if want is None or SHA256_HEX.fullmatch(want) is None:
            self.add(
                "warning",
                "no-hash",
                "commit",
                name,
                f"no valid SHA-256 is recorded for {rel}, so it cannot be verified",
                fix,
            )
            return
        if not self.verify:
            return
        self.hashes += 1
        got = sha256_file(clean)
        if got != want:
            self.add(
                "error",
                "hash-mismatch",
                "commit",
                name,
                f"{rel} hashes to {got[:12]}… but the check step recorded {want[:12]}…: the file changed or is damaged",
                fix,
            )

    # --- diffs ---

    def scan_diffs(self) -> None:
        folder = self.root / DIFFS_FOLDER
        if not folder.is_dir():
            return
        for entry in sorted(folder.iterdir()):
            if not entry.is_dir() or entry.is_symlink():
                continue
            self.diffs += 1
            self.check_diff(entry)

    def check_diff(self, folder: Path) -> None:
        ident = folder.name
        parts = ident.split(NAME_JOIN)
        if len(parts) != 2 or parts[0] == parts[1] or not all(COMMIT_NAME.fullmatch(p) for p in parts):
            self.add(
                "error",
                "bad-diff-name",
                "diff",
                ident,
                f"the folder name is not <older>{NAME_JOIN}<newer> of two different commit names",
                f"the API never reads it; move it out of outputs/{DIFFS_FOLDER} or remove it",
            )
            return
        older, newer = parts
        data = _read(folder / "report.json")
        report = _obj(data)
        repeat_name = _str(_obj(report.get("repeat_before")).get("commit"))
        if repeat_name and (
            COMMIT_NAME.fullmatch(repeat_name) is None or NAME_JOIN in repeat_name or repeat_name in (older, newer)
        ):
            repeat_name = None
        local = report.get("backend") == "local"
        local_flag = " --local" if local else ""
        repeat_flag = f" --repeat-before {repeat_name}" if repeat_name else ""
        cost = "" if local else " (spends Modal)"
        command = f"revenant diff {older} {newer}{local_flag}{repeat_flag}"
        redo = f"rerun `{command}`{cost}"
        if data is _MISSING:
            if self.active_diff(older, newer):
                self.add("info", "diff-in-progress", "diff", ident, "has no report.json yet; its job is active", "")
            else:
                self.add(
                    "warning",
                    "unfinished-diff",
                    "diff",
                    ident,
                    "has no report.json: the diff stopped before it finished, so nothing shows it",
                    redo + "; the registration is reused when the commits' runs are unchanged",
                )
        elif data is _BAD:
            self.add("error", "bad-diff-report", "diff", ident, "report.json is not a readable JSON object", redo)
        else:
            for key, want in (("older", older), ("newer", newer)):
                if key in report and report[key] != want:
                    self.add(
                        "error",
                        "diff-name-mismatch",
                        "diff",
                        ident,
                        f"report.json says {key} is {report[key]!r}, but the folder says {want!r}",
                        redo,
                    )
        missing = [c for c in (older, newer) if not (self.root / c).is_dir()]
        for c in missing:
            self.add(
                "error",
                "diff-missing-commit",
                "diff",
                ident,
                f"compares commit {c}, which no longer exists in outputs/",
                f"restore outputs/{c}, or remove outputs/{DIFFS_FOLDER}/{ident} if {c} is gone for good",
            )
        if report and not missing:
            self.check_stale(ident, older, newer, folder, report, redo)
        if report.get("repeat_before") is not None:
            self.check_repeat(older, ident, report, repeat_name, redo)
        if report.get("status") == "diff":
            self.check_diff_files(ident, folder, report, redo, f"rerun `{command} --views 3`{cost}")

    def check_stale(self, ident: str, older: str, newer: str, folder: Path, report: dict, redo: str) -> None:
        """registration reuse (infra/modal/client.py remote_diff) compares the recorded `older_run` and
        `newer_run` with the commits' current `run_id`; when either differs the diff is out of date."""
        registration = _obj(_read(folder / "registration.json"))
        reg_in_report = _obj(report.get("registration"))
        stale = []
        unknown = True
        for key, commit in (("older_run", older), ("newer_run", newer)):
            if self.commits.get(commit) is None:
                continue  # no readable report: the commit's own finding says so
            current = _str(self.commits[commit].get("run_id"))
            recorded = {
                src: v
                for src, v in (
                    ("report.json", _str(report.get(key))),
                    ("registration.json", _str(registration.get(key)) or _str(reg_in_report.get(key))),
                )
                if v
            }
            if recorded:
                unknown = False
            for src, run in recorded.items():
                if current != run:
                    now = current or "none"
                    stale.append(f"{commit} is now run {now} but {src} was made from run {run}")
        if stale:
            self.add(
                "warning",
                "stale-diff",
                "diff",
                ident,
                "stale: " + "; ".join(dict.fromkeys(stale)),
                redo + " to compare the current runs",
            )
        elif unknown:
            self.add(
                "info",
                "diff-runs-unknown",
                "diff",
                ident,
                "the diff does not record which runs it compared, so fsck cannot tell whether it is stale",
                redo + " once to record them",
            )
        placed = _read(folder / "placed.json")
        reg_id = _str(registration.get("reg_id"))
        if isinstance(placed, dict) and reg_id and _str(placed.get("reg_id")) not in (None, reg_id):
            self.add(
                "warning",
                "stale-placed",
                "diff",
                ident,
                "placed.json was trained on another registration than registration.json",
                redo + "; it trains the placed commit again",
            )

    def check_repeat(self, older: str, ident: str, report: dict, name: str | None, redo: str) -> None:
        """Check the repeat commit and placement using the metadata available on this machine."""
        repeat = _obj(report["repeat_before"])
        run_id, reg_id = _str(repeat.get("run_id")), _str(repeat.get("reg_id"))
        backend = report.get("backend")
        transforms = ("matrix", "joint_to_older")
        if (
            name is None
            or run_id is None
            or reg_id is None
            or backend not in ("modal", "local")
            or not all(isinstance(repeat.get(key), list) for key in transforms)
        ):
            self.add(
                "warning",
                "bad-repeat-reference",
                "diff",
                ident,
                "report.json has incomplete or invalid repeat capture metadata",
                "rerun the diff with --repeat-before and a completed, independently filmed repeat capture",
            )
            return

        local_flag = " --local" if backend == "local" else ""
        align = f"revenant diff {older} {name}{local_flag}"
        realign = f"align the repeat capture with `{align}`, then {redo}"
        if name not in self.commits:
            self.add(
                "warning",
                "diff-missing-repeat",
                "diff",
                ident,
                f"the repeat capture {name} is missing",
                f"restore outputs/{name}, then {realign}",
            )
            return
        current = _obj(self.commits[name])
        if current.get("status") != "completed" or current.get("run_id") != run_id:
            self.add(
                "warning",
                "stale-repeat",
                "diff",
                ident,
                f"the diff used repeat capture {name} at run {run_id}, but that is no longer its completed run",
                f"make sure {name} is a completed commit, then {realign}",
            )
            return

        folder = diff_dir(self.root, older, name)
        summary = {} if folder.is_symlink() else _obj(_read(folder / "report.json"))
        reg = _obj(summary.get("registration"))
        older_run = _obj(self.commits.get(older)).get("run_id")
        same_alignment = (
            summary.get("backend") == backend
            and reg.get("ok") is True
            and bool(reg.get("placed"))
            and reg.get("reg_id") == _obj(summary.get("placed")).get("reg_id") == reg_id
            and reg.get("newer_run") == run_id
            and (older_run is None or reg.get("older_run") == older_run)
            and all(reg.get(key) == repeat[key] for key in transforms)
        )
        if same_alignment and backend == "local":
            cache = folder / "_local"
            placed = cache / "placed"
            sparse = placed / "scene" / "sparse" / "0"
            same_alignment = (
                _obj(_read(cache / "placed.json")).get("reg_id") == reg_id
                and (placed / "clean.ply").is_file()
                and all((sparse / entry).is_file() for entry in REQUIRED_FILES)
            )
        elif same_alignment:
            # A stopped Modal rerun can leave a new registration beside the old summary.
            latest = _obj(_read(folder / "registration.json"))
            if latest:
                same_alignment = latest.get("reg_id") == reg_id and all(
                    latest.get(key) == repeat[key] for key in transforms
                )
        if not same_alignment:
            self.add(
                "warning",
                "stale-repeat-alignment",
                "diff",
                ident,
                f"the recorded {backend} alignment for repeat capture {name} is missing or has changed",
                realign,
            )

    def check_diff_files(self, ident: str, folder: Path, report: dict, redo: str, redo_views: str) -> None:
        for name in DIFF_FILES:
            if not (folder / name).is_file():
                severity: Severity = "error" if name == "diff.ply" else "warning"
                self.add(severity, "missing-diff-file", "diff", ident, f"status is diff but {name} is missing", redo)
        views = report.get("views")
        for v in views if isinstance(views, list) else []:
            if isinstance(v, str) and not (folder / "views" / v).is_file():
                self.add(
                    "warning",
                    "missing-view",
                    "diff",
                    ident,
                    f"report.json lists check sheet views/{v}, which is missing",
                    redo_views,
                )

    # --- places ---

    def scan_places(self) -> None:
        folder = self.root / PLACES_FOLDER
        if not folder.is_dir():
            return
        for path in sorted(folder.iterdir()):
            if not path.is_file() or path.name.startswith("."):
                continue  # temp files are reported by the walk; .DS_Store and the like are not manifests
            place = path.name[: -len(".json")] if path.name.endswith(".json") else ""
            if COMMIT_NAME.fullmatch(place) is None:
                self.add(
                    "warning",
                    "stray-place-file",
                    "place",
                    path.name,
                    f"{PLACES_FOLDER}/{path.name} is not named <place>.json; the API ignores it",
                    f"move it out of outputs/{PLACES_FOLDER}",
                )
                continue
            self.places += 1
            self.check_place(place, path)

    def check_place(self, place: str, path: Path) -> None:
        data = _read(path)
        m = _obj(data)
        commits = m.get("commits")
        valid = (
            m.get("place") == place
            and isinstance(m.get("created_at"), str)
            and isinstance(commits, list)
            and all(isinstance(c, str) and COMMIT_NAME.fullmatch(c) for c in commits)
            and len(set(commits)) == len(commits)
        )
        if not valid:
            self.add(
                "error",
                "bad-manifest",
                "place",
                place,
                f"{PLACES_FOLDER}/{place}.json is damaged (needs place, created_at and a list of distinct commits); "
                "the API hides this place",
                f"fix the JSON by hand, keeping the commits in order (oldest first), in outputs/{PLACES_FOLDER}",
            )
            return
        for c in commits:
            self.place_commits.setdefault(c, []).append(place)
            if (self.root / c).is_dir():
                continue
            if self.active_commit(c):
                self.add("info", "place-commit-pending", "place", place, f"commit {c} is still being built", "")
                continue
            self.add(
                "error",
                "place-missing-commit",
                "place",
                place,
                f"lists commit {c}, which has no folder in outputs/",
                f"restore outputs/{c}, or remove it from the place in the web app (DELETE /places/{place}/commits/{c})",
            )

    def check_place_membership(self) -> None:
        for c, places in sorted(self.place_commits.items()):
            if len(places) > 1:
                self.add(
                    "warning",
                    "commit-in-two-places",
                    "commit",
                    c,
                    f"is listed by places {', '.join(places)}; the API files it under {places[0]} only",
                    f"remove it from all but one place (DELETE /places/<place>/commits/{c})",
                )
        for c, report in sorted(self.commits.items()):
            if c not in self.place_commits and _obj(report).get("status") == "completed":
                self.add(
                    "info",
                    "commit-in-no-place",
                    "commit",
                    c,
                    "is in no place, so `revenant log` does not show it",
                    "adopt it into a place in the web app (`revenant serve`) if it belongs to one",
                )

    # --- uploads ---

    def scan_uploads(self, sizes: dict[str, int]) -> None:
        folder = self.root / UPLOADS_FOLDER
        if not folder.is_dir():
            return
        job_args = [a for j in self.jobs for a in (j.get("args") or []) if isinstance(a, str)]
        job_commits = {j.get("commit") for j in self.jobs}
        for entry in sorted(folder.iterdir()):
            if entry.name.startswith("."):
                continue  # temp files are reported by the walk
            self.uploads += 1
            name = entry.name
            under = str(entry.absolute()) + os.sep
            used = (
                name in self.commits
                or name in self.place_commits
                or name in job_commits
                or any(a.startswith(under) for a in job_args)
            )
            if used:
                continue
            size = sizes.get(name, 0)
            self.add(
                "warning",
                "orphan-upload",
                "upload",
                name,
                f"{UPLOADS_FOLDER}/{name} ({_human(size)}) belongs to no commit, place or job",
                f"commit it with `revenant commit outputs/{UPLOADS_FOLDER}/{name}/<video> --name {name}`, "
                "or delete it by hand to free the space",
            )


def _walk(root: Path, checker: _Checker) -> tuple[dict[tuple[str, str], int], dict[str, int], dict[str, int]]:
    """One pass over every file below `root` (symlinks not followed): bytes per commit and diff,
    per upload, per area, and a finding for every temp file an atomic write left behind."""
    owned: dict[tuple[str, str], int] = {}
    uploads: dict[str, int] = {}
    areas = dict.fromkeys(("commits", "diffs", "uploads", "jobs", "places", "other"), 0)
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames.sort()
        here = Path(dirpath)
        rel_dir = here.relative_to(root).parts
        for fname in sorted(filenames):
            path = here / fname
            try:
                size = path.lstat().st_size
            except OSError:
                continue
            parts = (*rel_dir, fname)
            top = parts[0]
            if top == DIFFS_FOLDER and len(parts) > 2:
                owned[("diff", parts[1])] = owned.get(("diff", parts[1]), 0) + size
                areas["diffs"] += size
            elif top == UPLOADS_FOLDER and len(parts) > 2:
                uploads[parts[1]] = uploads.get(parts[1], 0) + size
                areas["uploads"] += size
            elif top in (UPLOADS_FOLDER, JOBS_FOLDER, PLACES_FOLDER):
                areas[top.strip("_")] += size
            elif len(parts) > 1 and top in checker.commits:
                owned[("commit", top)] = owned.get(("commit", top), 0) + size
                areas["commits"] += size
            else:
                areas["other"] += size
            match = TEMP_NAME.match(fname)
            if match:
                rel = "/".join(parts)
                pid = int(match["pid"])
                if _pid_alive(pid):
                    checker.add(
                        "info",
                        "temp-file",
                        "file",
                        rel,
                        f"temporary file ({_human(size)}) of a write by process {pid}, which is still running",
                        "leave it: the write is probably in progress",
                    )
                else:
                    checker.add(
                        "warning",
                        "temp-file",
                        "file",
                        rel,
                        f"temporary file ({_human(size)}) left by an interrupted write of {match['name']} "
                        f"(process {pid} is gone)",
                        f"delete it by hand when no revenant command or server is running: rm outputs/{rel}",
                    )
    areas["all"] = sum(areas.values())
    return owned, uploads, areas


def check(root: Path, *, verify_hashes: bool = False) -> FsckReport:
    """Every problem fsck finds under `root` (the outputs folder), and its disk usage. Reads only."""
    root = Path(root)
    report = FsckReport(root=str(root.absolute()))
    if not root.is_dir():
        report.findings.append(
            Finding("info", "no-outputs", "outputs", str(root), "the outputs folder does not exist yet", "")
        )
        report.checked = dict.fromkeys(("commits", "diffs", "places", "jobs", "uploads", "hashes"), 0)
        return report
    c = _Checker(root, verify_hashes)
    c.read_jobs()
    c.scan_commits()
    c.scan_diffs()
    c.scan_places()
    c.check_place_membership()
    owned, upload_sizes, areas = _walk(root, c)
    c.scan_uploads(upload_sizes)
    for name in c.not_commits:
        c.add(
            "info",
            "not-a-commit",
            "outputs",
            name,
            f"outputs/{name} holds no report.json or run folders, so it is not a commit; fsck skips it",
            "",
        )
    for name in c.commits:
        owned.setdefault(("commit", name), 0)
    order = {s: i for i, s in enumerate(SEVERITIES)}
    report.findings = sorted(c.findings, key=lambda f: (order[f.severity], f.kind, f.id, f.check))
    report.usage = sorted((Usage(k, i, b) for (k, i), b in owned.items()), key=lambda u: (-u.bytes, u.kind, u.id))
    report.totals = areas
    report.checked = {
        "commits": len(c.commits),
        "diffs": c.diffs,
        "places": c.places,
        "jobs": len(c.jobs),
        "uploads": c.uploads,
        "hashes": c.hashes,
    }
    return report


# --- text ----------------------------------------------------------------------------------------


def _plural(n: int, word: str) -> str:
    return f"{n} {word}" if n == 1 else f"{n} {word}s"


def format_report(report: FsckReport) -> str:
    """One line per finding, as `git fsck` prints them, then counts and disk usage, largest first."""
    lines = []
    for f in report.findings:
        hint = f" (fix: {f.fix})" if f.fix else ""
        lines.append(f"{f.severity} {f.kind} {f.id}: {f.message}{hint}")
    k = report.checked
    hashes = "hashes not verified (--verify-hashes)"
    if k["hashes"]:
        hashes = f"{k['hashes']} splat hash{'' if k['hashes'] == 1 else 'es'} verified"
    if lines:
        lines.append("")
    lines.append(
        f"checked {_plural(k['commits'], 'commit')}, {_plural(k['diffs'], 'diff')}, {_plural(k['places'], 'place')}, "
        f"{_plural(k['jobs'], 'job')}, {_plural(k['uploads'], 'upload')}; {hashes}"
    )
    lines.append(
        f"{_plural(report.count('error'), 'error')}, {_plural(report.count('warning'), 'warning')}, "
        f"{report.count('info')} info"
    )
    if report.usage:
        lines += ["", "disk usage, largest first:"]
        width = max(len(_human(u.bytes)) for u in report.usage)
        lines += [f"  {_human(u.bytes):>{width}}  {u.kind} {u.id}" for u in report.usage]
    if report.totals:
        t = report.totals
        lines.append(
            f"  total {_human(t['all'])} under {report.root} (uploads {_human(t['uploads'])}, "
            f"jobs {_human(t['jobs'])}, other files {_human(t['other'])})"
        )
    return "\n".join(lines) + "\n"


def main(root: Path, *, verify_hashes: bool = False, as_json: bool = False) -> int:
    """`revenant fsck`: print the report; exit 0 without errors, 1 with any."""
    report = check(root, verify_hashes=verify_hashes)
    if as_json:
        sys.stdout.write(json.dumps(report.to_dict(), indent=2) + "\n")
    else:
        sys.stdout.write(format_report(report))
    return 0 if report.ok else 1
