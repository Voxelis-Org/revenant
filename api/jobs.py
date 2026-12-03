"""The job queue: `revenant commit` and `revenant diff` as child processes, one at a time (docs/api.md).

Each job is a JSON record in `outputs/_jobs/<id>.json`, rewritten atomically at every state
change; the child's stdout and stderr go to `outputs/_jobs/<id>.log`. The queue never reads the
Spend_Gate variable: the server checks it once at start and passes `approved`. Children get the
environment given at construction (a copy of the server's own by default). Jobs a stopped server
left queued or running are marked failed when the next queue loads them, never rerun.
"""

from __future__ import annotations

import collections
import json
import math
import os
import secrets
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Protocol

import pipeline
from api.common import JOB_ID, JOBS_FOLDER, ApiError, BadRequest, Conflict, JobLimit, NotFound, SpendRefused, check_name
from pipeline.fsutil import atomic_write_json
from pipeline.paths import diff_dir, run_paths
from pipeline.reports import read_report
from pipeline.settings import PRIOR_MODES
from pipeline.spend_gate import ENV_VAR

REPO_ROOT = Path(pipeline.__file__).resolve().parents[1]  # the children's working folder
JOB_FIELDS = (
    "id",
    "kind",
    "commit",
    "older",
    "newer",
    "place",
    "state",
    "exit_code",
    "error",
    "note",
    "created_at",
    "started_at",
    "finished_at",
    "args",
    "then_diff",
    "parent",
    "followup",
    "repeat",
)
KINDS = ("commit", "diff")
STATES = ("queued", "running", "succeeded", "failed")
ACTIVE = ("queued", "running")
STOPPED_ERROR = "the server stopped before this job finished; submit it again"
ERROR_LINE_CHARS = 300  # the log line quoted in a failed job's `error`
DIFF_VIEWS = 3  # evenly spaced camera views for comparison without WebGL


class Launcher(Protocol):
    def launch(self, args: Sequence[str], env: Mapping[str, str], log_path: Path, cwd: Path) -> int: ...


class SubprocessLauncher:
    """Runs one CLI job at a time and forwards a shutdown signal to the active child."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._child: subprocess.Popen | None = None
        self._closed = False

    def command(self, args: Sequence[str]) -> list[str]:
        return [sys.executable, "-m", "pipeline.cli", *args]

    def launch(self, args: Sequence[str], env: Mapping[str, str], log_path: Path, cwd: Path) -> int:
        log_path = Path(log_path)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with open(log_path, "wb") as log:
            with self._lock:
                if self._closed:
                    log.write((STOPPED_ERROR + "\n").encode())
                    return 130
                child = subprocess.Popen(
                    self.command(args),
                    cwd=cwd,
                    env=dict(env),
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    stdin=subprocess.DEVNULL,
                    start_new_session=os.name == "posix",
                )
                self._child = child
            try:
                with child:
                    return child.wait()
            finally:
                with self._lock:
                    self._child = None

    def interrupt(self) -> None:
        """Send SIGTERM to the child on POSIX and prevent any further launches."""
        with self._lock:
            if not self._closed and self._child is not None:
                self._child.terminate()
            self._closed = True


def _random_hex() -> str:
    return secrets.token_hex(3)


def _iso(t: float) -> str:
    """ISO 8601 UTC with a `Z` suffix, to the second (the format of `pipeline.reports.utc_now`)."""
    return datetime.fromtimestamp(t, UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _read_json_object(path: Path) -> dict | None:
    try:
        data = json.loads(Path(path).read_bytes())
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _read_job(path: Path) -> dict | None:
    """The record in `path` with exactly JOB_FIELDS; None when it is unreadable or not a job."""
    data = _read_json_object(path)
    if data is None:
        return None
    job = {key: data.get(key) for key in JOB_FIELDS}
    job_id = job["id"]
    if not isinstance(job_id, str) or JOB_ID.fullmatch(job_id) is None or path.stem != job_id:
        return None
    if job["kind"] not in KINDS or job["state"] not in STATES:
        return None
    if not isinstance(job["created_at"], str) or not isinstance(job["args"], list):
        return None
    return job


def _copy(job: dict) -> dict:
    return {**job, "args": list(job["args"])}


def _tail_bytes(path: Path, max_bytes: int) -> tuple[bytes, bool]:
    """The last `max_bytes` of the file and whether anything before them was cut; b"" when unreadable."""
    if max_bytes <= 0:
        return b"", False
    try:
        with open(path, "rb") as f:
            size = f.seek(0, os.SEEK_END)
            start = max(0, size - max_bytes)
            f.seek(start)
            return f.read(max_bytes), start > 0
    except OSError:
        return b"", False


def _decode_tail(data: bytes, cut: bool) -> str:
    if cut:  # drop the end of a UTF-8 character whose first bytes were cut off
        skip = 0
        while skip < min(3, len(data)) and 0x80 <= data[skip] < 0xC0:
            skip += 1
        data = data[skip:]
    return data.decode("utf-8", errors="replace")


def _last_log_line(path: Path) -> str:
    lines = [line.strip() for line in _decode_tail(*_tail_bytes(path, 4096)).splitlines()]
    lines = [line for line in lines if line]
    if not lines:
        return ""
    line = lines[-1]
    return line if len(line) <= ERROR_LINE_CHARS else line[: ERROR_LINE_CHARS - 3] + "..."


class JobQueue:
    """Commit and diff jobs for one server process; all shared state sits behind one lock."""

    def __init__(
        self,
        root: Path,
        launcher: Launcher,
        *,
        approved: bool,
        local: bool = False,
        max_jobs: int | None = 5,
        env: Mapping[str, str] | None = None,
        clock: Callable[[], float] = time.time,
    ) -> None:
        if max_jobs is not None and max_jobs < 0:
            raise ValueError(f"max_jobs must be 0 or more, got {max_jobs}")
        self._root = Path(root)
        self._folder = self._root / JOBS_FOLDER
        self._launcher = launcher
        self._approved = bool(approved)
        self.local = local
        self._max_jobs = max_jobs
        self._env = dict(os.environ if env is None else env)
        self._clock = clock
        self._lock = threading.Lock()
        self._wake = threading.Condition(self._lock)
        self._run_lock = threading.Lock()  # one job at a time, whether run by the worker or run_next
        self._jobs: dict[str, dict] = {}
        self._seq: dict[str, int] = {}  # submission order: created_at has whole seconds and ids end in random hex
        self._queue: collections.deque[str] = collections.deque()  # queued ids, oldest first
        self._accepted = 0
        self._worker: threading.Thread | None = None
        self._stopping = False
        self._load()

    # --- state and limits ---

    @property
    def approved(self) -> bool:
        return self._approved

    @property
    def max_jobs(self) -> int | None:
        return self._max_jobs

    def jobs_left(self) -> int | None:
        with self._lock:
            return None if self._max_jobs is None else max(0, self._max_jobs - self._accepted)

    def check_can_submit(self) -> None:
        with self._lock:
            self._check_can_submit()

    def _check_can_submit(self) -> None:
        if not self.local and not self._approved:
            raise SpendRefused(
                "spend is not approved, so this server accepts no commit or diff jobs; "
                f"restart it with `{ENV_VAR}=1 uv run revenant serve`"
            )
        if self._max_jobs is not None and self._accepted >= self._max_jobs:
            raise JobLimit(
                f"this server has accepted its limit of {self._max_jobs} jobs (follow-up diffs count); "
                "restart it, with a higher --max-jobs if needed, to run more"
            )

    # --- submitting ---

    def submit_commit(
        self,
        commit: str,
        video: str | os.PathLike[str],
        *,
        place: str | None = None,
        then_diff: str | None = None,
        priors: str = "none",
    ) -> dict:
        """Queue `revenant commit <video> --name <commit>`; with `then_diff`, a succeeded job queues
        the diff `then_diff` -> `commit`."""
        check_name("commit", commit)
        if place is not None:
            check_name("place", place)
        if then_diff is not None:
            check_name("then_diff", then_diff)
            if then_diff == commit:
                raise BadRequest("a commit cannot be diffed against itself")
        args = ["commit", str(Path(video).absolute()), "--name", commit]
        if priors not in PRIOR_MODES:
            raise BadRequest("priors must be none, depth or walls")
        if priors != "none":
            args.extend(("--priors", priors))
        if self.local:
            args.append("--local")
        with self._lock:
            self._check_can_submit()
            for job in self._jobs.values():
                if job["kind"] == "commit" and job["state"] in ACTIVE and job["commit"] == commit:
                    raise Conflict(f"commit {commit} already has a {job['state']} job ({job['id']})")
            job = self._add("commit", args, commit=commit, place=place, then_diff=then_diff)
            return _copy(job)

    def submit_diff(self, older: str, newer: str, *, parent: str | None = None, repeat: str | None = None) -> dict:
        """Queue a diff with rendered comparison views; with `repeat`, `--repeat-before <repeat>`.
        The caller checks the repeat's eligibility (pipeline.repeat) before submitting."""
        with self._lock:
            return _copy(self._submit_diff(older, newer, parent, repeat))

    def _submit_diff(self, older: str, newer: str, parent: str | None, repeat: str | None = None) -> dict:
        check_name("older", older)
        check_name("newer", newer)
        try:
            diff_dir(self._root, older, newer)  # refuses the same name twice and names holding "__"
        except ValueError as exc:
            raise BadRequest(str(exc)) from None
        if repeat is not None:
            check_name("repeat_before", repeat)
            if repeat in (older, newer):
                raise BadRequest("repeat_before must be a third commit, not the older or newer one")
            try:
                diff_dir(self._root, older, repeat)  # the alignment folder <older>__<repeat>
            except ValueError as exc:
                raise BadRequest(str(exc)) from None
        if parent is not None and (not isinstance(parent, str) or JOB_ID.fullmatch(parent) is None):
            raise BadRequest(f"parent must be a job id, got {parent!r}")
        self._check_can_submit()
        for job in self._jobs.values():
            if job["kind"] == "diff" and job["state"] in ACTIVE and (job["older"], job["newer"]) == (older, newer):
                raise Conflict(f"the diff {older} -> {newer} already has a {job['state']} job ({job['id']})")
            if repeat is not None and job["kind"] == "diff" and job["state"] in ACTIVE:
                if (job["older"], job["newer"]) == (older, repeat):
                    raise Conflict(
                        f"the repeat alignment {older} -> {repeat} has a {job['state']} job ({job['id']}); "
                        "submit the repeat-checked diff after it finishes"
                    )
        parent_job = self._jobs.get(parent) if parent is not None else None
        place = parent_job["place"] if parent_job is not None else None
        args = ["diff", older, newer, "--views", str(DIFF_VIEWS)]
        if self.local:
            args.append("--local")
        if repeat is not None:
            args.extend(("--repeat-before", repeat))
        return self._add("diff", args, older=older, newer=newer, place=place, parent=parent, repeat=repeat)

    def _add(self, kind: str, args: list[str], **fields: object) -> dict:
        """Record a queued job on disk, then in memory, and wake the worker. Caller holds the lock."""
        t = float(self._clock())
        job = dict.fromkeys(JOB_FIELDS)
        job.update(fields)
        job.update(id=self._new_id(t), kind=kind, state="queued", created_at=_iso(t), args=list(args))
        self._save(job)
        self._remember(job)
        self._queue.append(job["id"])
        self._accepted += 1
        self._wake.notify_all()
        return job

    def _new_id(self, t: float) -> str:
        prefix = datetime.fromtimestamp(t, UTC).strftime("j-%Y%m%d-%H%M%S-")
        while True:
            job_id = prefix + _random_hex()
            if job_id not in self._jobs and not self._record_path(job_id).exists():
                return job_id

    # --- reading ---

    def get(self, job_id: str) -> dict:
        with self._lock:
            return _copy(self._known(job_id))

    def list(self, limit: int = 50) -> list[dict]:
        """Newest first, in submission order (earlier servers' jobs by `created_at`, then id)."""
        with self._lock:
            jobs = sorted(self._jobs.values(), key=lambda j: self._seq[j["id"]], reverse=True)
            return [_copy(job) for job in jobs[: max(0, limit)]]

    def latest_for(self, commit: str) -> dict | None:
        """The newest commit job with this `commit` or diff job with this `newer`; None if there is none."""
        with self._lock:
            matches = [
                job
                for job in self._jobs.values()
                if (job["kind"] == "commit" and job["commit"] == commit)
                or (job["kind"] == "diff" and job["newer"] == commit)
            ]
            if not matches:
                return None
            return _copy(max(matches, key=lambda j: self._seq[j["id"]]))

    def log_tail(self, job_id: str, max_bytes: int = 8192) -> str:
        """The last `max_bytes` of the job's log as text; "" while there is no log."""
        with self._lock:
            self._known(job_id)
        return _decode_tail(*_tail_bytes(self._log_path(job_id), max_bytes))

    def _known(self, job_id: object) -> dict:
        if not isinstance(job_id, str) or JOB_ID.fullmatch(job_id) is None or job_id not in self._jobs:
            raise NotFound(f"no job {job_id!r}")
        return self._jobs[job_id]

    # --- running ---

    def run_next(self) -> dict | None:
        """Run the oldest queued job in this thread and return its final record; None when none is queued."""
        with self._run_lock:
            with self._lock:
                if self._stopping or not self._queue:
                    return None
                job = self._jobs[self._queue.popleft()]
                started = float(self._clock())
                job["state"], job["started_at"] = "running", _iso(started)
                self._save(job)
                job_id, args = job["id"], list(job["args"])
            log_path = self._log_path(job_id)
            exit_code: int | None = None
            error: str | None
            try:
                exit_code = int(self._launcher.launch(args, dict(self._env), log_path, REPO_ROOT))
            except Exception as exc:  # the job fails; the queue goes on
                error = f"{type(exc).__name__}: {exc}"
            else:
                error = self._judge(job, exit_code, started, log_path)
            with self._lock:
                job.update(
                    state="failed" if error else "succeeded",
                    exit_code=exit_code,
                    error=error,
                    finished_at=_iso(float(self._clock())),
                )
                if job["state"] == "succeeded" and job["kind"] == "commit" and job["then_diff"]:
                    try:
                        job["followup"] = self._submit_diff(job["then_diff"], job["commit"], job_id)["id"]
                    except ApiError as exc:
                        job["note"] = f"follow-up diff {job['then_diff']} -> {job['commit']} skipped: {exc.message}"
                self._save(job)
                return _copy(job)

    def _judge(self, job: dict, exit_code: int, started: float, log_path: Path) -> str | None:
        """None when the job succeeded, else why it failed (docs/api.md, Shapes -> job)."""
        if job["kind"] == "commit":
            if exit_code != 0:
                return self._exit_error(exit_code, log_path)
            report = read_report(run_paths(self._root, job["commit"]))
            if report is None:
                return f"exit 0 but {job['commit']}/report.json is missing or unreadable"
            status = report.get("status")
            if status == "completed":
                return None
            failure = report.get("failure")
            detail = failure.get("description") if isinstance(failure, dict) else None
            return f"report status {status}" + (f": {detail}" if detail else "")
        if exit_code == 0:
            return None
        if exit_code == 1:
            report_path = diff_dir(self._root, job["older"], job["newer"]) / "report.json"
            report = _read_json_object(report_path)
            if report is not None and report.get("status") == "no_diff":
                try:
                    mtime = report_path.stat().st_mtime
                except OSError:
                    mtime = -math.inf
                # started_at is kept to the second, so a report written in that second counts as fresh
                if mtime >= math.floor(started):
                    return None
                return "exit 1 and the no_diff report.json is older than this job"
        return self._exit_error(exit_code, log_path)

    @staticmethod
    def _exit_error(exit_code: int, log_path: Path) -> str:
        line = _last_log_line(log_path)
        return f"exit {exit_code}: {line}" if line else f"exit {exit_code}"

    # --- the worker thread ---

    def start(self) -> None:
        """Start the one worker thread (no-op while it runs). It runs queued jobs in order."""
        with self._lock:
            if self._worker is not None and self._worker.is_alive():
                return
            self._stopping = False
            self._worker = threading.Thread(target=self._work, name="revenant-jobs", daemon=True)
            self._worker.start()

    def stop(self, timeout: float | None = 5, *, interrupt_running: bool = False) -> bool:
        """Stop after the current job, or interrupt it for shutdown. Return True once the worker ends."""
        with self._lock:
            self._stopping = True
            self._wake.notify_all()
            worker = self._worker
        if interrupt_running:
            interrupt = getattr(self._launcher, "interrupt", None)
            if interrupt is not None:
                interrupt()
        if worker is None:
            return True
        worker.join(timeout)
        return not worker.is_alive()

    def _work(self) -> None:
        while True:
            with self._lock:
                while not self._queue and not self._stopping:
                    self._wake.wait()
                if self._stopping:
                    return
            try:
                self.run_next()
            except Exception as exc:  # e.g. a record that cannot be written; keep serving the queue
                print(f"revenant jobs: {type(exc).__name__}: {exc}", file=sys.stderr)

    # --- files ---

    def _record_path(self, job_id: str) -> Path:
        return self._folder / f"{job_id}.json"

    def _log_path(self, job_id: str) -> Path:
        return self._folder / f"{job_id}.log"

    def _save(self, job: dict) -> None:
        atomic_write_json(self._record_path(job["id"]), job)

    def _remember(self, job: dict) -> None:
        self._seq[job["id"]] = len(self._seq)
        self._jobs[job["id"]] = job

    def _load(self) -> None:
        """Read earlier records; unfinished ones become failed, since their child is gone."""
        if not self._folder.is_dir():
            return
        jobs = [job for path in self._folder.glob("*.json") if (job := _read_job(path)) is not None]
        for job in sorted(jobs, key=lambda j: (j["created_at"], j["id"])):
            if job["state"] in ACTIVE:
                job.update(state="failed", error=STOPPED_ERROR, finished_at=_iso(float(self._clock())))
                self._save(job)
            self._remember(job)
