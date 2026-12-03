"""Jobs of one hosted-site account (docs/site.md): the JobQueue records, run in Modal job containers.

The hosted site keeps each account's outputs on a Modal Volume. The web container never runs a
job: `SiteJobQueue` writes the queued record exactly like JobQueue, then calls `dispatch(job_id)`,
which commits the Volume and spawns one job container (infra/modal/site.py `run_job`). That
container builds its own SiteJobQueue over the same folder and calls `run_job(job_id)`, which runs
the CLI in-process through `InProcessLauncher`; a succeeded commit's follow-up diff is dispatched
the same way. Records are read from disk again on every call, because another container writes them.

Limits (owner decisions in docs/site.md): an account must be approved to run jobs, may start
`daily_limit` jobs per 24 hours (follow-up diffs do not count), and the whole site runs at most
`max_active` jobs at once. A record left queued or running longer than `stale_after_s` is shown as
failed: its container is gone (a Modal timeout), so it will never finish.
"""

from __future__ import annotations

import io
import os
import sys
import tempfile
import threading
import time
import traceback
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path

from api.common import ApiError, JobLimit, SpendRefused
from api.jobs import ACTIVE, JobQueue, _copy, _iso, _read_job

STALE_ERROR = "the job container stopped before this job finished; submit it again"
REFRESH_S = 1.0  # read the records again at most once a second per account


class DispatchFailed(ApiError):
    status, code = 503, "dispatch_failed"


def _created(job: dict) -> float:
    try:
        return datetime.strptime(job["created_at"], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=UTC).timestamp()
    except (TypeError, ValueError):
        return 0.0


class SiteJobQueue(JobQueue):
    """JobQueue for one account of the hosted site; see the module docstring."""

    def __init__(
        self,
        root: Path,
        launcher: object,
        *,
        approved: bool,
        dispatch: Callable[[str], None],
        refusal: str = "this account cannot start jobs yet",
        daily_limit: int = 3,
        max_active: int = 4,
        site_active: Callable[[], int] = lambda: 0,
        stale_after_s: float = 6 * 3600,
        runner: bool = False,
        env: Mapping[str, str] | None = None,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self._dispatch = dispatch
        self._refusal = refusal
        self._daily_limit = daily_limit
        self._max_active = max_active
        self._site_active = site_active
        self._stale_after_s = stale_after_s
        self._runner = runner  # inside a job container: only follow-ups are submitted there
        self._loaded_at = -float("inf")
        self.site_info: dict | None = None
        super().__init__(root, launcher, approved=approved, max_jobs=None, env=env, clock=clock)

    # --- records from disk ---

    def _load(self) -> None:
        """Every record as written; stale unfinished ones read as failed (nothing is rewritten)."""
        self._jobs.clear()
        self._seq.clear()
        self._loaded_at = time.monotonic()
        if not self._folder.is_dir():
            return
        now = float(self._clock())
        jobs = [job for path in self._folder.glob("*.json") if (job := _read_job(path)) is not None]
        for job in sorted(jobs, key=lambda j: (j["created_at"], j["id"])):
            if job["state"] in ACTIVE and now - _created(job) > self._stale_after_s:
                job.update(state="failed", error=STALE_ERROR)
            self._remember(job)

    def refresh(self, *, force: bool = False) -> None:
        with self._lock:
            if force or time.monotonic() - self._loaded_at >= REFRESH_S:
                self._load()

    def get(self, job_id: str) -> dict:
        self.refresh()
        return super().get(job_id)

    def list(self, limit: int = 50) -> list[dict]:
        self.refresh()
        return super().list(limit)

    def latest_for(self, commit: str) -> dict | None:
        self.refresh()
        return super().latest_for(commit)

    def log_tail(self, job_id: str, max_bytes: int = 8192) -> str:
        self.refresh()
        return super().log_tail(job_id, max_bytes)

    # --- limits ---

    def _used_today(self) -> int:
        now = float(self._clock())
        return sum(1 for j in self._jobs.values() if j.get("parent") is None and now - _created(j) < 86400)

    def jobs_left(self) -> int | None:
        if not self._approved:
            return 0
        with self._lock:
            return max(0, self._daily_limit - self._used_today())

    def check_can_submit(self) -> None:
        self.refresh(force=True)
        super().check_can_submit()

    def _check_can_submit(self) -> None:
        if self._runner:
            return  # a follow-up diff of a commit this account was allowed to start
        if not self._approved:
            raise SpendRefused(self._refusal)
        if self._used_today() >= self._daily_limit:
            raise JobLimit(
                f"this account has started its {self._daily_limit} jobs for the last 24 hours; try again later"
            )
        if self._site_active() >= self._max_active:
            raise JobLimit("the site is running as many jobs as it may right now; try again in a few minutes")

    def submit_commit(self, *args: object, **kwargs: object) -> dict:
        self.refresh(force=True)
        return super().submit_commit(*args, **kwargs)

    def submit_diff(self, *args: object, **kwargs: object) -> dict:
        self.refresh(force=True)
        return super().submit_diff(*args, **kwargs)

    # --- starting and running ---

    def _add(self, kind: str, args: list[str], **fields: object) -> dict:
        """Write the queued record, then start its job container. The caller holds the lock."""
        job = super()._add(kind, args, **fields)
        self._queue.clear()  # this process never runs queued jobs by itself
        try:
            self._dispatch(job["id"])
        except Exception as exc:
            job.update(
                state="failed",
                error=f"could not start the job: {type(exc).__name__}",
                finished_at=_iso(float(self._clock())),
            )
            self._save(job)
            if not self._runner:
                raise DispatchFailed("the job could not be started; try again in a few minutes") from exc
        return job

    def start(self) -> None:  # no worker thread: job containers run the jobs
        return None

    def run_job(self, job_id: str) -> dict:
        """Run the queued job `job_id` here (in its job container) and return its final record."""
        self.refresh(force=True)
        with self._lock:
            job = self._known(job_id)
            if job["state"] != "queued":
                return _copy(job)
            self._queue.clear()
            self._queue.append(job_id)
        result = self.run_next()
        return result if result is not None else self.get(job_id)


class _LogSink(io.TextIOBase):
    """A text stream that appends to the job log and closes it again after every line.

    A Modal Volume commits closed files in the background, so the web container sees the log grow
    while the job runs; a file held open for the whole job would only appear at the end."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._lock = threading.Lock()
        self._pending = ""

    def writable(self) -> bool:
        return True

    def write(self, text: str) -> int:
        with self._lock:
            self._pending += text
            if "\n" in self._pending:
                done, _, self._pending = self._pending.rpartition("\n")
                self._append((done + "\n").encode("utf-8", "replace"))
        return len(text)

    def flush(self) -> None:
        with self._lock:
            if self._pending:
                self._append(self._pending.encode("utf-8", "replace"))
                self._pending = ""

    def append_bytes(self, data: bytes) -> None:
        with self._lock:
            self._append(data)

    def _append(self, data: bytes) -> None:
        with open(self.path, "ab") as f:
            f.write(data)


class InProcessLauncher:
    """Runs `pipeline.cli` in this process with the job's environment, its output in the job log.

    For job containers only (one job per container): the CLI then reaches Modal with the
    container's own identity. sys.stdout and sys.stderr write to the log line by line. File
    descriptors 1 and 2 (ffprobe and other tools) go to a scratch file that is copied into the log
    every POLL_S seconds."""

    POLL_S = 2.0

    def __init__(self) -> None:
        self._lock = threading.Lock()

    def launch(self, args: Sequence[str], env: Mapping[str, str], log_path: Path, cwd: Path) -> int:
        from pipeline.cli import main

        log_path = Path(log_path)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        sink = _LogSink(log_path)
        with self._lock, tempfile.TemporaryFile() as scratch:
            saved_env, saved_cwd = dict(os.environ), os.getcwd()
            sys.stdout.flush()
            sys.stderr.flush()
            saved = os.dup(1), os.dup(2)
            os.dup2(scratch.fileno(), 1)
            os.dup2(scratch.fileno(), 2)
            streams = sys.stdout, sys.stderr  # Modal (and pytest) replace these with their writers
            sys.stdout = sys.stderr = sink
            stop = threading.Event()
            read_at = [0]

            def pump() -> None:
                size = os.fstat(scratch.fileno()).st_size
                if size > read_at[0]:
                    sink.flush()
                    sink.append_bytes(os.pread(scratch.fileno(), size - read_at[0], read_at[0]))
                    read_at[0] = size

            def pump_loop() -> None:
                while not stop.wait(self.POLL_S):
                    pump()

            pumper = threading.Thread(target=pump_loop, name="revenant-job-log", daemon=True)
            pumper.start()
            try:
                os.environ.clear()
                os.environ.update(env)
                os.chdir(cwd)
                try:
                    return int(main(list(args)) or 0)
                except SystemExit as exc:
                    return exc.code if isinstance(exc.code, int) else 1
                except BaseException:
                    traceback.print_exc()
                    return 1
            finally:
                stop.set()
                pumper.join()
                os.dup2(saved[0], 1)
                os.dup2(saved[1], 2)
                os.close(saved[0])
                os.close(saved[1])
                pump()
                sink.flush()
                sys.stdout, sys.stderr = streams
                os.environ.clear()
                os.environ.update(saved_env)
                os.chdir(saved_cwd)


def count_active(users_root: Path, *, stale_after_s: float = 6 * 3600, now: float | None = None) -> int:
    """Queued and running jobs over every account under `users_root` (`<uid>/outputs/_jobs/`)."""
    now = time.time() if now is None else now
    total = 0
    for path in Path(users_root).glob("*/outputs/_jobs/*.json"):
        job = _read_job(path)
        if job is not None and job["state"] in ACTIVE and now - _created(job) <= stale_after_s:
            total += 1
    return total
