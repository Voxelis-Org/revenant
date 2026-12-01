"""Tests for api/jobs.py (docs/api.md: Spend, Storage, Shapes -> job, Modules -> api/jobs.py).

CPU only, on tmp_path, with a FakeLauncher: no `revenant commit` or `revenant diff` child ever
starts. Approval reaches the queue only as `approved=True`; the spend variable is never set.
"""

from __future__ import annotations

import collections
import json
import os
import sys
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import pytest

import api.jobs as jobs_module
from api.common import JOB_ID, BadRequest, Conflict, JobLimit, NotFound, SpendRefused
from api.jobs import JOB_FIELDS, REPO_ROOT, STOPPED_ERROR, JobQueue, SubprocessLauncher
from pipeline.fsutil import atomic_write_json
from pipeline.paths import diff_dir

SPEND_VAR = "REVENANT_APPROVED_SPEND"
T0 = 1_767_225_600.0  # 2026-01-01T00:00:00Z
WAIT = 10.0  # seconds a thread test waits for an event before it fails


class Clock:
    """A fake `clock`: starts at T0 and moves `step` seconds on every call (0 = fixed)."""

    def __init__(self, step: float = 0.0) -> None:
        self.t = T0
        self.step = step

    def __call__(self) -> float:
        t = self.t
        self.t += self.step
        return t


@dataclass
class Outcome:
    """What one fake child does: write a log and reports, then return `code` or raise."""

    code: int = 0
    log: str = ""
    commit_status: str | None = "completed"  # commit jobs: Report status written, None = no report
    diff_status: str | None = None  # diff jobs: report.json status written, None = no report
    raises: Exception | None = None


@dataclass
class Call:
    args: list[str]
    env: dict[str, str]
    log_path: Path
    cwd: Path
    record: dict  # the job record on disk when the child started


class FakeLauncher:
    """Records every launch, plays scripted outcomes (default: success) and calls `hook` mid-run."""

    def __init__(self, root: Path, outcomes: Sequence[Outcome] = (), hook: Callable[[Call], None] | None = None):
        self.root = root
        self.outcomes = collections.deque(outcomes)
        self.hook = hook
        self.calls: list[Call] = []

    def launch(self, args: Sequence[str], env: Mapping[str, str], log_path: Path, cwd: Path) -> int:
        record = json.loads(Path(log_path).with_suffix(".json").read_text())
        call = Call(list(args), dict(env), Path(log_path), Path(cwd), record)
        self.calls.append(call)
        outcome = self.outcomes.popleft() if self.outcomes else Outcome()
        if outcome.log:
            Path(log_path).write_text(outcome.log, encoding="utf-8")
        if args[0] == "commit" and outcome.commit_status is not None:
            atomic_write_json(
                self.root / args[3] / "report.json", {"commit_name": args[3], "status": outcome.commit_status}
            )
        if args[0] == "diff" and outcome.diff_status is not None:
            report = {"older": args[1], "newer": args[2], "status": outcome.diff_status, "reason": "test"}
            atomic_write_json(diff_dir(self.root, args[1], args[2]) / "report.json", report)
        if self.hook is not None:
            self.hook(call)
        if outcome.raises is not None:
            raise outcome.raises
        return outcome.code


def make_queue(
    root: Path, launcher: FakeLauncher | None = None, *, clock: Clock | None = None, **kwargs: object
) -> tuple[JobQueue, FakeLauncher]:
    launcher = launcher or FakeLauncher(root)
    kwargs.setdefault("approved", True)
    kwargs.setdefault("env", {"PATH": "/usr/bin"})
    return JobQueue(root, launcher, clock=clock or Clock(), **kwargs), launcher  # type: ignore[arg-type]


def on_disk(root: Path, job_id: str) -> dict:
    return json.loads((root / "_jobs" / f"{job_id}.json").read_text())


def video(root: Path) -> Path:
    return root / "in" / "clip.mp4"


# --- spend, names and limits -------------------------------------------------------------------


def test_spend_refused_when_not_approved_and_nothing_written(tmp_path: Path) -> None:
    q, launcher = make_queue(tmp_path, approved=False)
    assert q.approved is False
    with pytest.raises(SpendRefused) as err:
        q.check_can_submit()
    assert f"{SPEND_VAR}=1 uv run revenant serve" in err.value.message
    with pytest.raises(SpendRefused):
        q.submit_commit("b", video(tmp_path), place="desk", then_diff="a")
    with pytest.raises(SpendRefused):
        q.submit_diff("a", "b")
    assert not (tmp_path / "_jobs").exists()
    assert q.list() == [] and q.run_next() is None and launcher.calls == []
    assert q.jobs_left() == 5
    assert SPEND_VAR not in os.environ


@pytest.mark.parametrize(
    "submit",
    [
        lambda q, v: q.submit_commit("Bad Name", v),
        lambda q, v: q.submit_commit("../b", v),
        lambda q, v: q.submit_commit("b", v, place="Desk!"),
        lambda q, v: q.submit_commit("b", v, then_diff="x/y"),
        lambda q, v: q.submit_commit("b", v, then_diff="b"),
        lambda q, v: q.submit_diff("a", "a"),
        lambda q, v: q.submit_diff("a__x", "b"),
        lambda q, v: q.submit_diff("a", "x__b"),
        lambda q, v: q.submit_diff("a", "_jobs"),
        lambda q, v: q.submit_diff(None, "b"),
        lambda q, v: q.submit_diff("a", "b", parent="not-a-job"),
    ],
)
def test_bad_names_are_bad_requests_and_cost_nothing(tmp_path: Path, submit: Callable) -> None:
    q, _ = make_queue(tmp_path, max_jobs=1)
    with pytest.raises(BadRequest):
        submit(q, video(tmp_path))
    assert not (tmp_path / "_jobs").exists()
    assert q.jobs_left() == 1


def test_job_limit_counts_accepted_submissions_and_never_refunds(tmp_path: Path) -> None:
    q, _ = make_queue(tmp_path, max_jobs=2)
    assert q.jobs_left() == 2
    q.submit_commit("a", video(tmp_path))
    assert q.jobs_left() == 1
    q.submit_diff("x", "y")
    assert q.jobs_left() == 0
    with pytest.raises(JobLimit):
        q.check_can_submit()
    with pytest.raises(JobLimit):
        q.submit_commit("c", video(tmp_path))
    with pytest.raises(JobLimit):
        q.submit_diff("y", "z")
    q.run_next()
    q.run_next()
    assert q.jobs_left() == 0  # finished jobs still count
    assert len(list((tmp_path / "_jobs").glob("*.json"))) == 2

    zero, _ = make_queue(tmp_path / "zero", max_jobs=0)
    assert zero.jobs_left() == 0
    with pytest.raises(JobLimit):
        zero.check_can_submit()
    with pytest.raises(ValueError):
        make_queue(tmp_path / "neg", max_jobs=-1)


def test_spend_is_checked_before_the_job_limit(tmp_path: Path) -> None:
    q, _ = make_queue(tmp_path, approved=False, max_jobs=0)
    with pytest.raises(SpendRefused):
        q.check_can_submit()


# --- conflicts ---------------------------------------------------------------------------------


def test_conflict_on_duplicate_active_jobs_and_none_once_finished(tmp_path: Path) -> None:
    seen: list[str] = []
    q: JobQueue

    def hook(call: Call) -> None:  # submitted while the first commit job is running
        try:
            q.submit_commit("b", video(tmp_path))
        except Conflict as exc:
            seen.append(exc.message)

    launcher = FakeLauncher(tmp_path, hook=hook)
    q, _ = make_queue(tmp_path, launcher, max_jobs=10)
    first = q.submit_commit("b", video(tmp_path))
    with pytest.raises(Conflict):
        q.submit_commit("b", video(tmp_path))  # queued
    q.submit_diff("a", "b")
    with pytest.raises(Conflict):
        q.submit_diff("a", "b")
    q.submit_diff("b", "a")  # the other direction is another diff
    q.submit_commit("a", video(tmp_path))  # a diff job with newer "a" does not block a commit job "a"
    assert q.jobs_left() == 6  # refused submissions cost nothing

    assert q.run_next()["id"] == first["id"]
    assert len(seen) == 1 and "running" in seen[0] and first["id"] in seen[0]
    launcher.hook = None
    again = q.submit_commit("b", video(tmp_path))  # the first one has finished
    assert again["state"] == "queued" and again["id"] != first["id"]
    q.run_next()  # the diff a -> b
    assert q.submit_diff("a", "b")["state"] == "queued"


# --- records and state transitions -------------------------------------------------------------


def test_commit_job_lifecycle_on_disk(tmp_path: Path) -> None:
    q, launcher = make_queue(tmp_path, env={"PATH": "/usr/bin", "OTHER": "x"})
    job = q.submit_commit("b", video(tmp_path), place="desk")

    assert tuple(job) == JOB_FIELDS
    assert JOB_ID.fullmatch(job["id"]) and job["id"].startswith("j-20260101-000000-")
    assert job == {
        "id": job["id"],
        "kind": "commit",
        "commit": "b",
        "older": None,
        "newer": None,
        "place": "desk",
        "state": "queued",
        "exit_code": None,
        "error": None,
        "note": None,
        "created_at": "2026-01-01T00:00:00Z",
        "started_at": None,
        "finished_at": None,
        "args": ["commit", str(video(tmp_path)), "--name", "b"],
        "then_diff": None,
        "parent": None,
        "followup": None,
        "repeat": None,
    }
    assert on_disk(tmp_path, job["id"]) == job == q.get(job["id"])

    done = q.run_next()
    (call,) = launcher.calls
    assert call.args == job["args"]
    assert call.env == {"PATH": "/usr/bin", "OTHER": "x"}
    assert call.cwd == REPO_ROOT and (REPO_ROOT / "pipeline" / "cli.py").is_file()
    assert call.log_path == tmp_path / "_jobs" / f"{job['id']}.log"
    assert call.record == {**job, "state": "running", "started_at": "2026-01-01T00:00:00Z"}
    assert done == {
        **job,
        "state": "succeeded",
        "exit_code": 0,
        "started_at": "2026-01-01T00:00:00Z",
        "finished_at": "2026-01-01T00:00:00Z",
    }
    assert on_disk(tmp_path, job["id"]) == done == q.get(job["id"])
    assert q.run_next() is None


def test_relative_video_path_is_stored_absolute(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    q, _ = make_queue(tmp_path)
    assert q.submit_commit("b", "clip.mov")["args"][1] == str(Path.cwd() / "clip.mov")


def test_children_get_a_copy_of_the_environment_taken_at_construction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("REVENANT_TEST_MARKER", "before")
    launcher = FakeLauncher(tmp_path)
    q = JobQueue(tmp_path, launcher, approved=True, clock=Clock())
    monkeypatch.setenv("REVENANT_TEST_MARKER", "after")
    q.submit_diff("a", "b")
    q.run_next()
    assert launcher.calls[0].env["REVENANT_TEST_MARKER"] == "before"
    assert SPEND_VAR not in launcher.calls[0].env


@pytest.mark.parametrize(
    ("outcome", "error_part"),
    [
        (Outcome(code=0, commit_status="cameras_done"), "report status cameras_done"),
        (Outcome(code=0, commit_status=None), "report.json is missing"),
        (
            Outcome(code=3, commit_status=None, log="decoding\nframes and cameras run on Modal\n\n"),
            "exit 3: frames and",
        ),
        (Outcome(code=1, commit_status="completed"), "exit 1"),  # a completed report from an earlier run
    ],
)
def test_commit_job_fails_unless_exit_0_and_report_completed(tmp_path: Path, outcome: Outcome, error_part: str) -> None:
    q, _ = make_queue(tmp_path, FakeLauncher(tmp_path, [outcome]))
    job = q.submit_commit("b", video(tmp_path), then_diff="a")
    done = q.run_next()
    assert done["state"] == "failed" and done["exit_code"] == outcome.code
    assert error_part in done["error"]
    assert on_disk(tmp_path, job["id"]) == done
    assert [j["id"] for j in q.list()] == [job["id"]]  # no follow-up diff after a failure
    assert q.jobs_left() == 4


def test_commit_failure_quotes_the_report_failure(tmp_path: Path) -> None:
    q, _ = make_queue(tmp_path, FakeLauncher(tmp_path, [Outcome(code=0, commit_status=None)]))
    atomic_write_json(tmp_path / "b" / "report.json", {"status": "failed", "failure": {"description": "too dark"}})
    q.submit_commit("b", video(tmp_path))
    assert q.run_next()["error"] == "report status failed: too dark"


def test_diff_job_succeeds_on_exit_0(tmp_path: Path) -> None:
    q, launcher = make_queue(tmp_path)
    job = q.submit_diff("a", "b")
    assert (job["kind"], job["commit"], job["older"], job["newer"]) == ("diff", None, "a", "b")
    assert job["args"] == ["diff", "a", "b", "--views", "3"]
    done = q.run_next()
    assert launcher.calls[0].args == job["args"]
    assert (done["state"], done["exit_code"], done["error"]) == ("succeeded", 0, None)
    assert on_disk(tmp_path, job["id"]) == done


def test_diff_exit_1_with_a_fresh_no_diff_report_succeeds(tmp_path: Path) -> None:
    q, _ = make_queue(tmp_path, FakeLauncher(tmp_path, [Outcome(code=1, diff_status="no_diff")]))
    q.submit_diff("a", "b")
    done = q.run_next()
    assert (done["state"], done["exit_code"], done["error"]) == ("succeeded", 1, None)


def test_diff_exit_1_with_a_stale_no_diff_report_fails(tmp_path: Path) -> None:
    report = diff_dir(tmp_path, "a", "b") / "report.json"
    atomic_write_json(report, {"older": "a", "newer": "b", "status": "no_diff"})
    os.utime(report, (T0 - 3600, T0 - 3600))  # written an hour before the job starts
    q, _ = make_queue(tmp_path, FakeLauncher(tmp_path, [Outcome(code=1, log="Traceback ...\nKeyError: 'x'\n")]))
    q.submit_diff("a", "b")
    done = q.run_next()
    assert (done["state"], done["exit_code"]) == ("failed", 1)
    assert "older than this job" in done["error"]


@pytest.mark.parametrize(
    "outcome", [Outcome(code=1, diff_status="diff"), Outcome(code=1), Outcome(code=2, log="bad\n")]
)
def test_diff_fails_on_other_exits(tmp_path: Path, outcome: Outcome) -> None:
    q, _ = make_queue(tmp_path, FakeLauncher(tmp_path, [outcome]))
    q.submit_diff("a", "b")
    done = q.run_next()
    assert done["state"] == "failed" and done["error"].startswith(f"exit {outcome.code}")


def test_launcher_exception_fails_the_job_and_the_queue_goes_on(tmp_path: Path) -> None:
    launcher = FakeLauncher(tmp_path, [Outcome(raises=RuntimeError("no python")), Outcome()])
    q, _ = make_queue(tmp_path, launcher)
    first = q.submit_commit("b", video(tmp_path))
    second = q.submit_diff("a", "b")
    done = q.run_next()
    assert done["id"] == first["id"]
    assert (done["state"], done["exit_code"], done["error"]) == ("failed", None, "RuntimeError: no python")
    assert on_disk(tmp_path, first["id"]) == done
    assert q.run_next()["id"] == second["id"]
    assert q.get(second["id"])["state"] == "succeeded"


# --- follow-up diffs ---------------------------------------------------------------------------


def test_follow_up_diff_after_a_succeeded_commit(tmp_path: Path) -> None:
    q, launcher = make_queue(tmp_path, clock=Clock(step=1.0))
    job = q.submit_commit("b", video(tmp_path), place="desk", then_diff="a")
    assert job["then_diff"] == "a"
    done = q.run_next()
    assert done["state"] == "succeeded" and done["note"] is None
    newest = q.list()[0]
    assert newest["kind"] == "diff" and newest["state"] == "queued"
    assert (newest["older"], newest["newer"], newest["parent"], newest["place"]) == ("a", "b", job["id"], "desk")
    assert done["followup"] == newest["id"] and newest["followup"] is None
    assert on_disk(tmp_path, newest["id"]) == newest
    assert on_disk(tmp_path, job["id"]) == done
    assert q.jobs_left() == 3  # the follow-up counts
    assert q.run_next()["id"] == newest["id"]
    assert launcher.calls[-1].args == ["diff", "a", "b", "--views", "3"]


def test_follow_up_skipped_at_the_job_limit_with_a_note(tmp_path: Path) -> None:
    q, _ = make_queue(tmp_path, max_jobs=1)
    job = q.submit_commit("b", video(tmp_path), then_diff="a")
    done = q.run_next()
    assert done["state"] == "succeeded"
    assert "follow-up diff a -> b skipped" in done["note"] and "limit of 1 jobs" in done["note"]
    assert done["followup"] is None
    assert on_disk(tmp_path, job["id"]) == done
    assert [j["id"] for j in q.list()] == [job["id"]]
    assert q.jobs_left() == 0


def test_follow_up_skipped_when_the_same_diff_is_already_queued(tmp_path: Path) -> None:
    q, _ = make_queue(tmp_path)
    job = q.submit_commit("b", video(tmp_path), then_diff="a")
    by_hand = q.submit_diff("a", "b")
    done = q.run_next()
    assert done["id"] == job["id"] and "skipped" in done["note"] and by_hand["id"] in done["note"]
    assert len(q.list()) == 2 and q.jobs_left() == 3


# --- restart -----------------------------------------------------------------------------------


def test_restart_marks_unfinished_jobs_failed_and_never_reruns_them(tmp_path: Path) -> None:
    restarted: list[tuple[JobQueue, FakeLauncher]] = []

    def hook(call: Call) -> None:  # the server "dies" while the second job runs
        if call.args[0] == "diff":
            restarted.append(make_queue(tmp_path))

    q, _ = make_queue(tmp_path, FakeLauncher(tmp_path, hook=hook), max_jobs=3)
    done = q.submit_commit("b", video(tmp_path))
    running = q.submit_diff("a", "b")
    queued = q.submit_commit("c", video(tmp_path))
    q.run_next()
    jobs_dir = tmp_path / "_jobs"
    (jobs_dir / "garbage.json").write_text("{not json")
    (jobs_dir / "j-20260101-000000-abcdef.json").write_text(json.dumps({**on_disk(tmp_path, done["id"])}))  # wrong id
    (jobs_dir / "list.json").write_text("[]")
    q.run_next()

    (q2, launcher2) = restarted[0]
    assert q2.get(done["id"]) == on_disk(tmp_path, done["id"])
    assert q2.get(done["id"])["state"] == "succeeded"
    for job in (running, queued):
        got = q2.get(job["id"])
        assert (got["state"], got["error"], got["finished_at"]) == ("failed", STOPPED_ERROR, "2026-01-01T00:00:00Z")
        assert got["exit_code"] is None
    # what was on disk when the second queue started: one running, one queued, both now failed
    assert on_disk(tmp_path, queued["id"]) == q2.get(queued["id"])
    assert len(q2.list()) == 3
    with pytest.raises(NotFound):
        q2.get("j-20260101-000000-abcdef")
    assert q2.run_next() is None and launcher2.calls == []
    assert q2.jobs_left() == 5  # the limit is per server process
    assert q2.latest_for("c")["id"] == queued["id"]


# --- reading -----------------------------------------------------------------------------------


def test_list_newest_first_with_limit(tmp_path: Path) -> None:
    q, _ = make_queue(tmp_path, clock=Clock(step=1.0), max_jobs=10)
    ids = [q.submit_commit(name, video(tmp_path))["id"] for name in ("a", "b", "c")]
    assert [j["id"] for j in q.list()] == ids[::-1]
    assert [j["id"] for j in q.list(limit=2)] == ids[:0:-1]
    assert q.list(limit=0) == []
    assert q.list()[0]["created_at"] > q.list()[-1]["created_at"]


def test_same_second_jobs_keep_submission_order(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    hexes = iter(["00000b", "00000a", "00000c", "000001"])
    monkeypatch.setattr(jobs_module, "_random_hex", lambda: next(hexes))
    q, _ = make_queue(tmp_path, max_jobs=10)  # the fake clock stands still: one second for every job
    for name in ("a", "b", "c"):
        q.submit_commit(name, video(tmp_path))
    assert [j["commit"] for j in q.list()] == ["c", "b", "a"]  # not by the random hex
    diff = q.submit_diff("a", "c")  # hex 000001 sorts first, yet it is the newest job for c
    assert q.latest_for("c") == diff
    assert [q.run_next()["commit"] for _ in range(3)] == ["a", "b", "c"]  # runs in submission order


def test_earlier_servers_jobs_load_by_created_at_then_id(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    hexes = iter(["00000b", "00000a"])
    monkeypatch.setattr(jobs_module, "_random_hex", lambda: next(hexes))
    q, _ = make_queue(tmp_path)
    q.submit_commit("a", video(tmp_path))
    q.submit_commit("b", video(tmp_path))
    q2, _ = make_queue(tmp_path)
    assert [j["id"][-1] for j in q2.list()] == ["b", "a"]  # same second: by id once the order is lost


def test_job_id_collision_draws_again(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    hexes = iter(["aaaaaa", "aaaaaa", "bbbbbb"])
    monkeypatch.setattr(jobs_module, "_random_hex", lambda: next(hexes))
    q, _ = make_queue(tmp_path)
    first = q.submit_commit("a", video(tmp_path))
    second = q.submit_commit("b", video(tmp_path))
    assert first["id"] == "j-20260101-000000-aaaaaa"
    assert second["id"] == "j-20260101-000000-bbbbbb"


def test_latest_for(tmp_path: Path) -> None:
    q, _ = make_queue(tmp_path, clock=Clock(step=1.0), max_jobs=10)
    assert q.latest_for("b") is None
    commit_b = q.submit_commit("b", video(tmp_path))
    assert q.latest_for("b") == commit_b
    diff_ab = q.submit_diff("a", "b")
    assert q.latest_for("b") == diff_ab
    assert q.latest_for("a") is None  # a diff is found by its newer commit only
    commit_a = q.submit_commit("a", video(tmp_path))
    assert q.latest_for("a") == commit_a
    assert q.latest_for("zzz") is None and q.latest_for("Not A Name") is None


def test_get_and_list_return_copies(tmp_path: Path) -> None:
    q, _ = make_queue(tmp_path)
    job = q.submit_commit("b", video(tmp_path))
    got = q.get(job["id"])
    got["state"] = "succeeded"
    got["args"].append("--local")
    q.list()[0]["args"].clear()
    assert q.get(job["id"]) == job


@pytest.mark.parametrize("bad", ["", "nope", "j-20260101-000000-ABCDEF", "j-20260101-000000-abcdef", "../x", 7, None])
def test_bad_or_unknown_ids_are_not_found(tmp_path: Path, bad: object) -> None:
    q, _ = make_queue(tmp_path)
    q.submit_commit("b", video(tmp_path))
    with pytest.raises(NotFound):
        q.get(bad)  # type: ignore[arg-type]
    with pytest.raises(NotFound):
        q.log_tail(bad)  # type: ignore[arg-type]


def test_log_tail(tmp_path: Path) -> None:
    text = "step 1\n" + "x" * 10_000 + "\nlast line é\n"
    q, _ = make_queue(tmp_path, FakeLauncher(tmp_path, [Outcome(log=text), Outcome(log="é" * 100)]))
    job = q.submit_commit("b", video(tmp_path))
    assert q.log_tail(job["id"]) == ""  # no log before the job runs
    q.run_next()
    tail = q.log_tail(job["id"])
    assert len(tail.encode()) == 8192 and tail.endswith("last line é\n")
    assert q.log_tail(job["id"], max_bytes=1 << 20) == text
    assert q.log_tail(job["id"], max_bytes=13) == "last line é\n"
    assert q.log_tail(job["id"], max_bytes=0) == ""

    cut = q.submit_diff("a", "b")
    q.run_next()
    assert q.log_tail(cut["id"], max_bytes=101) == "é" * 50  # the half character at the cut is dropped
    (tmp_path / "_jobs" / f"{cut['id']}.log").write_bytes(b"ok \xff\xfe")
    assert q.log_tail(cut["id"]) == "ok ��"


# --- the worker thread -------------------------------------------------------------------------


def test_worker_runs_queued_jobs_in_order(tmp_path: Path) -> None:
    second_started = threading.Event()

    def hook(call: Call) -> None:
        if len(launcher.calls) == 2:
            second_started.set()

    launcher = FakeLauncher(tmp_path, [Outcome(raises=OSError("disk")), Outcome()], hook=hook)
    q, _ = make_queue(tmp_path, launcher, clock=Clock(step=1.0))
    q.start()
    q.start()  # a second start keeps the one worker
    try:
        first = q.submit_commit("b", video(tmp_path))
        second = q.submit_diff("a", "b")
        assert second_started.wait(WAIT)
    finally:
        assert q.stop(timeout=WAIT)
    assert [c.args[0] for c in launcher.calls] == ["commit", "diff"]
    assert q.get(first["id"])["state"] == "failed" and q.get(first["id"])["error"] == "OSError: disk"
    assert q.get(second["id"])["state"] == "succeeded"
    assert on_disk(tmp_path, second["id"]) == q.get(second["id"])


def test_stop_finishes_the_current_job_and_leaves_the_rest_queued(tmp_path: Path) -> None:
    entered, release = threading.Event(), threading.Event()

    def hook(call: Call) -> None:
        entered.set()
        assert release.wait(WAIT)

    launcher = FakeLauncher(tmp_path, hook=hook)
    q, _ = make_queue(tmp_path, launcher)
    first = q.submit_commit("b", video(tmp_path))
    second = q.submit_commit("c", video(tmp_path))
    q.start()
    try:
        assert entered.wait(WAIT)
        assert q.get(first["id"])["state"] == "running"  # readable while the child runs
        assert q.stop(timeout=0) is False  # asked to stop; the current job is still running
    finally:
        release.set()
    assert q.stop(timeout=WAIT)
    assert q.get(first["id"])["state"] == "succeeded"
    assert q.get(second["id"])["state"] == "queued" and len(launcher.calls) == 1


def test_stop_without_start(tmp_path: Path) -> None:
    q, _ = make_queue(tmp_path)
    assert q.stop() is True


# --- SubprocessLauncher (a harmless child only; never pipeline.cli commit or diff) --------------


def test_subprocess_launcher_command_runs_the_cli_module() -> None:
    assert SubprocessLauncher().command(["diff", "a", "b"]) == [sys.executable, "-m", "pipeline.cli", "diff", "a", "b"]


def test_subprocess_launcher_logs_both_streams_and_returns_the_exit_code(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    script = (
        "import os, sys; print('out', os.environ['REVENANT_TEST_VALUE'], sys.argv[1:]); "
        "print('err', file=sys.stderr); sys.exit(4)"
    )
    monkeypatch.setattr(SubprocessLauncher, "command", lambda self, args: [sys.executable, "-c", script, *args])
    log = tmp_path / "_jobs" / "j.log"
    env = {"REVENANT_TEST_VALUE": "hello", "PATH": os.environ.get("PATH", "")}
    code = SubprocessLauncher().launch(["x", "y"], env, log, tmp_path)
    assert code == 4
    text = log.read_text()
    assert "out hello ['x', 'y']" in text and "err" in text


@pytest.mark.skipif(os.name != "posix", reason="POSIX SIGTERM")
def test_shutdown_interrupts_the_active_cli_job(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ready = tmp_path / "child-ready"
    script = """
import sys
import threading
from pathlib import Path
import pipeline.cli as cli

def run_fake_job(args):
    try:
        Path(sys.argv[1]).touch()
        threading.Event().wait(10)
    finally:
        print("child cleanup finished", flush=True)
    return 0

cli._dispatch = run_fake_job
sys.exit(cli.main(["commit", "dummy.mp4", "--name", "b"]))
"""
    monkeypatch.setattr(SubprocessLauncher, "command", lambda self, args: [sys.executable, "-c", script, str(ready)])
    q = JobQueue(tmp_path, SubprocessLauncher(), approved=True, env={})
    first = q.submit_commit("b", video(tmp_path))
    second = q.submit_diff("a", "b")
    q.start()
    try:
        deadline = time.monotonic() + WAIT
        while not ready.is_file() and time.monotonic() < deadline:
            time.sleep(0.01)
        assert ready.is_file()
    finally:
        assert q.stop(timeout=WAIT, interrupt_running=True)

    stopped = on_disk(tmp_path, first["id"])
    assert stopped["exit_code"] == 130 and stopped["state"] == "failed"
    assert "child cleanup finished" in q.log_tail(first["id"])
    assert q.get(second["id"])["state"] == "queued" and q.run_next() is None


def test_interruption_prevents_a_late_launch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    launcher = SubprocessLauncher()
    monkeypatch.setattr(launcher, "command", lambda args: pytest.fail("the subprocess would start"))
    launcher.interrupt()
    log = tmp_path / "job.log"
    assert launcher.launch(["diff", "a", "b"], {}, log, tmp_path) == 130
    assert log.read_text().strip() == STOPPED_ERROR


# --- repeat captures ---------------------------------------------------------------------------


@pytest.mark.parametrize("local", [False, True])
def test_a_repeat_diff_records_its_repeat_and_passes_it_to_the_cli(tmp_path: Path, local: bool) -> None:
    q, launcher = make_queue(tmp_path, local=local)
    job = q.submit_diff("a", "b", repeat="r")
    backend = ["--local"] if local else []
    assert job["repeat"] == "r" and on_disk(tmp_path, job["id"])["repeat"] == "r"
    assert job["args"] == ["diff", "a", "b", "--views", "3", *backend, "--repeat-before", "r"]
    plain = q.submit_diff("b", "c")
    assert plain["repeat"] is None and "--repeat-before" not in plain["args"]
    q.run_next()
    assert launcher.calls[0].args == job["args"]


def test_a_repeat_diff_keeps_the_pair_and_spend_rules(tmp_path: Path) -> None:
    q, _ = make_queue(tmp_path, max_jobs=2)
    q.submit_diff("a", "b")
    with pytest.raises(Conflict):
        q.submit_diff("a", "b", repeat="r")  # the pair already has a queued job
    q.submit_diff("b", "c", repeat="r")
    with pytest.raises(JobLimit):
        q.submit_diff("c", "d", repeat="r")
    refused, _ = make_queue(tmp_path / "other", approved=False)
    with pytest.raises(SpendRefused):
        refused.submit_diff("a", "b", repeat="r")


def test_a_repeat_diff_waits_for_an_active_alignment_of_its_repeat(tmp_path: Path) -> None:
    q, _ = make_queue(tmp_path)
    align = q.submit_diff("a", "r")
    with pytest.raises(Conflict, match="repeat alignment a -> r") as info:
        q.submit_diff("a", "b", repeat="r")
    assert align["id"] in info.value.message
    q.run_next()
    assert q.submit_diff("a", "b", repeat="r")["state"] == "queued"


@pytest.mark.parametrize("repeat", ["a", "b", "R", "x__y", 3])
def test_a_bad_repeat_is_refused(tmp_path: Path, repeat: object) -> None:
    q, _ = make_queue(tmp_path)
    with pytest.raises(BadRequest):
        q.submit_diff("a", "b", repeat=repeat)  # type: ignore[arg-type]
    assert q.jobs_left() == 5


def test_records_written_before_repeat_support_load_with_no_repeat(tmp_path: Path) -> None:
    q, _ = make_queue(tmp_path)
    job = q.submit_diff("a", "b")
    path = tmp_path / "_jobs" / f"{job['id']}.json"
    old = json.loads(path.read_text())
    del old["repeat"]
    path.write_text(json.dumps(old))
    again, _ = make_queue(tmp_path)
    assert again.get(job["id"])["repeat"] is None
