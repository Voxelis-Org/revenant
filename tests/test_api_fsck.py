"""Tests for api/fsck.py, `revenant fsck`. CPU only: tiny synthetic outputs trees in tmp_path."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from shutil import rmtree

import pytest

from api import fsck
from tests.test_api_mcp import snapshot

RUN_A, RUN_B = "20261121-083315-a0a434", "20261120-181614-9ed048"
RUN_REPEAT = "20261125-000000-abc123"
IDENTITY = [[int(row == column) for column in range(4)] for row in range(4)]
DEAD_PID = 999_999_999  # no such process


def ply(n: int, body: bytes = b"\0" * 12) -> bytes:
    return f"ply\nformat binary_little_endian 1.0\nelement vertex {n}\nproperty float x\nend_header\n".encode() + body


def write_json(path: Path, obj: object) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj))
    return path


def make_commit(root: Path, name: str, *, status: str | None = "completed", run_id: str = RUN_A, **fields) -> Path:
    """A commit folder as `revenant commit` leaves it: report.json, reports/check.json and both splats."""
    folder = root / name
    report: dict = {"commit_name": name, "status": status, "run_id": run_id, "failure": None}
    if status == "completed":
        clean, trained = ply(3), ply(5, b"\0" * 20)
        (folder / "splat").mkdir(parents=True)
        (folder / "splat" / "clean.ply").write_bytes(clean)
        (folder / "splat" / "trained.ply").write_bytes(trained)
        sha = hashlib.sha256(clean).hexdigest()
        write_json(folder / "reports" / "check.json", {"step": "check", "counts": {"sha256": sha, "gaussians": 3}})
        report |= {
            "trained_gaussians": 5,
            "cleaned_gaussians": 3,
            "artifact": {"path": "splat/clean.ply", "sha256": sha, "size_bytes": len(clean), "gaussians": 3},
        }
    else:
        (folder / "reports").mkdir(parents=True)
    write_json(folder / "report.json", {**report, **fields})
    return folder


def make_diff(root: Path, older: str, newer: str, *, older_run: str = RUN_A, newer_run: str = RUN_B, **fields) -> Path:
    folder = root / "_diffs" / f"{older}__{newer}"
    runs = {"older_run": older_run, "newer_run": newer_run}
    write_json(folder / "registration.json", {"ok": True, "reg_id": "abc123", **runs})
    write_json(folder / "placed.json", {"reg_id": "abc123"})
    for name in ("diff.ply", "newer_aligned.ply", "older_shown.ply"):
        (folder / name).write_bytes(ply(2))
    (folder / "views").mkdir()
    (folder / "views" / "000087.png").write_bytes(b"png")
    report = {"older": older, "newer": newer, "status": "diff", "views": ["000087.png"], **runs}
    write_json(folder / "report.json", {**report, **fields})
    return folder


def make_place(root: Path, place: str, commits: list[str]) -> Path:
    return write_json(
        root / "_places" / f"{place}.json", {"place": place, "created_at": "2026-11-23T18:47:23Z", "commits": commits}
    )


def make_job(root: Path, job_id: str, state: str, **fields) -> Path:
    job = {"id": job_id, "kind": "commit", "state": state, "created_at": "2026-11-23T18:47:23Z", "args": [], **fields}
    return write_json(root / "_jobs" / f"{job_id}.json", job)


def healthy(root: Path) -> None:
    """Two completed commits in place `desk`, their diff, a finished job and the upload it used."""
    make_commit(root, "a", run_id=RUN_A)
    make_commit(root, "b", run_id=RUN_B)
    make_place(root, "desk", ["a", "b"])
    make_diff(root, "a", "b")
    video = root / "_uploads" / "b" / "video.mp4"
    video.parent.mkdir(parents=True)
    video.write_bytes(b"\0" * 100)
    make_job(root, "j-20261123-184723-abcdef", "succeeded", commit="b", args=["commit", str(video), "--name", "b"])


def found(report: fsck.FsckReport, check: str) -> list[fsck.Finding]:
    return [f for f in report.findings if f.check == check]


def problems(report: fsck.FsckReport) -> list[str]:
    return [f"{f.severity} {f.check} {f.id}" for f in report.findings if f.severity != "info"]


# --- whole trees ---------------------------------------------------------------------------------


def test_empty_and_missing_root(tmp_path: Path) -> None:
    report = fsck.check(tmp_path)
    assert report.findings == [] and report.usage == [] and report.ok
    assert report.totals["all"] == 0
    missing = fsck.check(tmp_path / "nope")
    assert [f.check for f in missing.findings] == ["no-outputs"] and missing.ok


def test_healthy_tree_has_no_problems(tmp_path: Path) -> None:
    healthy(tmp_path)
    report = fsck.check(tmp_path, verify_hashes=True)
    assert problems(report) == [] and report.findings == []
    assert report.checked == {"commits": 2, "diffs": 1, "places": 1, "jobs": 1, "uploads": 1, "hashes": 2}
    assert report.ok


def test_fsck_never_writes(tmp_path: Path) -> None:
    healthy(tmp_path)
    (tmp_path / "a" / "report.json").write_text("{broken")
    (tmp_path / "a" / "splat" / ".clean.ply.tmp-1-abcdef").write_bytes(b"x")
    make_job(tmp_path, "j-20261123-184724-abcdef", "running", commit="zz")
    before = snapshot(tmp_path)
    mtimes = {p: p.stat().st_mtime_ns for p in tmp_path.rglob("*")}
    fsck.check(tmp_path, verify_hashes=True)
    assert snapshot(tmp_path) == before
    assert {p: p.stat().st_mtime_ns for p in tmp_path.rglob("*")} == mtimes


# --- commits -------------------------------------------------------------------------------------


def test_missing_and_unparsable_report(tmp_path: Path) -> None:
    (tmp_path / "x" / "frames").mkdir(parents=True)
    (tmp_path / "y" / "reports").mkdir(parents=True)
    (tmp_path / "y" / "report.json").write_text("not json")
    (tmp_path / "pictures").mkdir()
    (tmp_path / "pictures" / "shot.png").write_bytes(b"png")
    report = fsck.check(tmp_path)
    assert problems(report) == ["error missing-report x", "error bad-report y"]
    assert [f.id for f in found(report, "not-a-commit")] == ["pictures"]
    assert not report.ok


def test_missing_report_with_an_active_job_is_in_progress(tmp_path: Path) -> None:
    (tmp_path / "x" / "frames").mkdir(parents=True)
    make_job(tmp_path, "j-20261123-184723-abcdef", "running", commit="x")
    report = fsck.check(tmp_path)
    assert problems(report) == []
    assert [f.check for f in report.findings] == ["commit-in-progress", "stuck-job"]


def test_statuses(tmp_path: Path) -> None:
    make_commit(tmp_path, "cams", status="cameras_done")
    make_commit(tmp_path, "bad", status="failed", failure={"stage": "cameras", "description": "too few images"})
    make_commit(tmp_path, "gone", status=None)
    make_commit(tmp_path, "odd", status="weird")
    report = fsck.check(tmp_path)
    assert problems(report) == ["error bad-status odd", "warning failed-commit bad", "warning interrupted gone"]
    assert "too few images" in found(report, "failed-commit")[0].message
    assert [f.id for f in found(report, "not-trained")] == ["cams"]


def test_missing_splats(tmp_path: Path) -> None:
    make_commit(tmp_path, "a")
    make_commit(tmp_path, "b")
    (tmp_path / "a" / "splat" / "clean.ply").unlink()
    (tmp_path / "b" / "splat" / "trained.ply").unlink()
    report = fsck.check(tmp_path)
    assert problems(report) == ["error missing-splat a", "warning missing-trained b"]


def test_artifact_outside_the_commit_is_refused(tmp_path: Path) -> None:
    make_commit(tmp_path, "a", artifact={"path": "../b/x.ply", "sha256": "0" * 64})
    assert problems(fsck.check(tmp_path)) == ["error bad-artifact a"]


def test_hash_mismatch_only_with_verify(tmp_path: Path) -> None:
    folder = make_commit(tmp_path, "a")
    clean = folder / "splat" / "clean.ply"
    clean.write_bytes(ply(3, b"\1" * 12))  # same size and header, other bytes
    assert problems(fsck.check(tmp_path)) == []
    report = fsck.check(tmp_path, verify_hashes=True)
    assert problems(report) == ["error hash-mismatch a"]
    assert report.checked["hashes"] == 1


def test_hashing_streams_through_sha256_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    make_commit(tmp_path, "a")
    seen = []
    real = fsck.sha256_file
    monkeypatch.setattr(fsck, "sha256_file", lambda p: seen.append(Path(p).name) or real(p))
    monkeypatch.setattr(Path, "read_bytes", _no_ply_reads(Path.read_bytes))
    assert problems(fsck.check(tmp_path, verify_hashes=True)) == []
    assert seen == ["clean.ply"]


def _no_ply_reads(read_bytes):
    def guarded(self: Path) -> bytes:
        assert self.suffix != ".ply", "a splat must never be read whole"
        return read_bytes(self)

    return guarded


def test_size_and_count_mismatch_without_verify(tmp_path: Path) -> None:
    a = make_commit(tmp_path, "a")
    (a / "splat" / "clean.ply").write_bytes(ply(3, b"\0" * 13))
    b = make_commit(tmp_path, "b")
    (b / "splat" / "clean.ply").write_bytes(ply(4))  # same length, another count
    (b / "splat" / "trained.ply").write_bytes(b"not a ply")
    report = fsck.check(tmp_path)
    assert problems(report) == [
        "error size-mismatch a",
        "error count-mismatch b",
        "warning bad-ply b",
    ]


def test_reports_that_disagree_or_hold_no_hash(tmp_path: Path) -> None:
    a = make_commit(tmp_path, "a")
    write_json(a / "reports" / "check.json", {"counts": {"sha256": "f" * 64}})
    make_commit(tmp_path, "b", artifact={"path": "splat/clean.ply"})
    (tmp_path / "b" / "reports" / "check.json").unlink()
    assert problems(fsck.check(tmp_path)) == ["warning reports-disagree a", "warning no-hash b"]


# --- diffs ---------------------------------------------------------------------------------------


def test_diff_names(tmp_path: Path) -> None:
    make_commit(tmp_path, "a")
    for name in ("nope", "a__a", "A__b", "a__b__c"):
        (tmp_path / "_diffs" / name).mkdir(parents=True)
    report = fsck.check(tmp_path)
    assert sorted(f.id for f in found(report, "bad-diff-name")) == ["A__b", "a__a", "a__b__c", "nope"]


def test_diff_of_a_commit_that_is_gone(tmp_path: Path) -> None:
    make_commit(tmp_path, "a")
    make_diff(tmp_path, "a", "b")
    report = fsck.check(tmp_path)
    assert problems(report) == ["error diff-missing-commit a__b"]
    assert "commit b" in report.findings[0].message


def test_stale_diff(tmp_path: Path) -> None:
    healthy(tmp_path)
    assert found(fsck.check(tmp_path), "stale-diff") == []
    path = tmp_path / "b" / "report.json"
    write_json(path, {**json.loads(path.read_text()), "run_id": "20261125-000000-ffffff"})  # b was committed again
    report = fsck.check(tmp_path)
    stale = found(report, "stale-diff")
    assert [f.id for f in stale] == ["a__b"] and stale[0].severity == "warning"
    assert "b is now run 20261125-000000-ffffff" in stale[0].message and RUN_B in stale[0].message
    assert "revenant diff a b" in stale[0].fix


def test_stale_registration_only(tmp_path: Path) -> None:
    healthy(tmp_path)
    write_json(
        tmp_path / "_diffs" / "a__b" / "registration.json", {"reg_id": "abc123", "older_run": "x", "newer_run": RUN_B}
    )
    stale = found(fsck.check(tmp_path), "stale-diff")
    assert len(stale) == 1 and "registration.json was made from run x" in stale[0].message


def test_diff_without_run_ids_and_stale_placed(tmp_path: Path) -> None:
    healthy(tmp_path)
    folder = tmp_path / "_diffs" / "a__b"
    write_json(folder / "report.json", {"older": "a", "newer": "b", "status": "no_diff", "reason": "few points"})
    write_json(folder / "registration.json", {"reg_id": "new456"})
    report = fsck.check(tmp_path)
    assert [f.check for f in report.findings] == ["stale-placed", "diff-runs-unknown"]


def test_diff_files_and_views(tmp_path: Path) -> None:
    healthy(tmp_path)
    folder = tmp_path / "_diffs" / "a__b"
    (folder / "diff.ply").unlink()
    (folder / "older_shown.ply").unlink()
    (folder / "views" / "000087.png").unlink()
    report = fsck.check(tmp_path)
    assert problems(report) == [
        "error missing-diff-file a__b",
        "warning missing-diff-file a__b",
        "warning missing-view a__b",
    ]
    assert "--views 3" in found(report, "missing-view")[0].fix


def make_repeat_diff(root: Path, backend: str = "modal") -> tuple[Path, Path]:
    healthy(root)
    make_commit(root, "repeat", run_id=RUN_REPEAT)
    make_place(root, "desk", ["a", "b", "repeat"])
    repeat = {
        "commit": "repeat",
        "run_id": RUN_REPEAT,
        "reg_id": "repeat-alignment",
        "matrix": IDENTITY,
        "joint_to_older": IDENTITY,
    }
    reg = {
        "ok": True,
        "placed": 20,
        "older_run": RUN_A,
        "newer_run": RUN_REPEAT,
        **{key: repeat[key] for key in ("reg_id", "matrix", "joint_to_older")},
    }
    placed = {"reg_id": reg["reg_id"]}
    alignment = make_diff(root, "a", "repeat", newer_run=RUN_REPEAT, backend=backend, registration=reg, placed=placed)
    write_json(alignment / "registration.json", reg)
    write_json(alignment / "placed.json", placed)
    if backend == "local":
        write_json(alignment / "_local" / "placed.json", placed)
        clean = alignment / "_local" / "placed" / "clean.ply"
        sparse = clean.parent / "scene" / "sparse" / "0"
        sparse.mkdir(parents=True)
        for name in ("cameras.bin", "images.bin", "points3D.bin"):
            (sparse / name).touch()
        clean.write_bytes(ply(2))
    diff = root / "_diffs" / "a__b"
    report = diff / "report.json"
    write_json(report, {**json.loads(report.read_text()), "backend": backend, "repeat_before": repeat})
    return diff, alignment


@pytest.mark.parametrize("backend", ["modal", "local"])
def test_repeat_diff_rerun_hints_preserve_the_capture_and_backend(tmp_path: Path, backend: str) -> None:
    diff, _ = make_repeat_diff(tmp_path, backend)
    assert fsck.check(tmp_path).findings == []

    (diff / "diff.ply").unlink()
    (diff / "views" / "000087.png").unlink()
    report = fsck.check(tmp_path)
    local_flag = " --local" if backend == "local" else ""
    command = f"revenant diff a b{local_flag} --repeat-before repeat"
    assert f"`{command}`" in found(report, "missing-diff-file")[0].fix
    assert f"`{command} --views 3`" in found(report, "missing-view")[0].fix
    assert ("spends Modal" in found(report, "missing-view")[0].fix) == (backend == "modal")


@pytest.mark.parametrize("missing", [False, True])
def test_diff_detects_an_unavailable_or_retrained_repeat(tmp_path: Path, missing: bool) -> None:
    make_repeat_diff(tmp_path)
    if missing:
        rmtree(tmp_path / "repeat")
        finding_code = "diff-missing-repeat"
    else:
        report = tmp_path / "repeat" / "report.json"
        write_json(report, {**json.loads(report.read_text()), "run_id": "20261125-000000-a0a434"})
        finding_code = "stale-repeat"
    (finding,) = found(fsck.check(tmp_path), finding_code)
    assert finding.id == "a__b"
    assert "revenant diff a repeat" in finding.fix and "revenant diff a b --repeat-before repeat" in finding.fix


@pytest.mark.parametrize(
    "change", ["missing-report", "other-backend", "new-registration", "missing-local-splat", "missing-local-model"]
)
def test_diff_detects_a_missing_or_superseded_repeat_placement(tmp_path: Path, change: str) -> None:
    backend = "local" if change.startswith("missing-local") else "modal"
    _, alignment = make_repeat_diff(tmp_path, backend)
    summary = alignment / "report.json"
    if change == "missing-report":
        summary.unlink()
    elif change == "other-backend":
        write_json(summary, {**json.loads(summary.read_text()), "backend": "local"})
    elif change == "new-registration":
        # An interrupted Modal alignment writes registration.json before its public summary.
        reg_path = alignment / "registration.json"
        write_json(reg_path, {**json.loads(reg_path.read_text()), "reg_id": "superseded"})
    elif change == "missing-local-splat":
        (alignment / "_local" / "placed" / "clean.ply").unlink()
    else:
        (alignment / "_local" / "placed" / "scene" / "sparse" / "0" / "cameras.bin").unlink()
    (finding,) = found(fsck.check(tmp_path), "stale-repeat-alignment")
    assert finding.id == "a__b" and f"{backend} alignment" in finding.message
    local_flag = " --local" if backend == "local" else ""
    assert f"`revenant diff a repeat{local_flag}`" in finding.fix
    assert f"`revenant diff a b{local_flag} --repeat-before repeat`" in finding.fix


def test_diff_does_not_build_a_command_from_an_invalid_repeat_name(tmp_path: Path) -> None:
    healthy(tmp_path)
    report = tmp_path / "_diffs" / "a__b" / "report.json"
    invalid_name = "../repeat; false"
    write_json(report, {**json.loads(report.read_text()), "repeat_before": {"commit": invalid_name}})
    (report.parent / "diff.ply").unlink()
    findings = fsck.check(tmp_path)
    assert found(findings, "bad-repeat-reference")[0].id == "a__b"
    assert invalid_name not in found(findings, "missing-diff-file")[0].fix


def test_unfinished_bad_and_mismatched_diff_reports(tmp_path: Path) -> None:
    healthy(tmp_path)
    make_commit(tmp_path, "c", run_id=RUN_B)
    make_place(tmp_path, "desk", ["a", "b", "c"])
    (make_diff(tmp_path, "b", "c") / "report.json").unlink()
    (make_diff(tmp_path, "a", "c") / "report.json").write_text("[]")
    write_json(tmp_path / "_diffs" / "a__b" / "report.json", {"older": "x", "newer": "b", "status": "no_diff"})
    report = fsck.check(tmp_path)
    assert problems(report) == [
        "error diff-name-mismatch a__b",
        "error bad-diff-report a__c",
        "warning unfinished-diff b__c",
    ]
    make_job(tmp_path, "j-20261123-184725-abcdef", "queued", kind="diff", older="b", newer="c")
    assert found(fsck.check(tmp_path), "diff-in-progress")[0].id == "b__c"


# --- places --------------------------------------------------------------------------------------


def test_place_naming_a_missing_commit(tmp_path: Path) -> None:
    healthy(tmp_path)
    make_place(tmp_path, "desk", ["a", "b", "gone", "coming"])
    make_job(tmp_path, "j-20261123-184725-abcdef", "queued", commit="coming")
    report = fsck.check(tmp_path)
    assert problems(report) == ["error place-missing-commit desk"]
    assert "gone" in found(report, "place-missing-commit")[0].message
    assert "coming" in found(report, "place-commit-pending")[0].message


def test_damaged_and_stray_manifests(tmp_path: Path) -> None:
    write_json(tmp_path / "_places" / "desk.json", {"place": "desk", "commits": ["a", "a"], "created_at": "x"})
    write_json(tmp_path / "_places" / "room.json", {"place": "other", "commits": [], "created_at": "x"})
    (tmp_path / "_places" / "notes.txt").write_text("hi")
    (tmp_path / "_places" / ".DS_Store").write_bytes(b"")
    report = fsck.check(tmp_path)
    assert problems(report) == [
        "error bad-manifest desk",
        "error bad-manifest room",
        "warning stray-place-file notes.txt",
    ]


def test_commit_membership(tmp_path: Path) -> None:
    make_commit(tmp_path, "a")
    make_commit(tmp_path, "b")
    make_commit(tmp_path, "c")
    make_commit(tmp_path, "cams", status="cameras_done")
    make_place(tmp_path, "desk", ["a", "b"])
    make_place(tmp_path, "room", ["b"])
    report = fsck.check(tmp_path)
    assert problems(report) == ["warning commit-in-two-places b"]
    assert [f.id for f in found(report, "commit-in-no-place")] == ["c"]  # not cams: it is not completed


# --- temp files, jobs, uploads -------------------------------------------------------------------


def test_temp_files(tmp_path: Path) -> None:
    healthy(tmp_path)
    (tmp_path / "a" / "splat" / f".clean.ply.tmp-{DEAD_PID}-0a1b2c").write_bytes(b"x" * 10)
    (tmp_path / "_places" / f".desk.json.tmp-{DEAD_PID}-abcdef").write_bytes(b"{")
    (tmp_path / "_diffs" / "a__b" / f".report.json.tmp-{os.getpid()}-abcdef").write_bytes(b"{")
    (tmp_path / "a" / ".notes.tmp").write_bytes(b"not ours")  # no pid and hex: not an atomic write
    (tmp_path / "a" / ".x.tmp-12-ABCDEF").write_bytes(b"upper-case hex: not ours")
    report = fsck.check(tmp_path)
    temps = found(report, "temp-file")
    assert [(f.severity, f.id) for f in temps] == [
        ("warning", f"_places/.desk.json.tmp-{DEAD_PID}-abcdef"),
        ("warning", f"a/splat/.clean.ply.tmp-{DEAD_PID}-0a1b2c"),
        ("info", f"_diffs/a__b/.report.json.tmp-{os.getpid()}-abcdef"),
    ]
    assert "10 B" in temps[1].message and "rm outputs/a/splat/" in temps[1].fix
    assert problems(report) == [f"warning temp-file {f.id}" for f in temps if f.severity == "warning"]


def test_jobs(tmp_path: Path) -> None:
    make_job(tmp_path, "j-20261123-184723-aaaaaa", "running", commit="x")
    make_job(tmp_path, "j-20261123-184723-bbbbbb", "queued", kind="diff", older="a", newer="b")
    make_job(tmp_path, "j-20261123-184723-cccccc", "failed", commit="y")
    write_json(tmp_path / "_jobs" / "j-20261123-184723-dddddd.json", {"id": "other", "state": "running"})
    (tmp_path / "_jobs" / "j-20261123-184723-aaaaaa.log").write_text("log")
    report = fsck.check(tmp_path)
    assert [(f.severity, f.check, f.id) for f in report.findings] == [
        ("warning", "bad-job", "j-20261123-184723-dddddd"),
        ("info", "stuck-job", "j-20261123-184723-aaaaaa"),
        ("info", "stuck-job", "j-20261123-184723-bbbbbb"),
    ]
    assert "a..b" in report.findings[2].message
    assert report.checked["jobs"] == 3


def test_uploads(tmp_path: Path) -> None:
    healthy(tmp_path)
    for name, size in (("lost", 2048), ("a", 10), ("queued", 5)):
        (tmp_path / "_uploads" / name).mkdir(parents=True)
        (tmp_path / "_uploads" / name / "video.mov").write_bytes(b"\0" * size)
    video = str(tmp_path / "_uploads" / "queued" / "video.mov")
    make_job(tmp_path, "j-20261123-184724-abcdef", "failed", commit="other", args=["commit", video])
    report = fsck.check(tmp_path)
    assert problems(report) == ["warning orphan-upload lost"]
    assert "2.0 KiB" in report.findings[0].message
    assert report.totals["uploads"] == 100 + 2048 + 10 + 5


def test_disk_usage_largest_first(tmp_path: Path) -> None:
    healthy(tmp_path)
    (tmp_path / "b" / "frames").mkdir()
    (tmp_path / "b" / "frames" / "000001.jpg").write_bytes(b"\0" * 5000)
    (tmp_path / "notes.txt").write_bytes(b"\0" * 7)
    report = fsck.check(tmp_path)
    assert report.usage[0].id == "b" and {(u.kind, u.id) for u in report.usage} == {
        ("commit", "a"),
        ("commit", "b"),
        ("diff", "a__b"),
    }
    assert [u.bytes for u in report.usage] == sorted((u.bytes for u in report.usage), reverse=True)
    expected = sum(p.stat().st_size for p in (tmp_path / "b").rglob("*") if p.is_file())
    assert report.usage[0].bytes == expected
    t = report.totals
    assert t["other"] == 7 and t["all"] == sum(p.stat().st_size for p in tmp_path.rglob("*") if p.is_file())
    assert t["all"] == sum(v for k, v in t.items() if k != "all")


# --- text and JSON -------------------------------------------------------------------------------


def test_format_report_and_json(tmp_path: Path) -> None:
    healthy(tmp_path)
    (tmp_path / "a" / "splat" / "clean.ply").unlink()
    report = fsck.check(tmp_path)
    text = fsck.format_report(report)
    lines = text.splitlines()
    assert lines[0].startswith(
        "error commit a: the completed commit has no splat/clean.ply (fix: rerun `revenant commit"
    )
    assert "checked 2 commits, 1 diff, 1 place, 1 job, 1 upload; hashes not verified (--verify-hashes)" in lines
    assert "1 error, 0 warnings, 0 info" in lines
    usage = lines[lines.index("disk usage, largest first:") + 1 :]
    assert len(usage) == 4 and usage[-1].startswith("  total ") and str(tmp_path) in usage[-1]
    data = json.loads(json.dumps(report.to_dict()))
    assert data["ok"] is False and data["summary"] == {"error": 1, "warning": 0, "info": 0}
    assert data["findings"][0]["check"] == "missing-splat"
    assert {"kind", "id", "bytes"} <= set(data["usage"][0])
