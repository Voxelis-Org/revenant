"""Unit tests for pipeline/reports.py (task 4.2; Requirements 15.1, 15.2, 2.7)."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import pytest

from pipeline import reports
from pipeline.errors import StageError
from pipeline.paths import STEPS, run_paths

SHA_A = "a" * 64
SHA_B = "b" * 64


def test_step_report_round_trip(tmp_path: Path) -> None:
    p = run_paths(tmp_path, "c")
    r = reports.new_step_report("frames", simulated=True, video_sha256=SHA_A)
    r.counts = {"selected": 3}
    r.settings = {"frame_cap": 150}
    reports.finish_step_report(r, status="success", seconds=1.5, error=None)
    reports.write_step_report(p, r)
    assert reports.read_step_report(p, "frames") == dataclasses.asdict(r)
    assert json.loads(p.step_report("frames").read_text()) == dataclasses.asdict(r)


def test_report_round_trip(tmp_path: Path) -> None:
    p = run_paths(tmp_path, "c")
    r = reports.Report(commit_name="c", video_name="v.mp4", video_sha256=SHA_A)
    r.steps["frames"].ran = True
    reports.write_report(p, r)
    got = reports.read_report(p)
    assert got == dataclasses.asdict(r)
    assert set(got["steps"]) == set(STEPS)
    assert got["status"] is None


def test_nan_is_refused_and_nothing_written(tmp_path: Path) -> None:
    p = run_paths(tmp_path, "c")
    r = reports.new_step_report("clean", simulated=False)
    r.counts = {"x": float("nan")}
    with pytest.raises(ValueError):
        reports.write_step_report(p, r)
    assert not p.step_report("clean").exists()
    rep = reports.Report(commit_name="c", video_name="v", video_sha256=SHA_A, duration_s=float("inf"))
    with pytest.raises(ValueError):
        reports.write_report(p, rep)
    assert not p.report.exists()


def test_write_report_validates(tmp_path: Path) -> None:
    p = run_paths(tmp_path, "c")
    with pytest.raises(ValueError):
        reports.write_report(p, reports.Report(commit_name="c", video_name="v", video_sha256="A" * 64))
    with pytest.raises(ValueError):
        reports.write_report(
            p,
            reports.Report(commit_name="c", video_name="v", video_sha256=SHA_A, status="done"),  # type: ignore[arg-type]
        )


@pytest.mark.parametrize("content", [b"", b"{", b"[1, 2]", b"\xff\xfe", b"null"])
def test_invalid_json_reads_as_none(tmp_path: Path, content: bytes) -> None:
    p = run_paths(tmp_path, "c")
    p.reports.mkdir(parents=True)
    p.step_report("check").write_bytes(content)
    p.report.write_bytes(content)
    assert reports.read_step_report(p, "check") is None
    assert reports.read_report(p) is None


def test_missing_reads_as_none(tmp_path: Path) -> None:
    p = run_paths(tmp_path, "c")
    assert reports.read_step_report(p, "train") is None
    assert reports.read_report(p) is None
    assert reports.recorded_video_shas(p) == set()


def test_recorded_video_shas_collects_everywhere(tmp_path: Path) -> None:
    p = run_paths(tmp_path, "c")
    reports.write_report(p, reports.Report(commit_name="c", video_name="v", video_sha256=SHA_A))
    r = reports.new_step_report("cameras", simulated=False, video_sha256=SHA_B)
    reports.write_step_report(p, r)
    reports.write_step_report(p, reports.new_step_report("frames", simulated=False))  # empty sha
    (p.reports / "stray.json").write_text(json.dumps({"video_sha256": "c" * 64}))
    (p.reports / "broken.json").write_text("{")
    assert reports.recorded_video_shas(p) == {SHA_A, SHA_B, "c" * 64}


def test_finish_step_report_rules() -> None:
    r = reports.new_step_report("cameras", simulated=False)
    assert r.status == "failed"
    with pytest.raises(ValueError):
        reports.finish_step_report(r, status="success", seconds=1, error=RuntimeError("x"))
    with pytest.raises(ValueError):
        reports.finish_step_report(r, status="failed", seconds=1, error=None)
    r.completed = True
    err = StageError("cameras", "too few", "film more")
    reports.finish_step_report(r, status="failed", seconds=-3, error=err)
    assert r.completed is False and r.seconds == 0.0
    assert r.error == {"stage": "cameras", "description": "too few", "advice": "film more"}
    other = reports.finish_step_report(
        reports.new_step_report("train", simulated=False), status="failed", seconds=0, error=KeyError("k")
    )
    assert other.error["type"] == "KeyError" and other.error["stage"] == "train"
    with pytest.raises(ValueError):
        reports.new_step_report("probe", simulated=False)
