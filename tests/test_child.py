"""Child process tests (task 17.3; Requirements 13.11, 13.16, 14.10, 14.11)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

from pipeline import child
from pipeline.colmap_io import write_model
from pipeline.paths import RunPaths, run_paths
from pipeline.reports import Report, write_report
from pipeline.settings import CheckSettings, Settings
from pipeline.splat_ply import write_splat
from pipeline.tools import SubprocessChildRunner
from tests.fakes import InProcessChildRunner, grid_splat, synthetic_model

SHA = "d" * 64
SMALL = Settings(check=CheckSettings(min_gaussians=8))


def _run_folder(tmp_path: Path, *, trained: bool = True) -> RunPaths:
    paths = run_paths(tmp_path / "outputs", "child-test")
    write_report(paths, Report(commit_name="child-test", video_name="v.mp4", video_sha256=SHA))
    write_model(paths.scene_sparse, synthetic_model(["a.jpg", "b.jpg"], 64, 48, n_points=8, model_id=1))
    if trained:
        write_splat(paths.trained, grid_splat(n_side=3, sh_degree=1))  # 27 Gaussians
    return paths


def _report(paths: RunPaths, step: str) -> dict:
    return json.loads(paths.step_report(step).read_text())


def test_clean_and_check_succeed_with_exit_0(tmp_path: Path) -> None:
    paths = _run_folder(tmp_path)
    runner = InProcessChildRunner(settings=SMALL)
    assert runner.run("clean", paths.root, simulated=False) == child.EXIT_OK
    clean = _report(paths, "clean")
    assert clean["status"] == "success" and clean["error"] is None
    assert clean["counts"]["input"] == 27 and clean["counts"]["kept"] == 27
    assert clean["counts"]["outside_capture"] == 0
    assert clean["inputs"]["scene_sparse"] == "scene/sparse/0"
    assert clean["video_sha256"] == SHA
    assert clean["peak_rss_bytes"] > 0
    assert clean["memory_budget_bytes"] == 1_500_000_000
    assert clean["counts"]["over_budget"] is (clean["peak_rss_bytes"] > 1_500_000_000)
    assert clean["simulated"] is False
    assert set(clean["counts"]["view_copy"]) & {"skipped", "splats"}  # T19: the SOG copy, best effort

    assert runner.run("check", paths.root, simulated=True) == child.EXIT_OK
    check = _report(paths, "check")
    assert check["status"] == "success" and check["counts"]["ok"] is True
    assert check["counts"]["gaussians"] == 27 and check["counts"]["sh_degree"] == 1
    assert check["simulated"] is True
    assert check["peak_rss_bytes"] > 0 and "over_budget" in check["counts"]


def test_stage_errors_give_exit_1(tmp_path: Path) -> None:
    paths = _run_folder(tmp_path, trained=False)
    runner = InProcessChildRunner(settings=SMALL)
    assert runner.run("clean", paths.root, simulated=False) == child.EXIT_STAGE_ERROR
    clean = _report(paths, "clean")
    assert clean["status"] == "failed"
    assert clean["error"] == {
        "stage": "clean",
        "description": "splat/trained.ply could not be read: file is missing",
        "advice": "re-run the train step",
    }
    assert clean["peak_rss_bytes"] > 0

    assert runner.run("check", paths.root, simulated=False) == child.EXIT_STAGE_ERROR
    check = _report(paths, "check")
    assert check["status"] == "failed" and check["error"]["stage"] == "check"
    assert check["counts"]["ok"] is False
    assert "clean.ply is missing" in check["counts"]["reasons"]
    assert "clean.ply is missing" in check["error"]["description"]


def test_other_errors_give_exit_70(tmp_path: Path) -> None:
    paths = _run_folder(tmp_path)

    def broken_factory(points: np.ndarray) -> object:
        raise RuntimeError("tree exploded")

    code = child.main(["clean", str(paths.root)], settings=SMALL, kdtree_factory=broken_factory)
    assert code == child.EXIT_OTHER
    clean = _report(paths, "clean")
    assert clean["status"] == "failed"
    assert clean["error"]["type"] == "RuntimeError"
    assert clean["error"]["description"] == "tree exploded"
    assert clean["error"]["stage"] == "clean"
    assert not paths.clean.exists()


def test_clean_needs_the_training_camera_model(tmp_path: Path) -> None:
    paths = _run_folder(tmp_path)
    (paths.scene_sparse / "cameras.bin").unlink()
    assert child.main(["clean", str(paths.root)], settings=SMALL) == child.EXIT_STAGE_ERROR
    assert "cameras.bin" in _report(paths, "clean")["error"]["description"]
    assert not paths.clean.exists()


@pytest.mark.parametrize(
    "argv",
    [[], ["train", "x"], ["clean"], ["clean", "/tmp/Bad Name"]],
)
def test_bad_arguments_give_exit_70_without_a_report(tmp_path: Path, argv: list[str]) -> None:
    assert child.main(argv) == child.EXIT_OTHER


def test_peak_rss_bytes_is_positive() -> None:
    assert child.peak_rss_bytes() > 1_000_000  # an interpreter with numpy uses more than 1 MB


def test_real_subprocess_runs_both_steps(tmp_path: Path) -> None:
    paths = _run_folder(tmp_path)
    # The real child uses the default settings, so its check needs 50,000 Gaussians; this tiny
    # result is refused by the count rule only, which still exercises a full check run.
    runner = SubprocessChildRunner(log_dir=paths.root / "logs")
    assert runner.command("clean", paths.root, True) == [
        sys.executable,
        "-m",
        "pipeline.child",
        "clean",
        str(paths.root),
        "--simulated",
    ]
    assert runner.run("clean", paths.root, simulated=False) == child.EXIT_OK
    clean = _report(paths, "clean")
    assert clean["status"] == "success" and clean["simulated"] is False
    assert clean["counts"]["kept"] == 27
    assert 0 < clean["peak_rss_bytes"] < 1_500_000_000

    assert runner.run("check", paths.root, simulated=False) == child.EXIT_STAGE_ERROR
    check = _report(paths, "check")
    assert check["status"] == "failed"
    assert check["counts"]["reasons"] == ["the result has 27 Gaussians; the minimum is 50000"]
    assert 0 < check["peak_rss_bytes"] < 1_500_000_000
    assert (paths.root / "logs" / "clean.log").is_file()
    assert (paths.root / "logs" / "check.log").is_file()
