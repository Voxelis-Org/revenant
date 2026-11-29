"""Unit tests for pipeline/paths.py (task 2.4; Requirements 1.7, 2.1, 10.1)."""

from __future__ import annotations

import dataclasses
from pathlib import Path, PurePosixPath

import pytest

from pipeline import paths


def test_every_run_path_sits_under_the_commit_folder(tmp_path: Path) -> None:
    rp = paths.run_paths(tmp_path, "desk-01")
    root = tmp_path / "desk-01"
    assert rp.root == root
    for field in dataclasses.fields(rp):
        value = getattr(rp, field.name)
        assert value.is_relative_to(root), field.name
    assert rp.scene_sparse == root / "scene" / "sparse" / "0"
    assert rp.trained == root / "splat" / "trained.ply"
    assert rp.clean == root / "splat" / "clean.ply"
    assert rp.report == root / "report.json"


def test_step_report_names_and_unknown_step(tmp_path: Path) -> None:
    rp = paths.run_paths(tmp_path, "a")
    for step in paths.STEPS:
        assert rp.step_report(step) == tmp_path / "a" / "reports" / f"{step}.json"
    with pytest.raises(ValueError):
        rp.step_report("probe")


def test_run_paths_is_frozen(tmp_path: Path) -> None:
    rp = paths.run_paths(tmp_path, "a")
    with pytest.raises(dataclasses.FrozenInstanceError):
        rp.root = tmp_path  # type: ignore[misc]


@pytest.mark.parametrize(
    "name",
    ["", "-a", "_a", "A", "a/b", "..", ".", "a.b", "a b", "../x", "a" * 65, "é", "a\n"],
)
def test_run_paths_rejects_bad_names(tmp_path: Path, name: str) -> None:
    with pytest.raises(ValueError):
        paths.run_paths(tmp_path, name)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("name", ["a", "0", "desk-01", "a_b", "a" * 64])
def test_run_paths_accepts_good_names(tmp_path: Path, name: str) -> None:
    assert paths.run_paths(tmp_path, name).root == tmp_path / name


def test_volume_run_dir() -> None:
    assert paths.volume_run_dir("desk-01", "20261120-abc") == PurePosixPath("runs/desk-01/20261120-abc")
    with pytest.raises(ValueError):
        paths.volume_run_dir("../x", "r1")
    for bad_run in ("", "R1", "r_1", "-r", "r/1", "a" * 65):
        with pytest.raises(ValueError):
            paths.volume_run_dir("desk-01", bad_run)


def test_outputs_root_is_repo_outputs() -> None:
    root = paths.outputs_root()
    assert root.name == "outputs"
    assert (root.parent / "pipeline" / "paths.py").is_file()


def test_diff_dir_and_job_ids() -> None:
    from pipeline.paths import cameras_job_id, diff_dir, diff_job_id

    assert diff_dir(Path("/o"), "a", "b") == Path("/o/_diffs/a__b")
    for bad in (("a", "a"), ("A", "b"), ("a", "../b"), ("a__x", "b"), ("a", "x__b")):
        with pytest.raises(ValueError):
            diff_dir(Path("/o"), *bad)
    assert cameras_job_id("ab" * 32) == "cam-" + "ab" * 8
    with pytest.raises(ValueError):
        cameras_job_id("xyz")
    assert paths.RUN_ID.fullmatch(diff_job_id("test2-a")) and paths.RUN_ID.fullmatch(cameras_job_id("0" * 64))
