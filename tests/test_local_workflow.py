"""Local project and GPU job routing, with synthetic scenes and a fake trainer."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from api import store
from infra import local
from pipeline import cli
from pipeline.paths import diff_dir
from pipeline.project import OUTPUTS_ENV
from pipeline.splat_ply import write_splat
from tests.fakes import grid_splat
from tests.test_run import fake_tools, make_video, small_check_runner


def test_project_commit_history_diff_and_registration_reuse(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.delenv(OUTPUTS_ENV, raising=False)
    monkeypatch.setattr(
        cli, "real_tools", lambda: fake_tools(lambda: pytest.fail("Unexpected Modal training"), small_check_runner())
    )
    monkeypatch.setattr(cli, "_remote_cameras", lambda *args: pytest.fail("Unexpected Modal camera solve"))
    monkeypatch.setattr(local, "check_cuda", lambda: "synthetic GPU")

    directory = tmp_path / "Workshop Capture"
    assert cli.main(["init", str(directory)]) == 0
    assert cli.main(["init", str(directory)]) == 0
    assert cli.main(["init", str(directory), "--name", "different"]) == 2
    root = directory / ".revenant" / "outputs"
    assert (root.parent / ".gitignore").read_text() == "*\n"
    captures = directory / "captures"
    video = make_video(captures)
    monkeypatch.chdir(captures)

    def train(scene: Path, splat: Path, settings: dict) -> dict:
        assert scene.is_dir()
        write_splat(splat, grid_splat())
        return {"geometry": {"used": settings["prior_mode"]}}

    monkeypatch.setattr(local, "train", train)
    base = ["commit", "clip.mov", "--name", "before"]
    assert cli.main([*base, "--until", "cameras"]) == 0
    assert store.read_place(root, "workshop-capture")["commits"] == []
    assert cli.main(base) == 0
    assert cli.main(["commit", str(video), "--name", "after"]) == 0
    place = store.read_place(root, "workshop-capture")
    assert [c["name"] for c in place["commits"]] == ["before", "after"]
    assert all(c["status"] == "completed" and c["has_splat"] for c in place["commits"])
    assert cli.main(["log"]) == 0
    assert "workshop-capture" in capsys.readouterr().out

    register_calls = []

    def register(work, older_match, older_solved, newer_match, newer_solved, newer_frames, scene, *, colmap):
        register_calls.append(scene)
        if len(register_calls) == 2:
            return {"ok": False, "reason": "no overlap"}
        shutil.copytree(root / "after" / "scene", scene)
        return {"ok": True, "placed": {"scene_images": 20}}

    def compare(older: Path, placed: Path, stage: Path) -> dict:
        assert (older / "splat" / "clean.ply").is_file()
        assert (placed / "clean.ply").is_file()
        write_splat(stage / "diff.ply", grid_splat())
        return {
            "ok": True,
            "counts": {"added": 1, "removed": 0, "unfilmed": 0, "region_counts": {}, "same_share": 0.9},
        }

    monkeypatch.setattr(local, "check_colmap", lambda _: "4.2.1")
    monkeypatch.setattr(local, "register_and_place", register)
    monkeypatch.setattr(local, "compare", compare)
    monkeypatch.setattr(local, "view_sheets", lambda *_: [("000001.png", b"synthetic sheet")])
    diff = ["diff", "before", "after", "--views", "1"]
    folder = diff_dir(root, "before", "after")
    assert cli.main(diff) == 0
    summary = json.loads((folder / "report.json").read_text())
    assert summary["backend"] == "local"
    assert summary["views"] == ["000001.png"]
    assert cli.main(diff) == 0
    assert len(register_calls) == 1
    assert cli.main([*diff, "--redo-registration"]) == 1
    assert not (folder / "diff.ply").exists()
    assert json.loads((folder / "report.json").read_text())["reason"] == "no overlap"


def test_default_depth_priors_fall_back_without_moge(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """T8: depth is the default prior mode; a workstation without the optional MoGe-2 install
    trains from camera-solve points and says so, as a Modal run does when depth fails."""
    import infra.modal.trainer as trainer
    import pipeline.scene as scene_module

    seen: dict = {}
    monkeypatch.setattr(local, "geometry_problem", lambda: "MoGe-2 is not installed")
    monkeypatch.setattr(local, "depth_for_scene", lambda *a: pytest.fail("depth needs MoGe-2"))
    monkeypatch.setattr(scene_module, "read_scene", lambda path: "scene")
    monkeypatch.setattr(trainer, "make_plan", lambda settings, scene: settings)

    def train_scene(scene_dir: Path, out: Path, plan: dict, log: object, *, prior_info: dict) -> dict:
        seen.update(prior_info)
        return {"geometry": prior_info}

    monkeypatch.setattr(trainer, "train_scene", train_scene)
    local.train(tmp_path / "scene", tmp_path / "trained.ply", {"prior_mode": "depth"})
    assert seen["requested"] == "depth" and seen["used"] == "none"
    assert "MoGe-2 is not installed" in seen["warning"]
