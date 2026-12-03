"""The local steps end to end with Fake_Tools only: probe, frames, cameras (Requirements 5.11, 8.3)."""

from __future__ import annotations

import inspect
import json
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from pipeline.colmap_io import ColmapModel, read_model
from pipeline.colmap_run import scene_problems, solve_cameras
from pipeline.frame_select import select_and_save
from pipeline.fsutil import sha256_file
from pipeline.paths import run_paths
from pipeline.probe import probe_video
from pipeline.reports import new_step_report
from pipeline.settings import Settings
from tests.fakes import FakeColmap, FakeDecoder, FakeProbe, probe_json
from tests.strategies import model_from_tracks

SPEND_VAR = "REVENANT_APPROVED_SPEND"
LOOSE = 3  # images at the end of the clip that share no point with the rest


def mapper_model(options: dict[str, str]) -> list[ColmapModel]:
    """What the fake global_mapper "solves": one model over every frame in `image_path`, where
    the last LOOSE frames share 30 points with each other (a second Group) and none with the
    main group."""
    folder = Path(options["image_path"])
    names = sorted(p.name for p in folder.iterdir())
    with Image.open(folder / names[0]) as first:
        width, height = first.size
    main = list(range(len(names) - LOOSE))
    loose = list(range(len(names) - LOOSE, len(names)))
    tracks = [main] * 40 + [loose] * 30
    model = model_from_tracks(
        list(range(1, len(names) + 1)), tracks, unlinked=[1] * len(names), with_frames=True, seed=11
    )
    model.images.names = names
    model.cameras.widths[:] = width
    model.cameras.heights[:] = height
    return [model]


def test_local_steps_build_a_checked_scene_with_fakes_only(tmp_path: Path) -> None:
    spend_before = os.environ.get(SPEND_VAR)
    modules_before = set(sys.modules)
    settings = Settings()
    video = tmp_path / "clip.mov"
    video.write_bytes(b"not really a video; the fakes never read it")
    paths = run_paths(tmp_path / "outputs", "desk-fake")
    paths.root.mkdir(parents=True)
    probe, decoder = FakeProbe(probe_json(width=160, height=120, duration="10.0")), FakeDecoder(n_frames=60)
    colmap = FakeColmap(models={"global_mapper": mapper_model})

    info = probe_video(video, probe, settings.probe)
    selection = select_and_save(video, info, paths, decoder, settings.frames)
    sha = sha256_file(video)
    report = new_step_report("cameras", simulated=True, video_sha256=sha)
    summary = solve_cameras(paths, selection, colmap, settings.cameras, report)

    names = list(selection.names)
    kept, dropped = names[:-LOOSE], names[-LOOSE:]
    assert summary.mapper_used == "global_mapper"
    assert summary.placed == len(names)
    assert summary.kept == len(kept)
    assert summary.solve.dropped == tuple(dropped)
    assert colmap.commands == [
        "feature_extractor",
        "sequential_matcher",
        "sequential_matcher",
        "view_graph_calibrator",
        "global_mapper",
        "image_undistorter",
    ]

    # The Scene_Folder passes the scene check against the solved model.
    solved = read_model(paths.solved)
    assert scene_problems(paths.scene, solved, kept, settings.cameras.pose_tolerance) == []
    assert sorted(p.name for p in paths.scene_images.iterdir()) == kept
    assert read_model(paths.scene_sparse).cameras.model_ids.tolist() == [1]
    for folder in (paths.frames, paths.match):
        assert sorted(p.name for p in folder.iterdir()) == kept  # dropped files deleted
    assert len(read_model(paths.sparse / "0").images.ids) == len(names)  # mapper output untouched

    # The cameras Step_Report records a completed, simulated step.
    data = json.loads(paths.step_report("cameras").read_text())
    assert data["status"] == "success"
    assert data["completed"] is True
    assert data["simulated"] is True
    assert data["video_sha256"] == sha
    assert data["error"] is None
    assert data["versions"] == {"colmap": "4.2.1"}
    assert data["counts"]["scene_images"] == len(kept)
    assert data["counts"]["scene_points3d"] == summary.points3d == 40
    assert data["counts"]["models"] == [len(names)]
    assert data["counts"]["mapper_used"] == "global_mapper"
    assert data["counts"]["fallback"] is None
    assert data["counts"]["solve_check"] == {
        "groups": 2,
        "sizes": [len(kept), LOOSE],
        "kept": len(kept),
        "dropped": LOOSE,
        "dropped_names": dropped,
    }
    assert [c["command"] for c in data["commands"]] == colmap.commands
    assert all(c["exit_code"] == 0 for c in data["commands"])
    assert data["seconds"] >= 0

    # No Modal on the path: no step takes a Modal tool or factory, nothing Modal was imported,
    # and the spend variable was never set.
    for step in (probe_video, select_and_save, solve_cameras):
        params = inspect.signature(step).parameters
        assert not any("modal" in name.lower() for name in params), step.__name__
    added = set(sys.modules) - modules_before
    assert not any(m.split(".")[0] in ("modal", "infra") for m in added)
    assert os.environ.get(SPEND_VAR) == spend_before is None
    assert np.isfinite(data["seconds"])
