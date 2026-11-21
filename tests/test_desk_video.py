"""The real desk video through the real local tools, up to the cameras step (Requirements 16.5, 16.8).

Runs only when REVENANT_DESK_VIDEO names a regular file (the marker skip is in conftest.py).
No Modal: `until="cameras"` and an env without the spend variable, so the gate is never reached.
A pass here, with `simulated: false` in the Report, is a measured local result for that video.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from pipeline.cli import real_tools
from pipeline.paths import run_paths
from pipeline.run import RunRequest, run_commit
from pipeline.settings import Settings

SPEND_VAR = "REVENANT_APPROVED_SPEND"
COMMIT = "desk-video"


@pytest.mark.desk_video
@pytest.mark.needs_ffmpeg
@pytest.mark.needs_colmap
def test_desk_video_reaches_cameras_done(tmp_path: Path) -> None:
    video = Path(os.environ["REVENANT_DESK_VIDEO"])
    env = {k: v for k, v in os.environ.items() if k != SPEND_VAR}
    outputs = tmp_path / "outputs"
    req = RunRequest(video=video, video_arg=str(video), commit_name=COMMIT, until="cameras")

    out = run_commit(req, outputs_root=outputs, tools=real_tools(), settings=Settings(), env=env)

    paths = run_paths(outputs, COMMIT)
    assert out.exit_code == 0, out.stderr
    report = json.loads(paths.report.read_text())
    assert report["status"] == "cameras_done"
    assert report["simulated"] is False
    images = [p for p in paths.scene_images.iterdir() if p.is_file()]
    assert len(images) >= 20
