"""The full-size memory test (Requirements 13.16, 14.11, 16.9).

Runs only with REVENANT_SLOW_TESTS=1 (conftest skips it otherwise). It writes a
GAUSSIAN_CAP-Gaussian SH 3 splat with normals (62 float32 properties, about 744 MB) in
chunks, runs the clean and check steps in real child processes, and asserts that each
recorded peak resident memory is within the budget.
"""

from __future__ import annotations

import json
import shutil
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest

from pipeline.colmap_io import write_model
from pipeline.paths import RunPaths, run_paths
from pipeline.settings import GAUSSIAN_CAP, CheckSettings, CleanSettings
from pipeline.splat_ply import standard_names, write_rows
from pipeline.tools import SubprocessChildRunner
from tests.fakes import synthetic_model

WRITE_CHUNK = 65_536  # rows per written chunk, about 16 MB


def synthetic_rows(count: int, seed: int = 0) -> Iterator[np.ndarray]:
    """SH 3 rows with normals: positions in a 20-unit cube, opacities well above the cut,
    unit rotations. Generated chunk by chunk, so the whole splat is never in memory."""
    names = standard_names(3, normals=True)
    col = {name: i for i, name in enumerate(names)}
    rng = np.random.default_rng(seed)
    for start in range(0, count, WRITE_CHUNK):
        n = min(WRITE_CHUNK, count - start)
        rows = rng.normal(0.0, 0.3, (n, len(names))).astype(np.float32)
        rows[:, [col["x"], col["y"], col["z"]]] = rng.uniform(-10, 10, (n, 3)) + [0, 0, 35]
        rows[:, [col["nx"], col["ny"], col["nz"]]] = 0.0
        rows[:, col["opacity"]] = rng.uniform(0.0, 4.0, n)
        rows[:, [col["scale_0"], col["scale_1"], col["scale_2"]]] = rng.uniform(-6, -3, (n, 3))
        rot = rng.normal(size=(n, 4))
        rows[:, [col[f"rot_{i}"] for i in range(4)]] = rot / np.linalg.norm(rot, axis=1, keepdims=True)
        yield rows


def make_run(root: Path, count: int) -> RunPaths:
    """A Run_Folder with `splat/trained.ply` of `count` Gaussians and a small scene."""
    paths = run_paths(root, "memory-slow")
    write_rows(paths.trained, standard_names(3, normals=True), count, synthetic_rows(count))
    write_model(paths.scene_sparse, synthetic_model(["a.jpg", "b.jpg", "c.jpg"], 64, 48, n_points=200, model_id=1))
    return paths


@pytest.mark.slow
def test_clean_and_check_stay_within_the_memory_budget(tmp_path: Path) -> None:
    paths = make_run(tmp_path, GAUSSIAN_CAP)
    runner = SubprocessChildRunner(log_dir=tmp_path / "logs")
    budgets = {"clean": CleanSettings().memory_budget_bytes, "check": CheckSettings().memory_budget_bytes}
    try:
        for step in ("clean", "check"):
            code = runner.run(step, paths.root, simulated=True)
            report = json.loads(paths.step_report(step).read_text())
            assert code == 0, report["error"]
            assert report["memory_budget_bytes"] == budgets[step] == 1_500_000_000
            assert report["peak_rss_bytes"] <= 1_500_000_000, f"{step} peak {report['peak_rss_bytes']} bytes"
            assert report["counts"]["over_budget"] is False
    finally:
        shutil.rmtree(paths.splat, ignore_errors=True)
