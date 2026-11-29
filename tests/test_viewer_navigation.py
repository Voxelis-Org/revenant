"""Check the camera track on CPU with Node and no browser dependencies."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

MODULE = Path(__file__).resolve().parents[1] / "web/demo/3d/navigation.js"


def test_path_preserves_frame_names_and_handles_turns_in_place() -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is needed to check the browser camera math")
    result = subprocess.run(
        [
            node,
            "--input-type=module",
            "-",
            str(MODULE),
        ],
        input="""
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
const module = readFileSync(process.argv[2]).toString("base64");
const { captureStops, captureUp, buildTrack, sampleTrack } = await import(`data:text/javascript;base64,${module}`);
const stops = captureStops({
  cameras: [0, 0, 0, NaN, 0, 0, 0, 0, 0],
  forward: [0, 0, 1, 0, 0, 1, 0, 0, -1],
  up: [0, 1, 0, 0, 1, 0, 0, -1, 0],
  names: ["000010.jpg", "000020.jpg", "000030.jpg"],
});
assert.deepEqual(stops.map((s) => s.frame), ["000010", "000030"]);
assert.deepEqual(captureUp(stops), [0, 1, 0]);
const path = buildTrack(stops);
assert(path.duration > 0);
assert.deepEqual(sampleTrack(path, 0).look, stops[0].look);
assert.deepEqual(sampleTrack(path, path.duration * 2).look, stops[1].look);
const half = sampleTrack(path, path.duration / 2);
assert(half.look.every(Number.isFinite));
assert(Math.abs(Math.hypot(...half.look) - 1) < 1e-8);
assert.equal(sampleTrack(buildTrack([]), 0), null);
assert.equal(buildTrack(stops.slice(0, 1)).duration, 0);
""",
        text=True,
        capture_output=True,
        check=False,
        timeout=15,
    )
    assert result.returncode == 0, result.stderr
