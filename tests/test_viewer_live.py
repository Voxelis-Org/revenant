"""The live 3D viewer (web/viewer.js) under Node with a fake DOM, fetch, three.js and Spark.

tests/js/ drives showCommit and showDiff with synthetic answers: SOG first with the PLY as
fallback, the full-PLY switch, cancellation of superseded loads, failed fetches, decode
failures, missing or lost WebGL, Retry and check sheets, and keyboard focus. No browser, GPU,
network or Modal; docs/web.md says how to run the same checks by hand.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
JS = ROOT / "tests" / "js"


@pytest.mark.parametrize("name", sorted(p.name for p in JS.glob("*.test.mjs")))
def test_live_viewer(name: str) -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is needed to run the live-viewer checks")
    hooks = subprocess.run(
        [node, "-p", "typeof require('node:module').registerHooks"], text=True, capture_output=True, check=False
    )
    if hooks.stdout.strip() != "function":
        pytest.skip("the live-viewer checks need Node 22.15 or newer (module.registerHooks)")
    result = subprocess.run(
        [
            node,
            "--disable-warning=MODULE_TYPELESS_PACKAGE_JSON",
            "--import",
            "./tests/js/register.mjs",
            "--test",
            f"tests/js/{name}",
        ],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=False,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout[-6000:] + result.stderr[-2000:]


def test_every_live_viewer_check_file_runs() -> None:
    assert {p.name for p in JS.glob("*.test.mjs")} >= {"viewer_live.test.mjs", "viewer_spark_missing.test.mjs"}
