"""Importing every pipeline module loads no heavy or remote module (Requirements 16.6, 16.7)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
FORBIDDEN = ("torch", "gsplat", "modal", "scipy", "infra")

SCRIPT = """
import importlib, json, pkgutil, sys
import pipeline
names = ["pipeline"]
for info in pkgutil.walk_packages(pipeline.__path__, "pipeline."):
    importlib.import_module(info.name)
    names.append(info.name)
forbidden = %r
loaded = sorted(m for m in sys.modules if m.split(".")[0] in forbidden)
print(json.dumps({"modules": names, "loaded": loaded}))
"""


def test_pipeline_imports_load_no_forbidden_module() -> None:
    out = subprocess.run(
        [sys.executable, "-c", SCRIPT % (FORBIDDEN,)],
        cwd=REPO,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert out.returncode == 0, out.stderr
    result = json.loads(out.stdout.strip().splitlines()[-1])
    assert "pipeline" in result["modules"]
    assert result["loaded"] == []
