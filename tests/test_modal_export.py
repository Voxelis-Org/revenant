"""The Modal app `revenant-export` checks the Spend_Gate before `import modal`, as app.py does.

The only executions of `infra/modal/export.py` are the subprocesses below, which run with
REVENANT_APPROVED_SPEND and MODAL_IS_REMOTE removed from their environment, so the gate fails
and no Modal code is loaded. The rest is a static AST check of the source.
"""

from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
EXPORT = REPO / "infra" / "modal" / "export.py"
GATE_VARS = ("REVENANT_APPROVED_SPEND", "MODAL_IS_REMOTE")

SCRIPT = """
import json, sys
from pipeline.errors import SpendNotApproved
result = {"raised": None, "message": None}
try:
    import infra.modal.export
except SpendNotApproved as exc:
    result["raised"] = "SpendNotApproved"
    result["message"] = str(exc)
result["modal_loaded"] = sorted(m for m in sys.modules if m.split(".")[0] == "modal")
result["export_loaded"] = "infra.modal.export" in sys.modules
print(json.dumps(result))
"""


def test_gate_refuses_without_approval() -> None:
    env = {k: v for k, v in os.environ.items() if k not in GATE_VARS}
    out = subprocess.run(
        [sys.executable, "-c", SCRIPT], cwd=REPO, env=env, capture_output=True, text=True, timeout=120, check=False
    )
    assert out.returncode == 0, out.stderr
    result = json.loads(out.stdout.strip().splitlines()[-1])
    assert result["raised"] == "SpendNotApproved"
    assert "REVENANT_APPROVED_SPEND" in result["message"]
    assert result["modal_loaded"] == []
    assert result["export_loaded"] is False


def test_gate_comes_before_import_modal() -> None:
    body = ast.parse(EXPORT.read_text(), filename=str(EXPORT)).body
    gate = next(
        i for i, node in enumerate(body) if isinstance(node, ast.If) and "MODAL_IS_REMOTE" in ast.unparse(node.test)
    )
    node = body[gate]
    assert ast.unparse(node.test) == "os.environ.get('MODAL_IS_REMOTE') != '1'"
    assert [ast.unparse(s) for s in node.body] == ["require_approved(os.environ)"]
    for stmt in body[:gate]:
        assert isinstance(stmt, ast.Import | ast.ImportFrom | ast.Expr), ast.unparse(stmt)
        modules = [a.name for a in stmt.names] if isinstance(stmt, ast.Import) else []
        if isinstance(stmt, ast.ImportFrom):
            modules = [stmt.module or ""]
        assert not any(m.split(".")[0] in ("modal", "infra") for m in modules), ast.unparse(stmt)
    following = body[gate + 1]
    assert isinstance(following, ast.Import) and [a.name for a in following.names] == ["modal"]


def test_image_pins_numpy_like_pyproject() -> None:
    pyproject = (REPO / "pyproject.toml").read_text()
    pins = [
        n.value
        for n in ast.walk(ast.parse(EXPORT.read_text()))
        if isinstance(n, ast.Constant) and isinstance(n.value, str) and n.value.startswith("numpy==")
    ]
    assert pins == ["numpy==2.2.6"]
    assert f'"{pins[0]}"' in pyproject
