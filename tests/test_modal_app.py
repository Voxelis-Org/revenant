"""The Modal_App checks the Spend_Gate before `import modal` (Requirements 9.6, 9.7, 10.2, 10.3, 10.7).

The only executions of `infra/modal/app.py` are the subprocesses below, which run with
REVENANT_APPROVED_SPEND and MODAL_IS_REMOTE removed from their environment, so the gate fails
and no Modal code is loaded. Everything else is a static AST check of the source.
"""

from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
APP = REPO / "infra" / "modal" / "app.py"
GATE_VARS = ("REVENANT_APPROVED_SPEND", "MODAL_IS_REMOTE")

IMPORT_APP = "import infra.modal.app"
CONSTRUCT_CLIENT = "from infra.modal.client import ModalClient\nModalClient()"

SCRIPT = """
import json, sys
from pipeline.errors import SpendNotApproved
result = {"raised": None, "message": None}
try:
%s
except SpendNotApproved as exc:
    result["raised"] = "SpendNotApproved"
    result["message"] = str(exc)
result["modal_loaded"] = sorted(m for m in sys.modules if m.split(".")[0] == "modal")
result["app_loaded"] = "infra.modal.app" in sys.modules
print(json.dumps(result))
"""


def _run_without_approval(body: str) -> dict:
    env = {k: v for k, v in os.environ.items() if k not in GATE_VARS}
    indented = "\n".join("    " + line for line in body.splitlines())
    out = subprocess.run(
        [sys.executable, "-c", SCRIPT % indented],
        cwd=REPO,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert out.returncode == 0, out.stderr
    return json.loads(out.stdout.strip().splitlines()[-1])


IMPORT_SITE = "import infra.modal.site"


@pytest.mark.parametrize(
    "body", [IMPORT_APP, CONSTRUCT_CLIENT, IMPORT_SITE], ids=["import_app", "construct_client", "import_site"]
)
def test_gate_refuses_without_approval(body: str) -> None:
    result = _run_without_approval(body)
    assert result["raised"] == "SpendNotApproved"
    assert "REVENANT_APPROVED_SPEND" in result["message"]
    assert "1" in result["message"]
    assert result["modal_loaded"] == []
    assert result["app_loaded"] is False


# --- static checks of app.py ----------------------------------------------------------------


def _module() -> ast.Module:
    return ast.parse(APP.read_text(), filename=str(APP))


def _is_import_of(node: ast.stmt, name: str) -> bool:
    return isinstance(node, ast.Import) and any(alias.name == name for alias in node.names)


def _gate_index(body: list[ast.stmt]) -> int:
    for i, node in enumerate(body):
        if isinstance(node, ast.If) and "MODAL_IS_REMOTE" in ast.unparse(node.test):
            return i
    raise AssertionError("no MODAL_IS_REMOTE gate statement in app.py")


def test_gate_comes_before_import_modal() -> None:
    body = _module().body
    gate = _gate_index(body)
    node = body[gate]
    assert isinstance(node, ast.If)
    assert ast.unparse(node.test) == "os.environ.get('MODAL_IS_REMOTE') != '1'"
    assert [ast.unparse(s) for s in node.body] == ["require_approved(os.environ)"]
    assert not node.orelse
    # Before the gate: only the docstring and imports, none of them Modal.
    before = body[:gate]
    for stmt in before:
        assert isinstance(stmt, ast.Import | ast.ImportFrom | ast.Expr), ast.unparse(stmt)
        modules = [a.name for a in stmt.names] if isinstance(stmt, ast.Import) else []
        if isinstance(stmt, ast.ImportFrom):
            modules = [stmt.module or ""]
        assert not any(m.split(".")[0] in ("modal", "infra") for m in modules), ast.unparse(stmt)
    assert any(
        isinstance(s, ast.ImportFrom) and s.module == "pipeline.spend_gate" and s.names[0].name == "require_approved"
        for s in before
    )
    assert _is_import_of(body[gate + 1], "modal")


def _calls(tree: ast.AST) -> list[ast.Call]:
    return [n for n in ast.walk(tree) if isinstance(n, ast.Call)]


def test_app_name_comes_from_pins() -> None:
    tree = _module()
    apps = [c for c in _calls(tree) if ast.unparse(c.func) == "modal.App"]
    assert len(apps) == 1
    assert [ast.unparse(a) for a in apps[0].args] == ["APP_NAME"]
    imported = {
        alias.name
        for s in tree.body
        if isinstance(s, ast.ImportFrom) and s.module == "infra.modal.pins"
        for alias in s.names
    }
    assert {"APP_NAME", "VOLUME_NAME", "GSPLAT_SDIST_SHA256", "BASE_IMAGE_DIGEST"} <= imported


def test_train_decorator_values() -> None:
    tree = _module()
    functions = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "train"]
    assert len(functions) == 1
    decorators = [d for d in functions[0].decorator_list if isinstance(d, ast.Call)]
    assert [ast.unparse(d.func) for d in decorators] == ["app.function"]
    keywords = {k.arg: k.value for k in decorators[0].keywords}
    literal = {k: ast.literal_eval(v) for k, v in keywords.items() if k not in ("image", "volumes")}
    assert literal == {
        "gpu": "H100",
        "timeout": 3600,
        "retries": 0,
        "max_containers": 1,
        "cpu": 4.0,
        "memory": 32768,
    }
    assert ast.unparse(keywords["image"]) == "train_image"
    assert ast.unparse(keywords["volumes"]) == "{VOLUME_MOUNT: runs_volume}"


def test_trainer_imported_inside_train_only() -> None:
    tree = _module()
    top_level = ast.unparse(
        ast.Module(body=[s for s in tree.body if not isinstance(s, ast.FunctionDef)], type_ignores=[])
    )
    assert "trainer" not in top_level.replace("train_image", "")
    for name in ("torch", "gsplat"):
        assert not any(
            (isinstance(s, ast.Import) and any(a.name.split(".")[0] == name for a in s.names))
            or (isinstance(s, ast.ImportFrom) and (s.module or "").split(".")[0] == name)
            for s in tree.body
        )
    train = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "train")
    assert any(
        isinstance(s, ast.ImportFrom) and s.module == "infra.modal" and any(a.name == "trainer" for a in s.names)
        for s in ast.walk(train)
    )


def test_gsplat_install_line() -> None:
    strings = [n.value for n in ast.walk(_module()) if isinstance(n, ast.Constant) and isinstance(n.value, str)]
    installs = [s for s in strings if "pip install" in s and "gsplat" in s]
    assert len(installs) == 1
    line = installs[0]
    assert "--require-hashes" in line
    assert "--no-binary gsplat" in line
    assert "--no-deps" in line


# --- the hosted site (infra/modal/site.py, docs/site.md) ---------------------------------------

SITE = REPO / "infra" / "modal" / "site.py"


def test_site_gate_comes_before_import_modal_and_never_bakes_in_spend() -> None:
    source = SITE.read_text()
    body = ast.parse(source).body
    gate = _gate_index(body)
    assert [ast.unparse(s) for s in body[gate].body] == ["require_approved(os.environ)"]
    assert _is_import_of(body[gate + 1], "modal")
    # The spend variable reaches only the job's own environment (run_job), never an image or a secret.
    site_env = next(n for n in body if isinstance(n, ast.Assign) and ast.unparse(n.targets[0]) == "SITE_ENV")
    assert "SPEND" not in ast.unparse(site_env.value)
    assert source.count('ENV_VAR: "1"') == 1


def test_site_web_function_is_one_small_container() -> None:
    tree = ast.parse(SITE.read_text())
    web = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "web")
    function = next(d for d in web.decorator_list if ast.unparse(d).startswith("app.function"))
    kwargs = {k.arg: ast.unparse(k.value) for k in function.keywords}
    assert kwargs["max_containers"] == "1" and "gpu" not in kwargs
    run_job = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "run_job")
    job = {k.arg: ast.unparse(k.value) for k in run_job.decorator_list[0].keywords}
    assert job["retries"] == "0" and "gpu" not in job
