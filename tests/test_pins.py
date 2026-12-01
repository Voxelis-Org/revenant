"""The Modal pins are exact and readable without Modal (Requirements 10.2, 10.3, 10.4, 10.8).

`infra.modal.pins` is imported in a subprocess, which also reports whether `modal` got loaded.
A pin still equal to "TODO-verify" makes its test skip with a reason naming it (the Owner's
deviation from the design, see tasks.md Notes), so check.sh stays green before the first
approved build.
"""

from __future__ import annotations

import ast
import functools
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
MODAL_DIR = REPO / "infra" / "modal"
TODO = "TODO-verify"

SCRIPT = """
import json, sys
import infra.modal.pins as pins
values = {k: v for k, v in vars(pins).items() if k.isupper()}
print(json.dumps({"pins": values, "modal_loaded": "modal" in sys.modules}))
"""

APT_ENTRY = re.compile(r"^[a-z0-9.+-]+=\S+$")
REQUIREMENT = re.compile(r"^(?P<name>[A-Za-z0-9][A-Za-z0-9._-]*)==(?P<version>[A-Za-z0-9.+!_-]+)$")
HASH_OPTION = re.compile(r"^--hash=sha256:[0-9a-f]{64}$")
DIGEST = re.compile(r"^sha256:[0-9a-f]{64}$")
HEX64 = re.compile(r"^[0-9a-f]{64}$")
SNAPSHOT = re.compile(r"^\d{8}T\d{6}Z$")
FORBIDDEN_DEFS = {"write_splat", "read_splat", "read_scene"}


@functools.cache
def _loaded() -> dict:
    out = subprocess.run(
        [sys.executable, "-c", SCRIPT],
        cwd=REPO,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert out.returncode == 0, out.stderr
    return json.loads(out.stdout.strip().splitlines()[-1])


def _pin(name: str):
    """The pin's value; skips the calling test while the value is still TODO-verify."""
    value = _loaded()["pins"][name]
    if value == TODO:
        pytest.skip(f"{name} is still {TODO}; the first approved build must confirm it")
    return value


def _strings(value) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, list | tuple):
        return [s for v in value for s in _strings(v)]
    if isinstance(value, dict):
        return [s for k, v in value.items() for s in (*_strings(k), *_strings(v))]
    return []


def _requirement_entries(text: str) -> list[list[str]]:
    """Each requirement of a pip requirements file as its tokens, continuation lines joined."""
    entries, current = [], ""
    for raw in text.splitlines():
        line = raw.rstrip()
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        current += " " + line.strip()
        if current.endswith("\\"):
            current = current[:-1]
            continue
        tokens = current.split()
        current = ""
        if tokens[0].startswith("--"):  # --index-url / --extra-index-url lines
            continue
        entries.append(tokens)
    return entries


def test_pins_import_without_modal() -> None:
    result = _loaded()
    assert result["modal_loaded"] is False
    assert result["pins"]["APP_NAME"] == "revenant-recon"


def test_apt_packages_pinned() -> None:
    packages = _pin("APT_PACKAGES")
    assert packages
    for entry in packages:
        if entry == TODO:
            pytest.skip(f"APT_PACKAGES entry is still {TODO}")
        assert APT_ENTRY.match(entry), entry


def test_apt_snapshot_pinned() -> None:
    assert SNAPSHOT.match(_pin("APT_SNAPSHOT"))


def test_base_image_pinned() -> None:
    assert _pin("BASE_IMAGE") == "nvidia/cuda:12.4.1-devel-ubuntu22.04"
    assert DIGEST.match(_pin("BASE_IMAGE_DIGEST"))


def test_cuda_architectures() -> None:
    assert tuple(_pin("CUDA_ARCHS")) == ("8.0", "8.6", "8.9", "9.0")
    assert _pin("BUILD_ENV")["TORCH_CUDA_ARCH_LIST"] == "8.0;8.6;8.9;9.0"


def test_gsplat_pinned() -> None:
    assert _pin("GSPLAT_VERSION") == "1.5.3"
    assert HEX64.match(_pin("GSPLAT_SDIST_SHA256"))
    assert _pin("TORCH_VERSION") == "2.6.0+cu124"


def test_train_requirements_hashed() -> None:
    path = REPO / _pin("TRAIN_REQUIREMENTS")
    assert path.is_file(), f"{path} is missing; generate it with the uv pip compile command in design.md"
    entries = _requirement_entries(path.read_text())
    assert entries
    names = {}
    for tokens in entries:
        match = REQUIREMENT.match(tokens[0])
        assert match, f"not an exact pin: {tokens[0]}"
        hashes = tokens[1:]
        assert hashes, f"{tokens[0]} has no hash"
        for option in hashes:
            assert HASH_OPTION.match(option), f"{tokens[0]}: bad option {option}"
        names[match["name"].lower()] = match["version"]
    assert names.get("torch") == _pin("TORCH_VERSION")
    assert "gsplat" not in names  # built from its pinned sdist in a separate layer


def test_train_requirements_input_exact() -> None:
    lines = [
        line.strip()
        for line in (MODAL_DIR / "requirements-train.in").read_text().splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    assert lines
    for line in lines:
        assert REQUIREMENT.match(line), f"not an exact pin: {line}"


def test_no_todo_markers() -> None:
    pending = [
        f"{name}={text!r}"
        for name, value in sorted(_loaded()["pins"].items())
        for text in _strings(value)
        if "TODO" in text
    ]
    if pending:
        pytest.skip(f"pins still marked TODO: {', '.join(pending)}; the first approved build must confirm them")


def test_no_copied_pipeline_functions() -> None:
    files = sorted(MODAL_DIR.rglob("*.py"))
    assert files
    for path in files:
        tree = ast.parse(path.read_text(), filename=str(path))
        defined = {
            node.name
            for node in ast.walk(tree)
            if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef)
        }
        assert not defined & FORBIDDEN_DEFS, f"{path} defines {sorted(defined & FORBIDDEN_DEFS)}"


def test_splat_transform_pinned_by_its_lockfile() -> None:
    """T19: Node by version and sha256; splat-transform and every dependency by package-lock.json."""
    import json

    from pipeline.splat_view import SPLAT_TRANSFORM_VERSION

    assert re.fullmatch(r"\d+\.\d+\.\d+", _pin("NODE_VERSION")) and HEX64.match(_pin("NODE_SHA256"))
    assert _pin("SPLAT_TRANSFORM_VERSION") == SPLAT_TRANSFORM_VERSION
    folder = REPO / _pin("SPLAT_TRANSFORM_DIR")
    package = json.loads((folder / "package.json").read_text())
    assert package["dependencies"] == {"@playcanvas/splat-transform": SPLAT_TRANSFORM_VERSION}
    lock = json.loads((folder / "package-lock.json").read_text())
    installed = {k: v for k, v in lock["packages"].items() if k}
    assert installed["node_modules/@playcanvas/splat-transform"]["version"] == SPLAT_TRANSFORM_VERSION
    assert all(v.get("integrity", "").startswith("sha512-") and v.get("resolved") for v in installed.values())
