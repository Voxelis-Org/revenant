"""`revenant fsck` on the command line. CPU only, synthetic outputs trees."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from pipeline import cli
from tests.test_api_fsck import healthy
from tests.test_api_mcp import REPO, snapshot


@pytest.fixture
def root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    healthy(tmp_path)
    monkeypatch.setattr(cli, "outputs_root", lambda: tmp_path)
    return tmp_path


def run(argv: list[str], capsys: pytest.CaptureFixture[str]) -> tuple[int, str, str]:
    code = cli.main(argv)
    out, err = capsys.readouterr()
    return code, out, err


def test_clean_tree_exits_0(root: Path, capsys: pytest.CaptureFixture[str]) -> None:
    code, out, err = run(["fsck"], capsys)
    assert (code, err) == (0, "")
    assert out.startswith("checked 2 commits, 1 diff, 1 place, 1 job, 1 upload; hashes not verified")
    assert "0 errors, 0 warnings, 0 info" in out and "disk usage, largest first:" in out
    code, out, _ = run(["fsck", "--verify-hashes"], capsys)
    assert code == 0 and "2 splat hashes verified" in out


def test_errors_exit_1_and_warnings_do_not(root: Path, capsys: pytest.CaptureFixture[str]) -> None:
    (root / "a" / "splat" / f".clean.ply.tmp-{999_999_999}-abcdef").write_bytes(b"x")
    code, out, _ = run(["fsck"], capsys)
    assert code == 0 and out.startswith("warning file a/splat/.clean.ply.tmp-")
    (root / "b" / "splat" / "clean.ply").unlink()
    code, out, _ = run(["fsck"], capsys)
    assert code == 1 and "error commit b:" in out and "1 error, 1 warning" in out


def test_json_and_outputs_flag(root: Path, tmp_path_factory: pytest.TempPathFactory, capsys) -> None:
    other = tmp_path_factory.mktemp("other")
    (other / "x" / "frames").mkdir(parents=True)
    code, out, _ = run(["fsck", "--json", "--outputs", str(other)], capsys)
    data = json.loads(out)
    assert code == 1 and data["ok"] is False and data["root"] == str(other.absolute())
    assert [f["check"] for f in data["findings"]] == ["missing-report"]
    code, out, _ = run(["fsck", "--json"], capsys)
    assert code == 0 and json.loads(out)["summary"] == {"error": 0, "warning": 0, "info": 0}


def test_fsck_writes_nothing(root: Path, capsys: pytest.CaptureFixture[str]) -> None:
    (root / "a" / "report.json").write_text("{")
    before = snapshot(root)
    for argv in (["fsck"], ["fsck", "--verify-hashes"], ["fsck", "--json"]):
        run(argv, capsys)
    assert snapshot(root) == before


SCRIPT = """
import sys
from pipeline import cli
code = cli.main(sys.argv[1:])
bad = sorted(m for m in sys.modules if m.split(".")[0] in ("infra", "modal"))
sys.exit(10 if bad else code)
"""


def test_fsck_never_imports_infra_or_modal(tmp_path: Path) -> None:
    healthy(tmp_path)
    done = subprocess.run(
        [sys.executable, "-c", SCRIPT, "fsck", "--verify-hashes", "--outputs", str(tmp_path)],
        capture_output=True,
        text=True,
        cwd=REPO,
        timeout=60,
    )
    assert done.returncode == 0, done.stderr + done.stdout
