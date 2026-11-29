"""`revenant log` and `revenant show` (spec place-history, Requirement 3). CPU only, synthetic outputs."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from pipeline import cli
from tests.test_api_mcp import REPO, build_outputs, snapshot


@pytest.fixture
def root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    build_outputs(tmp_path, sheet_size=(32, 18))
    monkeypatch.setattr(cli, "outputs_root", lambda: tmp_path)
    monkeypatch.delenv("NO_COLOR", raising=False)
    return tmp_path


def run(argv: list[str], capsys: pytest.CaptureFixture[str]) -> tuple[int, str, str]:
    code = cli.main(argv)
    out, err = capsys.readouterr()
    return code, out, err


def test_log_every_place_and_one(root: Path, capsys: pytest.CaptureFixture[str]) -> None:
    code, out, err = run(["log"], capsys)
    assert code == 0 and err == ""
    assert out.startswith("place desk · 3 commits · base a")
    assert out.index("commit c") < out.index("commit b") < out.index("commit a (base)")
    assert "a..b: 3 removed regions, 1 added region" in out
    assert "b..c: No diff shown: too few shared points (12)" in out
    assert run(["log", "desk"], capsys)[1] == out


def test_log_without_places(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(cli, "outputs_root", lambda: tmp_path)
    code, out, _ = run(["log"], capsys)
    assert code == 0 and out.startswith("No places yet.")


def test_show_range_and_commit(root: Path, capsys: pytest.CaptureFixture[str]) -> None:
    code, out, _ = run(["show", "a..b"], capsys)
    assert code == 0
    assert out.startswith("diff a..b\n")
    assert " region 1  removed | 4,717 " in out
    assert str(root / "_diffs" / "a__b" / "views" / "000087.png") in out
    assert "3D: http://127.0.0.1:8780/d/a/b" in out
    assert "\x1b" not in out  # captured output is not a terminal
    code, out, _ = run(["show", "b..c"], capsys)
    assert code == 0 and "No diff shown" in out and "3D:" not in out
    code, out, _ = run(["show", "a"], capsys)
    assert code == 0 and out.startswith("commit a (place desk)")


def test_colour_only_on_a_terminal_without_no_color(
    root: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sys.stdout, "isatty", lambda: True)
    assert "\x1b[31m" in run(["show", "a..b"], capsys)[1]
    monkeypatch.setenv("NO_COLOR", "1")
    assert "\x1b" not in run(["show", "a..b"], capsys)[1]


def test_show_range_prints_caution_hints(root: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from api import history
    from tests.test_api_history import HINTED
    from tests.test_api_store import make_diff

    assert history.CAUTION_NONE in run(["show", "a..b"], capsys)[1]
    make_diff(root, "a", "c", counts=HINTED["counts"], registration=HINTED["registration"])
    code, out, _ = run(["show", "a..c"], capsys)
    assert code == 0
    hints = out.split(history.CAUTION_HEADER + "\n", 1)[1].splitlines()
    assert hints[:2] == [
        "    Only 55.0 % of the judged surface is unchanged (under 60%): the two videos may not line up well, "
        "so every region may be less certain; a re-film may help.",
        "    The newer fit error is 4.5 % (over 3%): the alignment may be slightly off, which can show up as an "
        "added region next to a removed one.",
    ]
    assert "    Region 2 (added) may be region 1 moved rather than something new" in out


@pytest.mark.parametrize(
    ("argv", "code", "words"),
    [
        (["show", "A..b"], 2, "commit names must match"),
        (["show", "a..a"], 2, "two different commits"),
        (["show", "a...b"], 2, "commit names must match"),
        (["show", "../etc"], 2, "commit"),
        (["show", "a..c"], 1, "no diff of 'a' and 'c'"),
        (["show", "missing"], 1, "has no report"),
        (["log", "nowhere"], 1, "not found"),
        (["log", "No"], 2, "place"),
    ],
)
def test_errors(root: Path, capsys: pytest.CaptureFixture[str], argv: list[str], code: int, words: str) -> None:
    got, out, err = run(argv, capsys)
    assert (got, out) == (code, "")
    assert words in err


def test_history_writes_nothing(root: Path, capsys: pytest.CaptureFixture[str]) -> None:
    before = snapshot(root)
    for argv in (["log"], ["show", "a..b"], ["show", "b..c"], ["show", "a"], ["show", "zz..yy"]):
        run(argv, capsys)
    assert snapshot(root) == before


SCRIPT = """
import sys
from pipeline import cli
code = cli.main(sys.argv[1:])
bad = sorted(m for m in sys.modules if m.split(".")[0] in ("infra", "modal"))
sys.exit(10 if bad else code)
"""


def test_history_never_imports_infra_or_modal() -> None:
    for argv in (["log"], ["show", "test2-a..test2-b"], ["show", "nobody"]):
        done = subprocess.run(
            [sys.executable, "-c", SCRIPT, *argv], capture_output=True, text=True, cwd=REPO, timeout=60
        )
        assert done.returncode in (0, 1), done.stderr
