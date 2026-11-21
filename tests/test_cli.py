"""CLI tests (tasks 20.2, 20.3; Requirements 1.3-1.5, 1.8, 1.9).

Every test points `pipeline.cli.outputs_root` at a temporary folder and replaces
`pipeline.cli.real_tools` with Fake_Tools, so no test writes to the repository's `outputs/`
or reaches a real tool. The spend variable stays unset (conftest removes it).
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import textwrap
from pathlib import Path

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from PIL import Image

import pipeline.cli as cli
from pipeline.colmap_io import ColmapModel
from pipeline.errors import ToolFailure
from pipeline.tools import Tools
from tests.fakes import FakeColmap, FakeDecoder, FakeProbe, InProcessChildRunner, probe_json, synthetic_model


def _mapper(options: dict[str, str]) -> list[ColmapModel]:
    folder = Path(options["image_path"])
    names = sorted(p.name for p in folder.iterdir())
    with Image.open(folder / names[0]) as first:
        width, height = first.size
    return [synthetic_model(names, width, height, n_points=40)]


def _no_modal() -> object:
    raise AssertionError("the CLI tests never reach Modal")


def fake_tools(probe: FakeProbe | None = None) -> Tools:
    return Tools(
        ffprobe=probe or FakeProbe(probe_json(width=32, height=24, duration="5.0")),
        decoder=FakeDecoder(n_frames=20),
        colmap=FakeColmap(models={"global_mapper": _mapper}),
        modal_factory=_no_modal,  # type: ignore[arg-type]
        child_runner=InProcessChildRunner(),  # type: ignore[arg-type]
    )


@pytest.fixture(autouse=True)
def _isolated(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    outputs = tmp_path / "outputs"
    monkeypatch.setattr(cli, "outputs_root", lambda: outputs)
    monkeypatch.setattr(cli, "REMOTE_CAMERAS", False)
    monkeypatch.setattr(cli, "real_tools", fake_tools)
    return outputs


def _tree(root: Path) -> dict[str, bytes]:
    if not root.exists():
        return {}
    return {str(p.relative_to(root)): (p.read_bytes() if p.is_file() else b"<dir>") for p in sorted(root.rglob("*"))}


def _video(folder: Path) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    video = folder / "clip.mov"
    video.write_bytes(b"fake video")
    return video


# --- Property 1 (task 20.2) -------------------------------------------------------------------

_ALLOWED_FIRST = set("abcdefghijklmnopqrstuvwxyz0123456789")
_ALLOWED_REST = _ALLOWED_FIRST | {"_", "-"}


def matches_pattern(s: str) -> bool:
    """`^[a-z0-9][a-z0-9_-]{0,63}$` written out by hand."""
    return 1 <= len(s) <= 64 and s[0] in _ALLOWED_FIRST and all(c in _ALLOWED_REST for c in s[1:])


_names = st.one_of(
    st.text(max_size=70),
    st.text(alphabet="abc019_-A.\n /", max_size=66),
    st.from_regex(r"[a-z0-9][a-z0-9_-]{0,63}", fullmatch=True),
    st.from_regex(r"[a-z0-9][a-z0-9_-]{62,64}", fullmatch=True),
)


# Feature: commit-pipeline, Property 1: Commit names are accepted exactly by the pattern
@settings(max_examples=40, suppress_health_check=[HealthCheck.function_scoped_fixture, HealthCheck.too_slow])
@given(name=_names)
def test_commit_names_are_accepted_exactly_by_the_pattern(
    name: str, _isolated: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    outputs = _isolated
    with tempfile.TemporaryDirectory() as tmp:
        video = _video(Path(tmp))
        before = _tree(outputs)
        code = cli.main(["commit", str(video), f"--name={name}", "--until", "cameras"])
        captured = capsys.readouterr()
    if matches_pattern(name):
        assert code == 0, captured.err
        assert (outputs / name / "report.json").is_file()
    else:
        assert code == 2
        assert _tree(outputs) == before
        assert "^[a-z0-9][a-z0-9_-]{0,63}$" in captured.err
        assert repr(name) in captured.err


# --- Unit tests (task 20.3) -------------------------------------------------------------------


@pytest.mark.parametrize(
    "argv",
    [
        [],
        ["commit"],
        ["commit", "clip.mov"],
        ["commit", "--name", "a"],
        ["commit", "clip.mov", "--name", "a", "--until", "train"],
        ["push", "clip.mov", "--name", "a"],
    ],
)
def test_bad_arguments_print_the_usage_line_and_exit_2(
    argv: list[str], _isolated: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli.main(argv) == 2
    err = capsys.readouterr().err
    assert err.startswith("usage: revenant")
    assert not _isolated.exists()


def test_until_choices_are_named(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["commit", "clip.mov", "--name", "a", "--until", "check"]) == 2
    assert "invalid choice: 'check' (choose from 'cameras')" in capsys.readouterr().err


def test_missing_video(tmp_path: Path, _isolated: Path, capsys: pytest.CaptureFixture[str]) -> None:
    missing = str(tmp_path / "nope.mov")
    assert cli.main(["commit", missing, "--name", "a"]) == 2
    assert capsys.readouterr().err == f"cannot read video: {missing}\n"
    assert not _isolated.exists()


def test_a_folder_is_not_a_video(tmp_path: Path, _isolated: Path, capsys: pytest.CaptureFixture[str]) -> None:
    folder = tmp_path / "folder.mov"
    folder.mkdir()
    assert cli.main(["commit", str(folder), "--name", "a"]) == 2
    assert f"cannot read video: {folder}" in capsys.readouterr().err
    assert not _isolated.exists()


@pytest.mark.skipif(hasattr(os, "geteuid") and os.geteuid() == 0, reason="root can read any file")
def test_an_unreadable_video(tmp_path: Path, _isolated: Path, capsys: pytest.CaptureFixture[str]) -> None:
    video = _video(tmp_path)
    video.chmod(0)
    try:
        assert cli.main(["commit", str(video), "--name", "a"]) == 2
    finally:
        video.chmod(0o644)
    assert f"cannot read video: {video}" in capsys.readouterr().err
    assert not _isolated.exists()


def test_until_cameras_prints_the_scene_folder(
    tmp_path: Path, _isolated: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    video = _video(tmp_path)
    assert cli.main(["commit", str(video), "--name", "desk", "--until", "cameras"]) == 0
    out = capsys.readouterr().out.splitlines()
    assert out == [
        f"cameras done: {(_isolated / 'desk' / 'scene').absolute()}",
        f"report: {_isolated / 'desk' / 'report.json'}",
    ]


def test_a_stage_error_prints_stage_description_and_advice(
    tmp_path: Path, _isolated: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    failing = FakeProbe(ToolFailure("timeout", "ffprobe", None, 1200.0))
    monkeypatch.setattr(cli, "real_tools", lambda: fake_tools(failing))
    video = _video(tmp_path)
    assert cli.main(["commit", str(video), "--name", "desk"]) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.splitlines() == [
        "probe: ffprobe could not read the file (ffprobe ran past the 1200 s limit)",
        "advice: check the file path or re-export the clip as an ordinary phone video",
        f"report: {(_isolated / 'desk' / 'report.json').absolute()}",
    ]


def test_ready_to_train_exits_3_without_modal(
    tmp_path: Path, _isolated: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    video = _video(tmp_path)
    assert cli.main(["commit", str(video), "--name", "desk"]) == 3
    out = capsys.readouterr().out
    assert "ready to train" in out and "REVENANT_APPROVED_SPEND=1 uv run revenant commit" in out


def test_real_tools_imports_neither_infra_nor_modal_until_the_factory_is_called() -> None:
    code = textwrap.dedent(
        """
        import sys
        import pipeline.cli as cli
        tools = cli.real_tools()
        assert callable(tools.modal_factory)
        loaded = [m for m in sys.modules if m.split(".")[0] in ("infra", "modal")]
        assert not loaded, loaded
        print("ok")
        """
    )
    env = {k: v for k, v in os.environ.items() if k not in ("REVENANT_APPROVED_SPEND", "MODAL_IS_REMOTE")}
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, timeout=60)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "ok"
