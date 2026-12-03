"""CLI tests (tasks 20.2, 20.3; Requirements 1.3-1.5, 1.8, 1.9).

Every test points `pipeline.cli.outputs_root` at a temporary folder and replaces
`pipeline.cli.real_tools` with Fake_Tools, so no test writes to the repository's `outputs/`
or reaches a real tool. The spend variable stays unset (conftest removes it).
"""

from __future__ import annotations

import json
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
from pipeline.colmap_run import ADVICE_UPWARD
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
    st.sampled_from(["desk__2", "a__", "x_y", "a-_b"]),
)


# Feature: commit-pipeline, Property 1: Commit names are accepted exactly by the pattern (and without "__")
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
    if matches_pattern(name) and "__" not in name:
        assert code == 0, captured.err
        assert (outputs / name / "report.json").is_file()
    else:
        assert code == 2
        assert _tree(outputs) == before
        assert ("^[a-z0-9][a-z0-9_-]{0,63}$" if not matches_pattern(name) else "'__'") in captured.err
        assert repr(name) in captured.err


@pytest.mark.parametrize(
    ("older", "newer", "says"),
    [("a__x", "b", "'__'"), ("a", "x__b", "'__'"), ("a", "a", "two different commits"), ("A", "b", "must match")],
)
def test_diff_refuses_names_it_cannot_diff_before_anything_is_written(
    older: str, newer: str, says: str, _isolated: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli.main(["diff", older, newer]) == 2
    assert says in capsys.readouterr().err
    assert not _isolated.exists()


@pytest.mark.parametrize("outcome", ["diff", "no_diff", "render_error"])
def test_diff_reports_its_current_views_even_if_rendering_fails(
    outcome: str, _isolated: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from infra.modal import client

    newer_run = "run-b"
    for name, run_id in (("a", "run-a"), ("b", newer_run)):
        folder = _isolated / name
        folder.mkdir(parents=True)
        (folder / "report.json").write_text(json.dumps({"status": "completed", "run_id": run_id}))
    out = _isolated / "_diffs" / "a__b"
    (out / "views").mkdir(parents=True)
    (out / "views" / "1.png").write_bytes(b"stale")
    render_calls: list[int] = []

    def diff_result(*args) -> dict:
        counts = dict.fromkeys(("added", "removed", "unfilmed", "region_counts", "same_share"), 0)
        return {"registration": {"ok": True}, "diff": {"ok": outcome != "no_diff", "counts": counts}}

    def render_views(older: str, older_run: str, newer: str, folder: Path, count: int) -> list[Path]:
        assert (older, older_run, newer, folder) == ("a", "run-a", "b", out)
        assert json.loads((out / "report.json").read_text())["views"] == []
        render_calls.append(count)
        if outcome == "render_error":
            raise OSError("renderer failed")
        path = out / "views" / "2.png"
        path.write_bytes(b"current")
        return [path]

    monkeypatch.setattr(cli, "approved", lambda env: True)
    monkeypatch.setattr(client, "remote_diff", diff_result)
    monkeypatch.setattr(client, "remote_render_views", render_views)
    assert cli.main(["diff", "a", "b", "--views", "3"]) == (1 if outcome == "no_diff" else 0)
    report = json.loads((out / "report.json").read_text())
    assert report["newer_run"] == newer_run
    assert report["status"] == ("no_diff" if outcome == "no_diff" else "diff")
    assert report["views"] == (["2.png"] if outcome == "diff" else [])
    assert render_calls == ([] if outcome == "no_diff" else [3])
    assert ("check sheets unavailable" in capsys.readouterr().err) == (outcome == "render_error")


def test_repeat_before_refuses_an_alias_of_an_input_capture(
    _isolated: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    for name, digest in (("a", "0" * 64), ("b", "1" * 64), ("alias", "0" * 64)):
        folder = _isolated / name
        folder.mkdir(parents=True)
        (folder / "report.json").write_text(json.dumps({"status": "completed", "run_id": name, "video_sha256": digest}))
    assert cli.main(["diff", "a", "b", "--repeat-before", "alias"]) == 2
    assert "independently filmed" in capsys.readouterr().err
    assert not (_isolated / "_diffs").exists()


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
    assert out[:2] == [
        f"cameras done: {(_isolated / 'desk' / 'scene').absolute()}",
        f"report: {_isolated / 'desk' / 'report.json'}",
    ]
    assert len(out) == 3 and "frames were solved" in out[2] and out[2].endswith(ADVICE_UPWARD)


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


def test_preset_is_recorded_and_kept_in_the_continue_command(
    tmp_path: Path, _isolated: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    video = _video(tmp_path)
    argv = ["commit", str(video), "--name", "desk", "--preset", "quality", "--train-option", "holdout_every=8"]
    assert cli.main(argv) == 3
    out = capsys.readouterr().out
    assert "--preset quality --train-option holdout_every=8" in out
    report = json.loads((_isolated / "desk" / "report.json").read_text())
    assert report["preset"] == "quality" and report["train_options"] == ["holdout_every=8"]
    frames = json.loads((_isolated / "desk" / "reports" / "frames.json").read_text())
    assert frames["settings"]["frame_cap"] == 200


def test_default_preset_keeps_the_continue_command_short(
    tmp_path: Path, _isolated: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli.main(["commit", str(_video(tmp_path)), "--name", "desk"]) == 3
    assert "--preset" not in capsys.readouterr().out
    assert json.loads((_isolated / "desk" / "report.json").read_text())["preset"] == "default"


def test_unknown_preset_is_a_usage_error(tmp_path: Path, _isolated: Path) -> None:
    assert cli.main(["commit", str(_video(tmp_path)), "--name", "desk", "--preset", "huge"]) == 2
    assert not (_isolated / "desk").exists()


def test_interrupted_remote_camera_download_preserves_video_identity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from infra.modal import client

    video = _video(tmp_path / "input")
    root = tmp_path / "outputs"
    paths = cli.run_paths(root, "desk")
    calls = []

    def remote_cameras(clip: Path, name: str, sha: str, run_root: Path, frame_cap: int) -> tuple[int, list, list]:
        report = json.loads(paths.report.read_text())
        assert report["video_sha256"] == sha == cli.sha256_file(clip)
        assert report["status"] is None and run_root == paths.root
        calls.append(name)
        if len(calls) == 1:
            logs = run_root / "logs"
            logs.mkdir()
            (logs / "camera.log").write_text("partial download")
            raise KeyboardInterrupt
        return 0, [], []

    monkeypatch.setattr(client, "remote_cameras", remote_cameras)
    assert cli._remote_cameras(video, "desk", root, 150) == cli.EXIT_READY
    assert not paths.root.exists()

    monkeypatch.setattr(cli, "approved", lambda env: True)
    with pytest.raises(KeyboardInterrupt):
        cli._remote_cameras(video, "desk", root, 150)
    assert cli._remote_cameras(video, "desk", root, 150) is None
    assert calls == ["desk", "desk"]


def test_remote_cameras_get_the_preset_frame_cap(
    tmp_path: Path, _isolated: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[int] = []

    def fake_remote(video: Path, name: str, root: Path, frame_cap: int) -> None:
        seen.append(frame_cap)  # None: go on (the fakes then select the frames here)

    monkeypatch.setattr(cli, "REMOTE_CAMERAS", True)
    monkeypatch.setattr(cli, "_remote_cameras", fake_remote)
    assert cli.main(["commit", str(_video(tmp_path)), "--name", "desk", "--preset", "fast"]) == 3
    assert seen == [120]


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


# --- SIGTERM and SIGHUP stop Modal apps like Ctrl-C (docs/tasks.md, Risks: Modal capacity) ----


@pytest.mark.skipif(not hasattr(cli.signal, "SIGHUP"), reason="POSIX signals")
@pytest.mark.parametrize("name", ["SIGTERM", "SIGHUP"])
def test_a_termination_signal_unwinds_like_ctrl_c(name: str) -> None:
    sig = getattr(cli.signal, name)
    before = cli.signal.getsignal(sig)
    unwound = []

    class FakeAppRun:  # stands for `modal_app.app.run()`, which stops the app on exit
        def __enter__(self) -> None:
            return None

        def __exit__(self, *exc: object) -> None:
            unwound.append(exc[0])

    with pytest.raises(KeyboardInterrupt), cli._terminate_as_interrupt(True), FakeAppRun():
        os.kill(os.getpid(), sig)
    assert unwound == [KeyboardInterrupt]
    assert cli.signal.getsignal(sig) == before


def test_other_commands_keep_the_default_signal_handlers() -> None:
    before = cli.signal.getsignal(cli.signal.SIGTERM)
    with cli._terminate_as_interrupt(False):
        assert cli.signal.getsignal(cli.signal.SIGTERM) == before


@pytest.mark.parametrize("argv", [["commit", "clip.mov", "--name", "desk"], ["diff", "a", "b"]])
def test_an_interrupted_paid_command_exits_130_with_advice(
    argv: list[str], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def interrupted(args: object) -> int:
        raise KeyboardInterrupt

    monkeypatch.setattr(cli, "_dispatch", interrupted)
    assert cli.main(argv) == cli.EXIT_INTERRUPTED == 130
    assert "run the same command again" in capsys.readouterr().err


def test_an_interrupt_of_a_read_only_command_is_not_swallowed(monkeypatch: pytest.MonkeyPatch) -> None:
    def interrupted(args: object) -> int:
        raise KeyboardInterrupt

    monkeypatch.setattr(cli, "_dispatch", interrupted)
    with pytest.raises(KeyboardInterrupt):
        cli.main(["log"])
