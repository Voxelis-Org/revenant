"""Orchestration tests with Fake_Tools only (Requirements 1, 2, 9.1, 9.3-9.5, 10.6, 11, 13.11, 14.6-14.10, 15).

Approval is never put into the environment of a test that uses a real tool. Where a passed
gate is needed, it reaches `run_commit` through its `env` argument, with Fake_Tools only.
"""

from __future__ import annotations

import dataclasses
import json
import os
import re
import secrets
import tempfile
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from unittest import mock

import pytest
from hypothesis import HealthCheck, assume, given, settings
from hypothesis import strategies as st
from PIL import Image

import pipeline.run as run_module
from pipeline.colmap_io import ColmapModel
from pipeline.colmap_run import ADVICE_UPWARD
from pipeline.errors import ToolFailure
from pipeline.fsutil import sha256_file
from pipeline.paths import RUN_ID, RunPaths, run_paths
from pipeline.run import RunOutcome, RunRequest, run_commit
from pipeline.settings import CheckSettings, Settings, settings_dict
from pipeline.splat_ply import parse_header
from pipeline.tools import Tools
from tests.fakes import (
    FakeColmap,
    FakeDecoder,
    FakeModal,
    FakeProbe,
    InProcessChildRunner,
    probe_json,
    synthetic_model,
)

SPEND_VAR = "REVENANT_APPROVED_SPEND"
COMMIT = "desk-fake"


def mapper_models(options: dict[str, str]) -> list[ColmapModel]:
    """The fake global_mapper places every frame in `image_path` in one Group."""
    folder = Path(options["image_path"])
    names = sorted(p.name for p in folder.iterdir())
    with Image.open(folder / names[0]) as first:
        width, height = first.size
    return [synthetic_model(names, width, height, n_points=40)]


class CountingFactory:
    """A modal_factory that counts its calls and returns `modal` (None by default)."""

    def __init__(self, modal: object | None = None) -> None:
        self.modal = modal
        self.calls = 0

    def __call__(self) -> object | None:
        self.calls += 1
        return self.modal


def fake_tools(factory: Callable[[], object], child_runner: object | None = None) -> Tools:
    return Tools(
        ffprobe=FakeProbe(probe_json(width=160, height=120, duration="10.0")),
        decoder=FakeDecoder(n_frames=60),
        colmap=FakeColmap(models={"global_mapper": mapper_models}),
        modal_factory=factory,  # type: ignore[arg-type]
        child_runner=child_runner or InProcessChildRunner(),  # type: ignore[arg-type]
    )


def make_video(folder: Path) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    video = folder / "clip.mov"
    video.write_bytes(b"not really a video; the fakes never read it")
    return video


def commit(
    video: Path,
    outputs: Path,
    tools: Tools,
    env: dict[str, str] | os._Environ,
    until: str | None = None,
    settings: Settings | None = None,
) -> RunOutcome:
    req = RunRequest(video=video, video_arg=str(video), commit_name=COMMIT, until=until)  # type: ignore[arg-type]
    return run_commit(req, outputs_root=outputs, tools=tools, settings=settings or Settings(), env=env)


def snapshot(paths: RunPaths) -> dict[str, str]:
    """Relative path to SHA-256 of the Scene_Folder and the frames and cameras Step_Reports."""
    files = [p for p in paths.scene.rglob("*") if p.is_file()]
    files += [paths.step_report("frames"), paths.step_report("cameras")]
    return {str(p.relative_to(paths.root)): sha256_file(p) for p in files if p.is_file()}


def remote_reports(paths: RunPaths) -> list[Path]:
    return [paths.step_report(s) for s in ("train", "clean", "check") if paths.step_report(s).exists()]


def test_failed_gate_makes_no_modal_call_and_changes_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    video, outputs = make_video(tmp_path / "in"), tmp_path / "outputs"
    paths = run_paths(outputs, COMMIT)
    factory = CountingFactory()
    at_gate: list[dict[str, str]] = []
    real_approved = run_module.approved

    def approved_with_snapshot(env: object) -> bool:
        at_gate.append(snapshot(paths))
        return real_approved(env)  # type: ignore[arg-type]

    monkeypatch.setattr(run_module, "approved", approved_with_snapshot)
    out = commit(video, outputs, fake_tools(factory), env={})

    assert out.exit_code == 3
    assert factory.calls == 0
    text = "\n".join(out.stdout)
    assert "ready to train" in text
    assert str(paths.scene.absolute()) in text
    assert f"{SPEND_VAR}=1 uv run revenant commit {video} --name {COMMIT}" in text
    assert len(at_gate) == 1  # the gate is checked once
    assert at_gate[0] and snapshot(paths) == at_gate[0]
    assert remote_reports(paths) == []
    report = json.loads(paths.report.read_text())
    assert report["status"] == "ready_to_train"
    assert report["simulated"] is True
    assert report["steps"]["train"] == {"ran": False, "reused": False, "seconds": None}
    assert report["trained_gaussians"] is None


def test_reused_frames_with_another_frame_cap_are_flagged(tmp_path: Path) -> None:
    from pipeline.settings import preset_settings

    video, outputs = make_video(tmp_path / "in"), tmp_path / "outputs"
    assert commit(video, outputs, fake_tools(CountingFactory()), env={}, until="cameras").exit_code == 0
    out = commit(video, outputs, fake_tools(CountingFactory()), env={}, settings=preset_settings("quality"))
    assert out.exit_code == 3
    note = [line for line in out.stdout if "reused from an earlier run with frame cap 150" in line]
    assert note and "asks 200" in note[0]
    same = commit(video, outputs, fake_tools(CountingFactory()), env={})
    assert not any("frame cap" in line for line in same.stdout)


def test_reused_cameras_and_until_cameras_make_no_modal_call(tmp_path: Path) -> None:
    video, outputs = make_video(tmp_path / "in"), tmp_path / "outputs"
    paths = run_paths(outputs, COMMIT)
    factory = CountingFactory()

    first = commit(video, outputs, fake_tools(factory), env={}, until="cameras")
    assert first.exit_code == 0
    assert str(paths.scene.absolute()) in "\n".join(first.stdout)
    assert json.loads(paths.report.read_text())["status"] == "cameras_done"
    assert ADVICE_UPWARD in " ".join(first.stdout)
    assert "The clip is 10 s long" in " ".join(first.stdout)  # the fake clip is 10 s (T20)
    assert factory.calls == 0
    before = snapshot(paths)
    assert "reports/cameras.json" in before and any(k.startswith("scene/images/") for k in before)

    tools = fake_tools(factory)
    out = commit(video, outputs, tools, env={})
    assert out.exit_code == 3
    assert factory.calls == 0
    assert tools.decoder.calls == [] and tools.colmap.calls == []  # type: ignore[attr-defined]
    assert snapshot(paths) == before
    assert remote_reports(paths) == []
    report = json.loads(paths.report.read_text())
    assert report["status"] == "ready_to_train"
    assert report["capture_warning"].startswith("The clip is 10 s long") and report["capture_warning"].endswith(
        ADVICE_UPWARD
    )
    assert ADVICE_UPWARD in " ".join(out.stdout)  # reused frames and cameras keep both warnings
    assert report["steps"]["frames"] == {"ran": False, "reused": True, "seconds": None}
    assert report["steps"]["cameras"] == {"ran": False, "reused": True, "seconds": None}
    assert report["selected_frames"] == 60 and report["kept_images"] == 60  # 10 s at 15 windows a second, 60 decoded
    assert str(paths.scene.absolute()) in "\n".join(out.stdout)


_env_values = st.text(alphabet=st.characters(blacklist_categories=("Cs",), blacklist_characters="\x00"))


# Feature: commit-pipeline, Property 20: The run leaves the spend variable as it found it
def test_run_leaves_the_spend_variable_as_it_found_it() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        video, outputs = make_video(Path(tmp) / "in"), Path(tmp) / "outputs"
        with pytest.MonkeyPatch.context() as mp:
            mp.delenv(SPEND_VAR, raising=False)
            assert commit(video, outputs, fake_tools(CountingFactory()), env={}, until="cameras").exit_code == 0

        @given(
            start=st.one_of(st.none(), st.just("1"), st.just(""), _env_values), until=st.sampled_from([None, "cameras"])
        )
        def check(start: str | None, until: str | None) -> None:
            with pytest.MonkeyPatch.context() as mp:
                if start is None:
                    mp.delenv(SPEND_VAR, raising=False)
                else:
                    mp.setenv(SPEND_VAR, start)
                factory = CountingFactory()
                out = commit(video, outputs, fake_tools(factory), env=os.environ, until=until)
                assert os.environ.get(SPEND_VAR) == start
                assert (SPEND_VAR in os.environ) == (start is not None)
                if until == "cameras":
                    assert out.exit_code == 0 and factory.calls == 0
                elif start != "1":
                    assert out.exit_code == 3 and factory.calls == 0
                else:
                    assert out.exit_code == 1  # the counting stub is no Modal tool
            assert SPEND_VAR not in os.environ

        check()


def small_check_runner() -> InProcessChildRunner:
    """Clean and check in-process, with the 50,000-Gaussian minimum lowered for the tiny fake splat."""
    return InProcessChildRunner(settings=Settings(check=CheckSettings(min_gaussians=100)))


def test_no_secret_from_the_environment_reaches_any_report(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    secret = "sk-test-" + secrets.token_hex(16)  # built at runtime; never written to a file
    monkeypatch.setenv("MODAL_TOKEN_SECRET", secret)
    video, outputs = make_video(tmp_path / "in"), tmp_path / "outputs"
    paths = run_paths(outputs, COMMIT)
    modal = FakeModal()
    factory = CountingFactory(modal)

    out = commit(video, outputs, fake_tools(factory, small_check_runner()), env={SPEND_VAR: "1"})

    assert SPEND_VAR not in os.environ
    assert out.exit_code == 0, out.stderr
    assert factory.calls == 1
    assert modal.methods == ["upload_scene", "train", "download_splat"]
    report = json.loads(paths.report.read_text())
    assert report["status"] == "completed"
    assert report["simulated"] is True
    assert report["artifact"]["kind"] == "gaussian_ply"
    assert report["artifact"]["path"] == "splat/clean.ply"
    assert report["artifact"]["sha256"] == sha256_file(paths.clean)
    assert report["cleaned_gaussians"] == report["artifact"]["gaussians"] == 216
    assert report["outside_capture_gaussians"] == 0
    assert out.stdout[:2] == (f"clean splat: {paths.clean.absolute()}", "gaussians: 216")
    assert report["run_id"] in report["run_ids"]
    assert all(report["steps"][s]["ran"] for s in ("frames", "cameras", "train", "clean", "check"))

    files = [paths.report, *paths.reports.glob("*.json")]
    assert len(files) == 6
    for path in files:
        data = path.read_bytes()
        assert secret.encode() not in data, path.name
        assert json.loads(data)["simulated"] is True


# --- Helpers for the tasks 18.4-19.5 tests ------------------------------------------------------


def tree(root: Path, *, skip: Path | None = None) -> dict[str, str]:
    """Relative path to SHA-256 (files) or "dir" (folders) under `root`, without `skip`."""
    out: dict[str, str] = {}
    if not root.exists():
        return out
    for p in sorted(root.rglob("*")):
        if skip is not None and (p == skip or p.is_relative_to(skip)):
            continue
        out[str(p.relative_to(root))] = sha256_file(p) if p.is_file() else "dir"
    return out


def full_tools(modal: FakeModal | None = None, child_runner: object | None = None) -> tuple[Tools, CountingFactory]:
    factory = CountingFactory(modal if modal is not None else FakeModal())
    return fake_tools(factory, child_runner or small_check_runner()), factory


def read_json(path: Path) -> dict:
    return json.loads(path.read_text())


APPROVED = {SPEND_VAR: "1"}

# --- Property 2 (task 18.4) -------------------------------------------------------------------

_component = st.text(
    # Assigned characters only: APFS refuses unassigned code points in file names.
    alphabet=st.characters(
        max_codepoint=0x2FFF, blacklist_categories=("Cs", "Cn", "Co", "Cc"), blacklist_characters="/"
    ),
    max_size=10,
).map(lambda s: "v" + s)
_folder = st.lists(st.one_of(_component, st.just(".."), st.just(".")), min_size=0, max_size=3)


# Feature: commit-pipeline, Property 2: Every write stays in the Run_Folder and ignores the video's name
@settings(max_examples=25, suppress_health_check=[HealthCheck.too_slow])
@given(
    folder=_folder,
    name=_component,
    commit_name=st.from_regex(r"[a-z0-9][a-z0-9_-]{0,15}", fullmatch=True),
    remote=st.booleans(),
)
def test_every_write_stays_in_the_run_folder(folder: list[str], name: str, commit_name: str, remote: bool) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        base = root / "in" / "deep" / "deeper" / "deepest"
        base.mkdir(parents=True)
        video_dir = base.joinpath(*folder)
        video_dir.mkdir(parents=True, exist_ok=True)
        video = video_dir / name
        # A path with `..` can put the generated filename on top of a directory the fixture just made.
        assume(not video.exists())
        video.write_bytes(b"fake video bytes")
        outputs = root / "outputs"
        outputs.mkdir()
        run_folder = outputs / commit_name
        before = tree(root)

        tools, _ = full_tools()
        req = RunRequest(video=video, video_arg=str(video), commit_name=commit_name, until=None)
        out = run_commit(req, outputs_root=outputs, tools=tools, settings=Settings(), env=APPROVED if remote else {})
        assert out.exit_code == (0 if remote else 3), out.stderr

        assert tree(root, skip=run_folder) == before
        taken = {part for part in (*folder, name) if part not in ("..", ".")}
        for p in run_folder.rglob("*"):
            parts = set(p.relative_to(run_folder).parts)
            assert not parts & taken, p
        assert read_json(run_folder / "report.json")["video_name"] == name


# --- Property 21 (task 18.5) ------------------------------------------------------------------

_hex6 = st.text(alphabet="0123456789abcdef", min_size=6, max_size=6)
_tokens = st.one_of(_hex6, st.text(max_size=8))


# Feature: commit-pipeline, Property 21: Run ids are well formed and new
@given(
    stamp=st.datetimes(min_value=datetime(2000, 1, 1), max_value=datetime(2099, 12, 31), timezones=st.just(UTC)),
    taken_tokens=st.lists(_hex6, max_size=6),
    other_ids=st.lists(st.text(max_size=30), max_size=4),
    first=_tokens,
    later=st.lists(_tokens, max_size=6),
    data=st.data(),
)
def test_run_ids_are_well_formed_and_new(
    stamp: datetime,
    taken_tokens: list[str],
    other_ids: list[str],
    first: str,
    later: list[str],
    data: st.DataObject,
) -> None:
    prefix = stamp.strftime("%Y%m%d-%H%M%S")
    existing = {f"{prefix}-{t}" for t in taken_tokens} | set(other_ids)
    if data.draw(st.booleans(), label="first collides") and taken_tokens:
        first = taken_tokens[0]
    queue = list(later) + [t for t in taken_tokens]  # collisions are drawn again later
    fresh = iter(f"{i:06x}" for i in range(16**6))

    def token_hex(nbytes: int) -> str:
        assert nbytes == 3
        return queue.pop(0) if queue else next(t for t in fresh if f"{prefix}-{t}" not in existing)

    with mock.patch.object(run_module.secrets, "token_hex", token_hex):
        run_id = run_module.new_run_id(existing, stamp, first)
    assert RUN_ID.fullmatch(run_id)
    assert run_id not in existing
    assert run_id.startswith(prefix + "-") and re.fullmatch(r"[0-9a-f]{6}", run_id[len(prefix) + 1 :])
    if re.fullmatch(r"[0-9a-f]{6}", first) and f"{prefix}-{first}" not in existing:
        assert run_id == f"{prefix}-{first}"


def test_run_id_uses_utc() -> None:
    from datetime import timedelta, timezone

    local = datetime(2026, 11, 20, 1, 2, 3, tzinfo=timezone(timedelta(hours=5)))
    assert run_module.new_run_id(set(), local, "abc123") == "20261119-200203-abc123"


# --- Reruns and statuses (task 18.6) ------------------------------------------------------------

LOCAL = ("frames", "match", "colmap", "scene")


def local_tree(paths: RunPaths) -> dict[str, str]:
    out = {}
    for name in LOCAL:
        out.update({f"{name}/{k}": v for k, v in tree(paths.root / name).items()})
    for step in ("frames", "cameras"):
        if paths.step_report(step).exists():
            out[f"reports/{step}.json"] = sha256_file(paths.step_report(step))
    return out


def test_reuse_leaves_the_local_steps_unchanged(tmp_path: Path) -> None:
    video, outputs = make_video(tmp_path / "in"), tmp_path / "outputs"
    paths = run_paths(outputs, COMMIT)
    assert commit(video, outputs, fake_tools(CountingFactory()), env={}, until="cameras").exit_code == 0
    before = local_tree(paths)
    tools = fake_tools(CountingFactory())
    out = commit(video, outputs, tools, env={}, until="cameras")
    assert out.exit_code == 0
    assert local_tree(paths) == before
    assert tools.ffprobe.calls == tools.decoder.calls == tools.colmap.calls == []  # type: ignore[attr-defined]
    report = read_json(paths.report)
    assert report["status"] == "cameras_done"
    for step in ("frames", "cameras"):
        assert report["steps"][step] == {"ran": False, "reused": True, "seconds": None}
    assert report["decoded_frames"] == 60 and report["placed_images"] == 60


def test_redo_replaces_every_file_of_the_earlier_local_steps(tmp_path: Path) -> None:
    video, outputs = make_video(tmp_path / "in"), tmp_path / "outputs"
    paths = run_paths(outputs, COMMIT)
    broken = fake_tools(CountingFactory())
    broken.colmap.script.update(global_mapper=1, mapper=1)  # type: ignore[attr-defined]
    first = commit(video, outputs, broken, env={}, until="cameras")
    assert first.exit_code == 1
    for name in LOCAL:
        (paths.root / name).mkdir(parents=True, exist_ok=True)
        (paths.root / name / "stale-from-earlier.bin").write_bytes(b"old")
    out = commit(video, outputs, fake_tools(CountingFactory()), env={}, until="cameras")
    assert out.exit_code == 0, out.stderr
    for name in LOCAL:
        assert not list((paths.root / name).rglob("stale-from-earlier.bin")), name
    assert read_json(paths.step_report("cameras"))["status"] == "success"
    report = read_json(paths.report)
    assert report["steps"]["frames"]["ran"] is True and report["steps"]["frames"]["reused"] is False


@pytest.mark.parametrize("kind", ["other_sha", "no_sha"])
def test_refusal_changes_nothing_and_writes_no_report(tmp_path: Path, kind: str) -> None:
    video, outputs = make_video(tmp_path / "in"), tmp_path / "outputs"
    paths = run_paths(outputs, COMMIT)
    paths.frames.mkdir(parents=True)
    (paths.frames / "000001.jpg").write_bytes(b"someone else's frame")
    if kind == "other_sha":
        paths.reports.mkdir()
        paths.step_report("frames").write_text(json.dumps({"video_sha256": "e" * 64}))
        paths.report.write_text(json.dumps({"video_sha256": "e" * 64, "status": "cameras_done"}))
    before = tree(paths.root)
    tools = fake_tools(CountingFactory())
    out = commit(video, outputs, tools, env={})
    assert out.exit_code == 2
    assert out.stdout == ()
    assert out.stderr == (f"outputs/{COMMIT} belongs to a different video; choose a new --name",)
    assert tree(paths.root) == before
    assert tools.ffprobe.calls == []  # type: ignore[attr-defined]


def test_no_report_on_a_bad_name_or_unreadable_video(tmp_path: Path) -> None:
    video, outputs = make_video(tmp_path / "in"), tmp_path / "outputs"
    req = RunRequest(video=video, video_arg=str(video), commit_name="Bad Name", until=None)
    out = run_commit(req, outputs_root=outputs, tools=fake_tools(CountingFactory()), settings=Settings(), env={})
    assert out.exit_code == 2 and not outputs.exists()
    missing = tmp_path / "missing.mov"
    req = RunRequest(video=missing, video_arg="missing.mov", commit_name=COMMIT, until=None)
    out = run_commit(req, outputs_root=outputs, tools=fake_tools(CountingFactory()), settings=Settings(), env={})
    assert out.exit_code == 2 and out.stderr == ("cannot read video: missing.mov",)
    assert not outputs.exists()


def test_finished_steps_stay_unchanged_when_a_later_step_fails(tmp_path: Path) -> None:
    video, outputs = make_video(tmp_path / "in"), tmp_path / "outputs"
    paths = run_paths(outputs, COMMIT)
    at_cameras: list[dict[str, str]] = []

    def snapshot_frames(options: dict[str, str], log_path: Path) -> int:
        at_cameras.append(
            {**tree(paths.frames), **tree(paths.match), "frames.json": sha256_file(paths.step_report("frames"))}
        )
        return 0

    tools = fake_tools(CountingFactory())
    tools.colmap.script.update(feature_extractor=snapshot_frames, sequential_matcher=4)  # type: ignore[attr-defined]
    out = commit(video, outputs, tools, env={})
    assert out.exit_code == 1
    after = {**tree(paths.frames), **tree(paths.match), "frames.json": sha256_file(paths.step_report("frames"))}
    assert at_cameras == [after]
    assert read_json(paths.step_report("frames"))["status"] == "success"
    assert read_json(paths.step_report("cameras"))["status"] == "failed"


def test_train_failure_leaves_the_local_steps_unchanged(tmp_path: Path) -> None:
    video, outputs = make_video(tmp_path / "in"), tmp_path / "outputs"
    paths = run_paths(outputs, COMMIT)
    assert commit(video, outputs, fake_tools(CountingFactory()), env={}, until="cameras").exit_code == 0
    before = local_tree(paths)
    tools, _ = full_tools(FakeModal(fail="train"))
    out = commit(video, outputs, tools, env=APPROVED)
    assert out.exit_code == 1
    assert local_tree(paths) == before
    assert read_json(paths.step_report("train"))["status"] == "failed"
    assert not paths.step_report("clean").exists()


def test_probe_failure_writes_no_frame_and_null_counts(tmp_path: Path) -> None:
    video, outputs = make_video(tmp_path / "in"), tmp_path / "outputs"
    paths = run_paths(outputs, COMMIT)
    tools = fake_tools(CountingFactory())
    tools = dataclasses.replace(tools, ffprobe=FakeProbe(ToolFailure("exit", "ffprobe", 1, 0.1)))
    out = commit(video, outputs, tools, env=APPROVED)
    assert out.exit_code == 1
    assert out.stderr[0] == "probe: ffprobe could not read the file (ffprobe exited with code 1)"
    assert out.stderr[1].startswith("advice: ")
    assert not paths.frames.exists() or not any(paths.frames.iterdir())
    assert not paths.match.exists() or not any(paths.match.iterdir())
    assert tools.decoder.calls == []  # type: ignore[attr-defined]
    report = read_json(paths.report)
    assert report["status"] == "failed"
    assert report["failure"] == {
        "stage": "probe",
        "description": "ffprobe could not read the file (ffprobe exited with code 1)",
    }
    for key in (
        "duration_s",
        "decoded_frames",
        "selected_frames",
        "placed_images",
        "kept_images",
        "trained_gaussians",
        "cleaned_gaussians",
        "artifact",
        "run_id",
    ):
        assert report[key] is None, key
    assert report["steps"]["frames"]["ran"] is True and report["steps"]["frames"]["seconds"] >= 0
    for step in ("cameras", "train", "clean", "check"):
        assert report["steps"][step] == {"ran": False, "reused": False, "seconds": None}
    assert read_json(paths.step_report("frames"))["status"] == "failed"


def test_each_status(tmp_path: Path) -> None:
    video, outputs = make_video(tmp_path / "in"), tmp_path / "outputs"
    paths = run_paths(outputs, COMMIT)
    assert commit(video, outputs, fake_tools(CountingFactory()), env={}, until="cameras").exit_code == 0
    assert read_json(paths.report)["status"] == "cameras_done"
    assert read_json(paths.report)["failure"] is None
    assert commit(video, outputs, fake_tools(CountingFactory()), env={}).exit_code == 3
    assert read_json(paths.report)["status"] == "ready_to_train"
    tools, _ = full_tools()
    assert commit(video, outputs, tools, env=APPROVED).exit_code == 0
    report = read_json(paths.report)
    assert report["status"] == "completed" and report["failure"] is None and report["finished_at"]
    tools, _ = full_tools(FakeModal(fail="upload_scene"))
    out = commit(video, outputs, tools, env=APPROVED)
    assert out.exit_code == 1
    report = read_json(paths.report)
    assert report["status"] == "failed"
    assert report["failure"]["stage"] == "train"
    assert report["failure"]["description"].endswith("failed: fake Modal failure in upload_scene")
    assert len(report["run_ids"]) == 2 and report["run_id"] == report["run_ids"][-1]


def test_a_non_stage_error_fails_the_run_with_its_type(tmp_path: Path) -> None:
    video, outputs = make_video(tmp_path / "in"), tmp_path / "outputs"
    paths = run_paths(outputs, COMMIT)

    def boom(options: dict[str, str], log_path: Path) -> int:
        raise KeyError("boom")

    tools = fake_tools(CountingFactory())
    tools.colmap.script["sequential_matcher"] = boom  # type: ignore[attr-defined]
    out = commit(video, outputs, tools, env={})
    assert out.exit_code == 1
    assert out.stderr == ("cameras: KeyError: 'boom'", f"report: {paths.report.absolute()}")
    report = read_json(paths.report)
    assert report["status"] == "failed"
    assert report["failure"] == {"stage": "cameras", "description": "KeyError: 'boom'"}
    cameras = read_json(paths.step_report("cameras"))
    assert cameras["status"] == "failed" and cameras["error"]["type"] == "KeyError"


# --- Property 36 (task 19.4) ------------------------------------------------------------------


class RealProbe(FakeProbe):
    simulated = False


class RealDecoder(FakeDecoder):
    simulated = False


class RealColmap(FakeColmap):
    simulated = False


class RealModal(FakeModal):
    simulated = False


class RealChildRunner(InProcessChildRunner):
    simulated = False


def _tools_for(fake: dict[str, bool]) -> tuple[Tools, CountingFactory]:
    probe = (FakeProbe if fake["ffprobe"] else RealProbe)(probe_json(width=160, height=120, duration="10.0"))
    decoder = (FakeDecoder if fake["decoder"] else RealDecoder)(n_frames=60)
    colmap = (FakeColmap if fake["colmap"] else RealColmap)(models={"global_mapper": mapper_models})
    factory = CountingFactory((FakeModal if fake["modal"] else RealModal)())
    child = (InProcessChildRunner if fake["child"] else RealChildRunner)(
        settings=Settings(check=CheckSettings(min_gaussians=100))
    )
    return Tools(ffprobe=probe, decoder=decoder, colmap=colmap, modal_factory=factory, child_runner=child), factory  # type: ignore[arg-type]


_TOOLS = ("ffprobe", "decoder", "colmap", "modal", "child")
_STEP_TOOLS = {"frames": ("ffprobe", "decoder"), "cameras": ("colmap",), "train": ("modal",)}
_STEP_TOOLS |= {"clean": ("child",), "check": ("child",)}
_flags = st.fixed_dictionaries({name: st.booleans() for name in _TOOLS})


def _expected_per_step(fake: dict[str, bool], steps: list[str], start: bool) -> dict[str, bool]:
    """`simulated` of each Step_Report as the run writes it: true once a fake took part."""
    out, sim = {}, start
    for step in steps:
        sim = sim or any(fake[t] for t in _STEP_TOOLS[step])
        out[step] = sim
    return out


# Feature: commit-pipeline, Property 36: `simulated` is true exactly when a fake or a simulated report took part
@settings(max_examples=20, suppress_health_check=[HealthCheck.too_slow])
@given(first=st.none() | _flags, second=_flags, remote=st.booleans())
def test_simulated_is_true_exactly_when_a_fake_took_part(
    first: dict[str, bool] | None, second: dict[str, bool], remote: bool
) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        video, outputs = make_video(Path(tmp) / "in"), Path(tmp) / "outputs"
        paths = run_paths(outputs, COMMIT)
        reused = False
        if first is not None:  # an earlier run whose local Step_Reports are reused
            tools, _ = _tools_for(first)
            assert commit(video, outputs, tools, env={}, until="cameras").exit_code == 0
            reused = any(read_json(paths.step_report(s))["simulated"] for s in ("frames", "cameras"))
            assert reused == any(first[t] for t in ("ffprobe", "decoder", "colmap"))
        before = {s: paths.step_report(s).read_bytes() for s in ("frames", "cameras") if paths.step_report(s).exists()}

        tools, _ = _tools_for(second)
        out = commit(video, outputs, tools, env=APPROVED if remote else {})
        assert out.exit_code == (0 if remote else 3), out.stderr

        steps = [] if first is not None else ["frames", "cameras"]
        if remote:
            steps += ["train", "clean", "check"]
        called = [t for s in steps for t in _STEP_TOOLS[s]]
        expected = reused or any(second[t] for t in called)
        assert read_json(paths.report)["simulated"] is expected
        per_step = _expected_per_step(second, steps, reused)
        for step in steps:
            assert read_json(paths.step_report(step))["simulated"] is per_step[step], step
        if not expected:
            assert all(read_json(p)["simulated"] is False for p in paths.reports.glob("*.json"))
        if first is not None:  # reused Step_Reports are left as they were
            assert {s: paths.step_report(s).read_bytes() for s in before} == before


# --- The remote half (task 19.5) ----------------------------------------------------------------


class OrderLog:
    """Records the order in which the steps' tools are first used."""

    def __init__(self) -> None:
        self.events: list[str] = []

    def add(self, name: str) -> None:
        if not self.events or self.events[-1] != name:
            self.events.append(name)


def test_the_five_steps_run_in_order_and_upload_comes_before_one_train_call(tmp_path: Path) -> None:
    video, outputs = make_video(tmp_path / "in"), tmp_path / "outputs"
    paths = run_paths(outputs, COMMIT)
    log = OrderLog()
    modal = FakeModal()
    tools, factory = full_tools(modal)

    class LoggedDecoder(FakeDecoder):
        def decode(self, *a, **kw):  # type: ignore[no-untyped-def]
            log.add("frames")
            return super().decode(*a, **kw)

    class LoggedColmap(FakeColmap):
        def run(self, *a, **kw):  # type: ignore[no-untyped-def]
            log.add("cameras")
            return super().run(*a, **kw)

    class LoggedModal(FakeModal):
        def upload_scene(self, *a, **kw):  # type: ignore[no-untyped-def]
            log.add("train")
            return super().upload_scene(*a, **kw)

    class LoggedChild(InProcessChildRunner):
        def run(self, step, run_root, simulated):  # type: ignore[no-untyped-def]
            calls_before = len(modal_obj.calls)
            log.add(step)
            code = super().run(step, run_root, simulated)
            assert len(modal_obj.calls) == calls_before  # no Modal call during clean or check
            return code

    modal_obj = LoggedModal()
    tools = dataclasses.replace(
        tools,
        decoder=LoggedDecoder(n_frames=60),
        colmap=LoggedColmap(models={"global_mapper": mapper_models}),
        modal_factory=CountingFactory(modal_obj),
        child_runner=LoggedChild(settings=Settings(check=CheckSettings(min_gaussians=100))),
    )
    out = commit(video, outputs, tools, env=APPROVED)
    assert out.exit_code == 0, out.stderr
    assert log.events == ["frames", "cameras", "train", "clean", "check"]
    run_id = read_json(paths.report)["run_id"]
    assert modal_obj.calls == [
        ("upload_scene", (paths.scene, COMMIT, run_id)),
        ("train", (COMMIT, run_id, settings_dict(Settings().train))),
        ("download_splat", (COMMIT, run_id)),
    ]
    assert factory.calls == 0  # the unused default factory
    train = read_json(paths.step_report("train"))
    assert train["status"] == "success"
    assert train["settings"] == settings_dict(Settings().train)
    assert train["counts"]["run_id"] == run_id
    assert train["counts"]["sha256"] == train["counts"]["downloaded_sha256"] == sha256_file(paths.trained)


def test_train_failure_leaves_no_trained_ply_and_the_scene_unchanged(tmp_path: Path) -> None:
    video, outputs = make_video(tmp_path / "in"), tmp_path / "outputs"
    paths = run_paths(outputs, COMMIT)
    assert commit(video, outputs, fake_tools(CountingFactory()), env={}, until="cameras").exit_code == 0
    paths.splat.mkdir(parents=True, exist_ok=True)
    paths.trained.write_bytes(b"stale trained.ply of an earlier run")
    paths.clean.write_bytes(b"stale clean.ply")
    scene_before = tree(paths.scene)
    modal = FakeModal(fail="train")
    tools, _ = full_tools(modal)
    out = commit(video, outputs, tools, env=APPROVED)
    assert out.exit_code == 1
    run_id = read_json(paths.report)["run_id"]
    assert out.stderr[0] == f"train: training run {run_id} failed: fake Modal failure in train"
    assert not paths.trained.exists() and not paths.clean.exists()
    assert tree(paths.scene) == scene_before
    assert modal.methods == ["upload_scene", "train"]
    assert tools.child_runner.calls == []  # type: ignore[attr-defined]
    train = read_json(paths.step_report("train"))
    assert train["status"] == "failed" and train["error"]["stage"] == "train"


def test_a_wrong_hash_deletes_the_download(tmp_path: Path) -> None:
    video, outputs = make_video(tmp_path / "in"), tmp_path / "outputs"
    paths = run_paths(outputs, COMMIT)
    tools, _ = full_tools(FakeModal(wrong_sha=True, chunk_bytes=1000))
    out = commit(video, outputs, tools, env=APPROVED)
    assert out.exit_code == 1
    run_id = read_json(paths.report)["run_id"]
    assert out.stderr[0] == f"train: the download of run {run_id} did not match"
    assert out.stderr[1] == "advice: run the same command again"
    assert not paths.trained.exists()
    assert not paths.splat.exists() or list(paths.splat.iterdir()) == []  # no temp file left
    train = read_json(paths.step_report("train"))
    assert train["counts"]["downloaded_sha256"] != train["counts"]["sha256"]
    assert tools.child_runner.calls == []  # type: ignore[attr-defined]


def test_a_rejected_result_writes_no_artifact(tmp_path: Path) -> None:
    video, outputs = make_video(tmp_path / "in"), tmp_path / "outputs"
    paths = run_paths(outputs, COMMIT)
    tools, _ = full_tools(child_runner=InProcessChildRunner())  # default minimum of 50,000 Gaussians
    out = commit(video, outputs, tools, env=APPROVED)
    assert out.exit_code == 1
    report = read_json(paths.report)
    assert report["status"] == "failed"
    assert report["failure"]["stage"] == "check"
    assert "the result has 216 Gaussians; the minimum is 50000" in report["failure"]["description"]
    assert report["artifact"] is None
    assert report["cleaned_gaussians"] == 216  # clean ran and its count is kept


def test_the_artifact_record(tmp_path: Path) -> None:
    video, outputs = make_video(tmp_path / "in"), tmp_path / "outputs"
    paths = run_paths(outputs, COMMIT)
    tools, _ = full_tools()
    assert commit(video, outputs, tools, env=APPROVED).exit_code == 0
    artifact = read_json(paths.report)["artifact"]
    assert artifact == {
        "path": "splat/clean.ply",
        "sha256": sha256_file(paths.clean),
        "size_bytes": paths.clean.stat().st_size,
        "gaussians": parse_header(paths.clean).elements[0][1],
        "sh_degree": 3,
        "kind": "gaussian_ply",
    }


class ExitingChildRunner:
    simulated = True

    def __init__(self, code: int) -> None:
        self.code = code

    def run(self, step: str, run_root: Path, simulated: bool) -> int:
        return self.code


@pytest.mark.parametrize(("code", "how"), [(70, "exited with code 70"), (-9, "was killed by signal 9")])
def test_a_crashed_child_gets_a_failed_step_report(tmp_path: Path, code: int, how: str) -> None:
    video, outputs = make_video(tmp_path / "in"), tmp_path / "outputs"
    paths = run_paths(outputs, COMMIT)
    tools, _ = full_tools(child_runner=ExitingChildRunner(code))
    out = commit(video, outputs, tools, env=APPROVED)
    assert out.exit_code == 1
    clean = read_json(paths.step_report("clean"))
    assert clean["status"] == "failed"
    assert clean["counts"]["exit_code"] == code
    assert clean["error"]["description"] == f"the clean child process {how}"
    assert read_json(paths.report)["failure"]["stage"] == "clean"
    assert not paths.step_report("check").exists()


def test_short_clip_warning() -> None:
    from pipeline.run import short_clip_warning

    assert short_clip_warning(9.0, 15.0).startswith("The clip is 9 s long; under 15 s")
    assert short_clip_warning(15.0, 15.0) is None and short_clip_warning(None, 15.0) is None


# --- resuming a training that finished on Modal (docs/tasks.md, Risks: Modal capacity) --------


class ResumableModal(FakeModal):
    """A FakeModal that remembers finished trainings, like `ModalClient.finished_training` reads
    request.json and train.json from the volume. `interrupt_after_train` raises KeyboardInterrupt
    once the training has finished, as when the local command is stopped during the download."""

    def __init__(self, **kwargs: object) -> None:
        super().__init__(**kwargs)  # type: ignore[arg-type]
        self.finished: dict[tuple[str, str], tuple[dict, object]] = {}
        self.interrupt_after_train = False

    def train(self, commit_name: str, run_id: str, settings: dict):  # type: ignore[no-untyped-def]
        result = super().train(commit_name, run_id, settings)
        self.finished[(commit_name, run_id)] = (dict(settings), result)
        if self.interrupt_after_train:
            self.interrupt_after_train = False
            raise KeyboardInterrupt
        return result

    def finished_training(self, commit_name: str, run_id: str, settings: dict):  # type: ignore[no-untyped-def]
        self.calls.append(("finished_training", (commit_name, run_id)))
        saved = self.finished.get((commit_name, run_id))
        return saved[1] if saved and saved[0] == settings else None


def test_a_finished_training_is_resumed_after_a_failed_download(tmp_path: Path) -> None:
    video, outputs = make_video(tmp_path / "in"), tmp_path / "outputs"
    paths = run_paths(outputs, COMMIT)
    modal = ResumableModal(fail="download_splat")
    tools, _ = full_tools(modal)
    assert commit(video, outputs, tools, env=APPROVED).exit_code == 1
    first = read_json(paths.report)["run_id"]

    assert commit(video, outputs, tools, env=APPROVED).exit_code == 1
    assert modal.methods.count("train") == 1
    modal.fail, modal.calls = None, []
    out = commit(video, outputs, tools, env=APPROVED)
    assert out.exit_code == 0
    assert out.stdout[0] == f"resumed run {first}: its training had already finished on Modal"
    assert modal.methods == ["finished_training", "download_splat"]  # no upload, no second training
    report = read_json(paths.report)
    assert report["run_id"] == first and report["run_ids"] == [first]
    assert report["status"] == "completed"
    train = read_json(paths.step_report("train"))
    assert train["status"] == "success" and train["counts"]["resumed"] is True
    assert train["counts"]["downloaded_sha256"] == sha256_file(paths.trained)


def test_an_interrupt_is_recorded_and_the_next_run_resumes(tmp_path: Path) -> None:
    video, outputs = make_video(tmp_path / "in"), tmp_path / "outputs"
    paths = run_paths(outputs, COMMIT)
    modal = ResumableModal()
    modal.interrupt_after_train = True
    tools, _ = full_tools(modal)
    with pytest.raises(KeyboardInterrupt):
        commit(video, outputs, tools, env=APPROVED)
    report = read_json(paths.report)
    assert report["status"] == "failed"
    assert report["failure"] == {"stage": "train", "description": "interrupted"}
    assert read_json(paths.step_report("train"))["status"] == "failed"  # not "success"

    modal.calls = []
    assert commit(video, outputs, tools, env=APPROVED).exit_code == 0
    assert "train" not in modal.methods
    assert read_json(paths.report)["run_ids"] == [report["run_id"]]


@pytest.mark.parametrize("interrupted_step", ["clean", "check"])
@pytest.mark.parametrize("damage_download", [False, True])
def test_interrupted_postprocessing_records_the_failed_step(
    tmp_path: Path, interrupted_step: str, damage_download: bool
) -> None:
    video, outputs = make_video(tmp_path / "in"), tmp_path / "outputs"
    paths = run_paths(outputs, COMMIT)

    class InterruptedRunner(InProcessChildRunner):
        def run(self, step: str, run_root: Path, simulated: bool) -> int:
            if step == interrupted_step:
                raise KeyboardInterrupt
            return super().run(step, run_root, simulated)

    modal = ResumableModal()
    settings = Settings(check=CheckSettings(min_gaussians=100))
    tools, _ = full_tools(modal, child_runner=InterruptedRunner(settings=settings))
    with pytest.raises(KeyboardInterrupt):
        commit(video, outputs, tools, env=APPROVED, settings=settings)
    report = read_json(paths.report)
    assert report["failure"] == {"stage": interrupted_step, "description": "interrupted"}
    step = read_json(paths.step_report(interrupted_step))
    assert step["status"] == "failed" and step["error"]["type"] == "KeyboardInterrupt"
    assert step["video_sha256"] == report["video_sha256"]

    if damage_download:
        paths.trained.write_bytes(b"damaged local copy")
    tools, _ = full_tools(modal)
    assert commit(video, outputs, tools, env=APPROVED, settings=settings).exit_code == 0
    assert modal.methods.count("train") == 1
    assert modal.methods.count("download_splat") == (2 if damage_download else 1)
    counts = read_json(paths.step_report("train"))["counts"]
    assert counts.get("download_reused", False) == (not damage_download)
    assert counts["downloaded_sha256"] == counts["sha256"] == sha256_file(paths.trained)


def test_other_settings_or_a_completed_commit_train_again(tmp_path: Path) -> None:
    video, outputs = make_video(tmp_path / "in"), tmp_path / "outputs"
    paths = run_paths(outputs, COMMIT)
    modal = ResumableModal(fail="download_splat")
    tools, _ = full_tools(modal)
    assert commit(video, outputs, tools, env=APPROVED).exit_code == 1
    first = read_json(paths.report)["run_id"]

    modal.fail = None
    other = Settings(train=dataclasses.replace(Settings().train, steps=Settings().train.steps + 1))
    assert commit(video, outputs, tools, env=APPROVED, settings=other).exit_code == 0
    second = read_json(paths.report)["run_id"]
    assert second != first and modal.methods.count("train") == 2

    assert commit(video, outputs, tools, env=APPROVED, settings=other).exit_code == 0  # completed: train again
    assert modal.methods.count("train") == 3
    assert read_json(paths.report)["run_ids"] == [first, second, read_json(paths.report)["run_id"]]


def test_a_resumed_run_with_a_bad_splat_trains_again(tmp_path: Path) -> None:
    video, outputs = make_video(tmp_path / "in"), tmp_path / "outputs"
    paths = run_paths(outputs, COMMIT)
    modal = ResumableModal(fail="download_splat", wrong_sha=True)
    tools, _ = full_tools(modal)
    assert commit(video, outputs, tools, env=APPROVED).exit_code == 1
    modal.fail = None
    assert commit(video, outputs, tools, env=APPROVED).exit_code == 1
    assert modal.methods.count("train") == 1
    assert read_json(paths.step_report("train"))["counts"]["resume_unusable"] is True
    modal.wrong_sha = False
    assert commit(video, outputs, tools, env=APPROVED).exit_code == 0
    assert modal.methods.count("train") == 2
    assert len(read_json(paths.report)["run_ids"]) == 2


@pytest.mark.parametrize("error", [ConnectionError, KeyboardInterrupt])
def test_a_failed_lookup_keeps_the_previous_training(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, error: type[BaseException]
) -> None:
    video, outputs = make_video(tmp_path / "in"), tmp_path / "outputs"
    paths = run_paths(outputs, COMMIT)
    modal = ResumableModal(fail="download_splat")
    tools, _ = full_tools(modal)
    assert commit(video, outputs, tools, env=APPROVED).exit_code == 1
    first = read_json(paths.report)["run_id"]

    def fail(*args: object) -> None:
        raise error

    with monkeypatch.context() as patch:
        patch.setattr(modal, "finished_training", fail)
        if error is KeyboardInterrupt:
            with pytest.raises(KeyboardInterrupt):
                commit(video, outputs, tools, env=APPROVED)
        else:
            result = commit(video, outputs, tools, env=APPROVED)
            assert result.exit_code == 1
            assert f"could not check Modal training run {first}" in result.stderr[0]
    assert read_json(paths.report)["run_id"] == first
    assert modal.methods.count("train") == 1

    assert commit(video, outputs, tools, env={}).exit_code == 3
    assert commit(video, outputs, tools, env={}, until="cameras").exit_code == 0
    assert read_json(paths.report)["run_id"] == first
    modal.fail = None
    assert commit(video, outputs, tools, env=APPROVED).exit_code == 0
    assert modal.methods.count("train") == 1
    assert read_json(paths.report)["run_ids"] == [first]


def test_a_local_run_or_a_run_without_finished_training_is_not_resumed(tmp_path: Path) -> None:
    video, outputs = make_video(tmp_path / "in"), tmp_path / "outputs"
    paths = run_paths(outputs, COMMIT)
    modal = ResumableModal(fail="train")
    tools, _ = full_tools(modal)
    assert commit(video, outputs, tools, env=APPROVED).exit_code == 1
    modal.fail = None
    assert commit(video, outputs, tools, env=APPROVED).exit_code == 0
    assert modal.methods.count("finished_training") == 1 and modal.methods.count("train") == 2
    assert len(read_json(paths.report)["run_ids"]) == 2
