"""ModalClient tests with stub `modal` and `infra.modal.app` modules (task 23.2;
Requirements 10.1, 11.1, 11.6).

The stubs are installed in `sys.modules` with monkeypatch, so the real `infra/modal/app.py`
(and its Spend_Gate) is never imported and no Modal code runs. monkeypatch removes them after
each test.
"""

from __future__ import annotations

import contextlib
import io
import json
import sys
import types
from collections.abc import Iterator
from pathlib import Path
from typing import BinaryIO

import pytest

import infra.modal
from pipeline.fsutil import atomic_write_json
from pipeline.paths import cameras_job_id, diff_job_id
from pipeline.tools import TrainCallResult

COMMIT, RUN_ID = "desk-01", "20261120-010203-abcdef"
REMOTE = f"runs/{COMMIT}/{RUN_ID}"


class StubVolume:
    def __init__(self, files: dict[str, list[bytes]]) -> None:
        self.files = files
        self.calls: list[tuple] = []

    @contextlib.contextmanager
    def batch_upload(self, *, force: bool = False) -> Iterator[StubVolume]:
        self.calls.append(("batch_upload", True) if force else ("batch_upload",))
        yield self

    def put_directory(self, local: str, remote: str) -> None:
        self.calls.append(("put_directory", local, remote))

    def put_file(self, local: str, remote: str) -> None:
        self.calls.append(("put_file", local, remote))

    def listdir(self, path: str, *, recursive: bool = False) -> list[types.SimpleNamespace]:
        return [
            types.SimpleNamespace(path=f"/{p}", type=types.SimpleNamespace(name="FILE"))
            for p in self.files
            if p.startswith(f"{path}/") and (recursive or "/" not in p.removeprefix(f"{path}/"))
        ]

    def read_file(self, path: str) -> Iterator[bytes]:
        self.calls.append(("read_file", path))
        if path not in self.files:
            raise FileNotFoundError(path)
        yield from self.files[path]

    def read_file_into_fileobj(self, path: str, fileobj: BinaryIO) -> int:
        self.calls.append(("read_file_into_fileobj", path))
        if path not in self.files:
            raise FileNotFoundError(path)
        return sum(fileobj.write(chunk) for chunk in self.files[path])


class StubFunction:
    def __init__(self, result: object) -> None:
        self.result = result
        self.calls: list[tuple] = []

    def remote(self, *args: object) -> object:
        self.calls.append(args)
        return self.result


class StubApp:
    def __init__(self) -> None:
        self.runs = 0

    @contextlib.contextmanager
    def run(self) -> Iterator[None]:
        self.runs += 1
        yield


@pytest.fixture
def stubs(monkeypatch: pytest.MonkeyPatch) -> types.SimpleNamespace:
    """Stub `modal` and `infra.modal.app`; returns the stub objects."""
    assert "infra.modal.app" not in sys.modules, "the real Modal app module must never be loaded here"
    modal_stub = types.ModuleType("modal")
    entered: list[str] = []

    @contextlib.contextmanager
    def enable_output() -> Iterator[None]:
        entered.append("enable_output")
        yield

    modal_stub.enable_output = enable_output  # type: ignore[attr-defined]
    data = b"ply\nformat binary_little_endian 1.0\n" + bytes(range(256)) * 3
    chunks = [data[i : i + 100] for i in range(0, len(data), 100)]
    volume = StubVolume({f"{REMOTE}/splat/trained.ply": chunks})
    train = StubFunction({"sha256": "f" * 64, "report": {"steps": 15000}, "volume_path": REMOTE})
    app_stub = types.ModuleType("infra.modal.app")
    app_stub.runs_volume = volume  # type: ignore[attr-defined]
    app_stub.app = StubApp()  # type: ignore[attr-defined]
    app_stub.train = train  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "modal", modal_stub)
    monkeypatch.setitem(sys.modules, "infra.modal.app", app_stub)
    monkeypatch.setattr(infra.modal, "app", app_stub, raising=False)
    return types.SimpleNamespace(module=app_stub, volume=volume, train=train, entered=entered, data=data)


def _client():  # type: ignore[no-untyped-def]
    from infra.modal.client import ModalClient

    return ModalClient()


def _scene(tmp_path: Path) -> Path:
    scene = tmp_path / "scene"
    (scene / "images").mkdir(parents=True)
    (scene / "sparse" / "0").mkdir(parents=True)
    return scene


def test_the_constructor_uses_the_app_module(stubs: types.SimpleNamespace) -> None:
    client = _client()
    assert client.simulated is False
    assert client._app is stubs.module


def test_upload_puts_images_and_sparse_under_the_run_folder(stubs: types.SimpleNamespace, tmp_path: Path) -> None:
    scene = _scene(tmp_path)
    _client().upload_scene(scene, COMMIT, RUN_ID)
    assert stubs.volume.calls == [
        ("batch_upload",),
        ("put_directory", str(scene / "images"), f"{REMOTE}/scene/images"),
        ("put_directory", str(scene / "sparse" / "0"), f"{REMOTE}/scene/sparse/0"),
    ]


def test_upload_refuses_an_incomplete_scene(stubs: types.SimpleNamespace, tmp_path: Path) -> None:
    scene = tmp_path / "scene"
    (scene / "images").mkdir(parents=True)
    with pytest.raises(FileNotFoundError):
        _client().upload_scene(scene, COMMIT, RUN_ID)
    assert stubs.volume.calls == []


def test_train_makes_one_remote_call(stubs: types.SimpleNamespace) -> None:
    settings = {"steps": 15000, "gpu": "H100"}
    result = _client().train(COMMIT, RUN_ID, settings)
    assert stubs.train.calls == [(COMMIT, RUN_ID, settings)]
    assert stubs.module.app.runs == 1
    assert stubs.entered == ["enable_output"]
    assert result == TrainCallResult(sha256="f" * 64, report={"steps": 15000}, volume_path=REMOTE)


@pytest.mark.parametrize(
    "returned",
    [
        None,
        {"sha256": "f" * 64, "report": {}},
        {"sha256": "f" * 64, "report": {}, "volume_path": f"runs/{COMMIT}/other-run"},
    ],
)
def test_train_refuses_a_bad_answer(stubs: types.SimpleNamespace, returned: object) -> None:
    stubs.train.result = returned
    with pytest.raises(RuntimeError):
        _client().train(COMMIT, RUN_ID, {})
    assert len(stubs.train.calls) == 1


def test_download_streams_the_chunks(stubs: types.SimpleNamespace) -> None:
    out = io.BytesIO()
    _client().download_splat(COMMIT, RUN_ID, out)
    assert out.getvalue() == stubs.data
    assert stubs.volume.calls == [("read_file", f"{REMOTE}/splat/trained.ply")]


@pytest.mark.parametrize(("commit", "run_id"), [("../x", RUN_ID), ("Desk", RUN_ID), (COMMIT, "R1"), (COMMIT, "a/b")])
def test_bad_ids_are_refused_before_any_call(
    stubs: types.SimpleNamespace, tmp_path: Path, commit: str, run_id: str
) -> None:
    client = _client()
    scene = _scene(tmp_path)
    with pytest.raises(ValueError):
        client.upload_scene(scene, commit, run_id)
    with pytest.raises(ValueError):
        client.train(commit, run_id, {})
    with pytest.raises(ValueError):
        client.download_splat(commit, run_id, io.BytesIO())
    assert stubs.volume.calls == []
    assert stubs.train.calls == []
    assert stubs.module.app.runs == 0
    assert stubs.entered == []


def test_remote_cameras_downloads_originals_before_the_report(stubs: types.SimpleNamespace, tmp_path: Path) -> None:
    from infra.modal.client import remote_cameras

    sha = "a" * 64
    job_id = cameras_job_id(sha)
    video, root = tmp_path / "capture.mov", tmp_path / COMMIT
    solved = StubFunction({"exit_code": 0, "stdout": [], "stderr": []})
    prefix = f"runs/{COMMIT}/{job_id}/outputs/{COMMIT}"

    def solve(*args: object) -> object:
        _camera_cache(stubs, sha, 150)
        stubs.volume.files[f"{prefix}/frames/000001.jpg"] = [b"original"]
        stubs.volume.files[f"{prefix}/match/000001.jpg"] = [b"greyscale"]
        return solved.remote(*args)

    stubs.module.cameras_step = types.SimpleNamespace(remote=solve)

    assert remote_cameras(video, COMMIT, sha, root) == (0, [], [])
    assert solved.calls == [(COMMIT, job_id, video.name, None)]
    assert (root / "frames" / "000001.jpg").read_bytes() == b"original"
    assert (root / "match" / "000001.jpg").read_bytes() == b"greyscale"
    assert stubs.volume.calls[-2:] == [
        ("read_file", f"{prefix}/report.json"),
        ("read_file", f"{prefix}/reports/cameras.json"),
    ]


def _camera_cache(stubs: types.SimpleNamespace, sha: str, frame_cap: int) -> str:
    job = cameras_job_id(sha)
    prefix = f"runs/{COMMIT}/{job}/outputs/{COMMIT}"
    reports = {
        "report.json": {"status": "cameras_done", "commit_name": COMMIT, "selected_frames": 1, "kept_images": 1},
        "reports/frames.json": {"status": "success", "settings": {"frame_cap": frame_cap}},
        "reports/cameras.json": {"status": "success", "completed": True},
    }
    for rel, report in reports.items():
        stubs.volume.files[f"{prefix}/{rel}"] = [json.dumps({**report, "video_sha256": sha}).encode()]
    for rel in ("frames/000001.jpg", "match/000001.jpg", "scene/images/000001.jpg"):
        stubs.volume.files[f"{prefix}/{rel}"] = [b"image"]
    for folder in ("scene/sparse/0", "colmap/solved"):
        for name in ("cameras.bin", "images.bin", "points3D.bin"):
            stubs.volume.files[f"{prefix}/{folder}/{name}"] = [b"model"]
    return prefix


def test_a_finished_camera_solve_is_reused_after_a_download_disconnect(
    stubs: types.SimpleNamespace, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from infra.modal.client import remote_cameras

    sha, cap = "a" * 64, 200
    video, root = tmp_path / "capture.mov", tmp_path / COMMIT
    solved = StubFunction({"exit_code": 0, "stdout": [], "stderr": []})

    def solve(*args: object) -> object:
        _camera_cache(stubs, sha, cap)
        return solved.remote(*args)

    stubs.module.cameras_step = types.SimpleNamespace(remote=solve)
    read = stubs.volume.read_file

    def dropped(path: str) -> Iterator[bytes]:
        if path.endswith("/match/000001.jpg"):
            raise ConnectionError("the download stopped")
        return read(path)

    with monkeypatch.context() as patch:
        patch.setattr(stubs.volume, "read_file", dropped)
        with pytest.raises(ConnectionError, match="the download stopped"):
            remote_cameras(video, COMMIT, sha, root, cap)
    assert not (root / "reports" / "cameras.json").exists()

    stubs.volume.calls.clear()
    assert remote_cameras(video, COMMIT, sha, root, cap) == (0, [], [])
    assert len(solved.calls) == 1 and stubs.module.app.runs == 1
    assert all(call[0] == "read_file" for call in stubs.volume.calls)
    assert stubs.volume.calls[-1] == (
        "read_file",
        f"runs/{COMMIT}/{cameras_job_id(sha)}/outputs/{COMMIT}/reports/cameras.json",
    )
    assert json.loads((root / "report.json").read_text())["status"] == "cameras_done"
    assert (root / "frames" / "000001.jpg").read_bytes() == b"image"
    assert (root / "match" / "000001.jpg").read_bytes() == b"image"


def test_camera_cache_allows_frames_removed_by_the_solve_check(stubs: types.SimpleNamespace, tmp_path: Path) -> None:
    from infra.modal.client import remote_cameras

    sha = "a" * 64
    prefix = _camera_cache(stubs, sha, 150)
    for rel, change in (
        ("report.json", {"selected_frames": 2}),
        ("reports/cameras.json", {"counts": {"solve_check": {"dropped": 1}}}),
    ):
        path = f"{prefix}/{rel}"
        report = json.loads(stubs.volume.files[path][0])
        stubs.volume.files[path] = [json.dumps({**report, **change}).encode()]

    assert remote_cameras(tmp_path / "capture.mov", COMMIT, sha, tmp_path / COMMIT) == (0, [], [])
    assert stubs.module.app.runs == 0


@pytest.mark.parametrize(
    ("rel", "changes"),
    [
        ("report.json", {"video_sha256": "b" * 64}),
        ("reports/frames.json", {"settings": {"frame_cap": 120}}),
        ("reports/cameras.json", {"completed": False}),
        ("scene/sparse/0/images.bin", None),
        ("frames/000001.jpg", None),
    ],
)
def test_stale_or_incomplete_camera_caches_start_a_new_solve(
    stubs: types.SimpleNamespace, tmp_path: Path, rel: str, changes: dict | None
) -> None:
    from infra.modal.client import remote_cameras

    sha, cap = "a" * 64, 200
    video, root = tmp_path / "capture.mov", tmp_path / COMMIT
    prefix = _camera_cache(stubs, sha, cap)
    path = f"{prefix}/{rel}"
    if changes is None:
        del stubs.volume.files[path]
    else:
        stubs.volume.files[path] = [json.dumps({**json.loads(stubs.volume.files[path][0]), **changes}).encode()]
    solved = StubFunction({"exit_code": 0, "stdout": [], "stderr": []})

    def solve(*args: object) -> object:
        _camera_cache(stubs, sha, cap)
        return solved.remote(*args)

    stubs.module.cameras_step = types.SimpleNamespace(remote=solve)
    assert remote_cameras(video, COMMIT, sha, root, cap) == (0, [], [])
    assert solved.calls == [(COMMIT, cameras_job_id(sha), video.name, cap)]
    assert any(call[0] == "put_file" for call in stubs.volume.calls)


def test_a_fresh_incomplete_camera_solve_never_publishes_the_local_report(
    stubs: types.SimpleNamespace, tmp_path: Path
) -> None:
    from infra.modal.client import remote_cameras

    sha = "a" * 64
    root = tmp_path / COMMIT

    def solve(*args: object) -> dict:
        prefix = _camera_cache(stubs, sha, 150)
        del stubs.volume.files[f"{prefix}/match/000001.jpg"]
        return {"exit_code": 0, "stdout": [], "stderr": []}

    stubs.module.cameras_step = types.SimpleNamespace(remote=solve)
    code, _, errors = remote_cameras(tmp_path / "capture.mov", COMMIT, sha, root)
    assert code == 1 and "incomplete solve" in errors[0]
    assert not (root / "reports" / "cameras.json").exists()
    assert not (root / "report.json").exists()


def test_camera_cache_lookup_connection_errors_do_not_start_another_solve(
    stubs: types.SimpleNamespace, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from infra.modal.client import remote_cameras

    def unavailable(path: str) -> Iterator[bytes]:
        raise ConnectionError("the volume is unavailable")

    monkeypatch.setattr(stubs.volume, "read_file", unavailable)
    stubs.module.cameras_step = StubFunction(None)
    with pytest.raises(ConnectionError, match="the volume is unavailable"):
        remote_cameras(tmp_path / "capture.mov", COMMIT, "a" * 64, tmp_path / COMMIT)
    assert stubs.module.cameras_step.calls == []
    assert stubs.volume.calls == []


def test_remote_diff_restores_missing_originals_from_the_legacy_camera_run(
    stubs: types.SimpleNamespace, tmp_path: Path
) -> None:
    from infra.modal.client import remote_diff

    older, newer = tmp_path / "older", tmp_path / COMMIT
    sha = "c" * 64
    atomic_write_json(newer / "report.json", {"video_sha256": sha})
    (newer / "frames").mkdir()
    (newer / "match").mkdir()
    for name in ("000001.jpg", "000140.jpg"):
        (newer / "match" / name).write_bytes(b"greyscale")
    (newer / "frames" / "000001.jpg").write_bytes(b"already local")
    missing = f"runs/{COMMIT}/{cameras_job_id(sha)}/outputs/{COMMIT}/frames/000140.jpg"
    stubs.volume.files[missing] = [b"original"]
    stubs.module.register_step = StubFunction({"ok": False, "reason": "no overlap"})

    result = remote_diff(older, RUN_ID, newer, RUN_ID, tmp_path / "diff-output")

    assert result["diff"] == {"ok": False, "reason": "no overlap", "counts": {}}
    assert (newer / "frames" / "000001.jpg").read_bytes() == b"already local"
    assert (newer / "frames" / "000140.jpg").read_bytes() == b"original"
    assert stubs.volume.calls[0] == ("read_file", missing)
    assert stubs.volume.calls[-1] == (
        "put_directory",
        str(newer / "frames"),
        f"runs/{COMMIT}/{diff_job_id(older.name)}/input/newer/frames",
    )


def test_diff_withholds_comparison_if_it_cannot_match_the_base_geometry(
    stubs: types.SimpleNamespace, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from infra.modal import client

    older, newer, output = tmp_path / "older", tmp_path / COMMIT, tmp_path / "diff-output"
    atomic_write_json(older / "reports" / "train.json", {"counts": {"geometry": {"used": "walls"}}})
    atomic_write_json(
        output / "registration.json",
        {"ok": True, "placed": 20, "reg_id": "1", "older_run": RUN_ID, "newer_run": RUN_ID},
    )
    calls = []

    def prepare(commit: str, job: str, mode: str, *, placed: bool) -> dict:
        calls.append((commit, job, mode, placed))
        return {"requested": mode, "used": "depth", "warning": "No supported wall patches."}

    monkeypatch.setattr(client, "_prepare_geometry", prepare)
    result = client.remote_diff(older, RUN_ID, newer, RUN_ID, output)
    assert calls == [(COMMIT, diff_job_id(older.name), "walls", True)]
    assert result["diff"]["ok"] is False
    assert "No supported wall patches" in result["diff"]["reason"]
    assert not (output / "placed.json").exists()


def test_clean_downloads_the_viewing_copy_only_when_its_hash_matches(
    stubs: types.SimpleNamespace, tmp_path: Path
) -> None:
    """T19: after a clean on Modal, splat/clean.sog comes down next to clean.ply, checked by SHA-256."""
    import hashlib

    from infra.modal.client import ModalChildRunner

    sog = b"PK sog bytes"
    stubs.volume.files[f"{REMOTE}/splat/clean.ply"] = [b"ply bytes"]
    stubs.volume.files[f"{REMOTE}/splat/clean.sog"] = [sog]
    root = tmp_path / COMMIT

    def runner_with(view: dict) -> ModalChildRunner:
        stubs.module.child_step = StubFunction({"exit_code": 0, "report": {"counts": {"view_copy": view}}})
        return ModalChildRunner(stubs.module, COMMIT, RUN_ID)

    assert runner_with({"sha256": hashlib.sha256(sog).hexdigest()}).run("clean", root, False) == 0
    assert (root / "splat" / "clean.ply").read_bytes() == b"ply bytes"
    assert ("read_file_into_fileobj", f"{REMOTE}/splat/clean.ply") in stubs.volume.calls
    assert (root / "splat" / "clean.sog").read_bytes() == sog
    assert runner_with({"sha256": "0" * 64}).run("clean", root, False) == 0
    assert not (root / "splat" / "clean.sog").exists()  # a mismatch is dropped, the commit goes on
    assert runner_with({"skipped": "splat-transform not installed"}).run("clean", root, False) == 0
    assert not (root / "splat" / "clean.sog").exists() and (root / "splat" / "clean.ply").is_file()


def test_train_records_its_settings_before_the_remote_call(stubs: types.SimpleNamespace) -> None:
    _client().train(COMMIT, RUN_ID, {"steps": 15000, "sizes": (1, 2)})
    (call,) = [c for c in stubs.volume.calls if c[0] == "put_file"]
    assert call[2] == f"{REMOTE}/request.json"
    assert json.loads(call[1].getvalue()) == {"sizes": [1, 2], "steps": 15000}
    assert stubs.volume.calls.index(("batch_upload", True)) == 0 and len(stubs.train.calls) == 1


def test_finished_training_needs_the_same_settings_and_a_train_report(stubs: types.SimpleNamespace) -> None:
    settings = {"steps": 15000, "sizes": (1, 2)}
    client = _client()
    assert client.finished_training(COMMIT, RUN_ID, settings) is None  # nothing on the volume
    stubs.volume.files[f"{REMOTE}/request.json"] = [b'{"sizes": [1, 2], ', b'"steps": 15000}']
    assert client.finished_training(COMMIT, RUN_ID, settings) is None  # the training never finished
    report = {"sha256": "e" * 64, "gaussians": 10}
    stubs.volume.files[f"{REMOTE}/train.json"] = [json.dumps(report).encode()]
    assert client.finished_training(COMMIT, RUN_ID, settings) == TrainCallResult("e" * 64, report, REMOTE)
    assert client.finished_training(COMMIT, RUN_ID, {**settings, "steps": 30000}) is None
    stubs.volume.files[f"{REMOTE}/train.json"] = [b'{"sha256": "not a hash"}']
    assert client.finished_training(COMMIT, RUN_ID, settings) is None
    assert stubs.train.calls == []


def test_finished_training_propagates_volume_errors(
    stubs: types.SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    def unavailable(path: str) -> Iterator[bytes]:
        raise ConnectionError(path)

    monkeypatch.setattr(stubs.volume, "read_file", unavailable)
    with pytest.raises(ConnectionError):
        _client().finished_training(COMMIT, RUN_ID, {})


def test_training_propagates_interrupt_after_modal_disconnects(
    stubs: types.SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    disconnected = []

    @contextlib.contextmanager
    def run() -> Iterator[None]:
        try:
            yield
        except KeyboardInterrupt:
            disconnected.append(True)  # Modal disconnects here and suppresses the interrupt

    def interrupted(*args: object) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(stubs.module.app, "run", run)
    monkeypatch.setattr(stubs.train, "remote", interrupted)
    with pytest.raises(KeyboardInterrupt):
        _client().train(COMMIT, RUN_ID, {})
    assert disconnected == [True]


def test_a_diff_that_stopped_after_its_placed_training_only_cleans_again(
    stubs: types.SimpleNamespace, tmp_path: Path
) -> None:
    from infra.modal import client

    older, newer, output = tmp_path / "older", tmp_path / COMMIT, tmp_path / "diff-output"
    atomic_write_json(
        output / "registration.json",
        {"ok": True, "placed": 20, "reg_id": "1", "older_run": RUN_ID, "newer_run": RUN_ID},
    )
    stubs.module.train_placed = StubFunction({"steps": 15000})
    stubs.module.clean_placed = StubFunction(None)
    stubs.module.diff_step = StubFunction({"ok": True, "counts": {}})

    class Stop(Exception):
        pass

    def stopped(*args: object) -> None:
        raise Stop

    stubs.module.clean_placed.remote = stopped  # the command dies during the cleanup
    with pytest.raises(Stop):
        client.remote_diff(older, RUN_ID, newer, RUN_ID, output)
    placed = json.loads((output / "placed.json").read_text())
    assert placed["train"] == {"steps": 15000} and placed["clean"] is None

    stubs.module.clean_placed = StubFunction({"kept": 5})
    client.remote_diff(older, RUN_ID, newer, RUN_ID, output)
    assert len(stubs.module.train_placed.calls) == 1  # not trained again
    assert len(stubs.module.clean_placed.calls) == 1
    assert json.loads((output / "placed.json").read_text())["clean"] == {"kept": 5}

    client.remote_diff(older, RUN_ID, newer, RUN_ID, output)  # finished: neither runs again
    assert len(stubs.module.train_placed.calls) == 1 and len(stubs.module.clean_placed.calls) == 1
    assert len(stubs.module.diff_step.calls) == 2


def test_a_deployed_app_is_called_by_name_without_an_ephemeral_run(
    stubs: types.SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The hosted site's job containers (infra/modal/site.py) call the deployed functions by name."""
    looked_up: list[tuple[str, str]] = []
    deployed = StubFunction({"sha256": "f" * 64, "report": {"steps": 1}, "volume_path": REMOTE})

    class Function:
        @staticmethod
        def from_name(app_name: str, name: str) -> StubFunction:
            looked_up.append((app_name, name))
            return deployed

    sys.modules["modal"].Function = Function  # type: ignore[attr-defined]
    monkeypatch.setenv("REVENANT_MODAL_APP", "revenant-site")
    _client().train(COMMIT, RUN_ID, {"steps": 1})
    assert looked_up == [("revenant-site", "train")]
    assert deployed.calls == [(COMMIT, RUN_ID, {"steps": 1})]
    assert stubs.train.calls == [] and stubs.module.app.runs == 0 and stubs.entered == []
