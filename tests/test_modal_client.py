"""ModalClient tests with stub `modal` and `infra.modal.app` modules (task 23.2;
Requirements 10.1, 11.1, 11.6).

The stubs are installed in `sys.modules` with monkeypatch, so the real `infra/modal/app.py`
(and its Spend_Gate) is never imported and no Modal code runs. monkeypatch removes them after
each test.
"""

from __future__ import annotations

import contextlib
import io
import sys
import types
from collections.abc import Iterator
from pathlib import Path

import pytest

import infra.modal
from pipeline.tools import TrainCallResult

COMMIT, RUN_ID = "desk-01", "20261120-010203-abcdef"
REMOTE = f"runs/{COMMIT}/{RUN_ID}"


class StubVolume:
    def __init__(self, files: dict[str, list[bytes]]) -> None:
        self.files = files
        self.calls: list[tuple] = []

    @contextlib.contextmanager
    def batch_upload(self) -> Iterator[StubVolume]:
        self.calls.append(("batch_upload",))
        yield self

    def put_directory(self, local: str, remote: str) -> None:
        self.calls.append(("put_directory", local, remote))

    def read_file(self, path: str) -> Iterator[bytes]:
        self.calls.append(("read_file", path))
        yield from self.files[path]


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
