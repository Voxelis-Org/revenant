"""Repeat-capture eligibility (pipeline/repeat.py), shared by `revenant diff --repeat-before` and
`POST /api/v1/diffs` with `repeat_before`. Small synthetic report files only; nothing runs."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from pipeline import repeat as rp

IDENTITY = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]]
RUNS = {"a": "run-a", "b": "run-b", "r": "run-r"}


def write_json(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))


def make_commit(root: Path, name: str, *, status: str = "completed", sha: str | None = None) -> None:
    sha = sha or (name.encode().hex() * 64)[:64]
    write_json(
        root / name / "report.json", {"status": status, "run_id": RUNS.get(name, f"run-{name}"), "video_sha256": sha}
    )


def make_alignment(root: Path, backend: str = "modal", *, older: str = "a", repeat: str = "r") -> Path:
    """A finished `revenant diff <older> <repeat>` that placed the repeat, as the CLI writes it."""
    folder = root / "_diffs" / f"{older}__{repeat}"
    reg = {
        "ok": True,
        "placed": 20,
        "reg_id": "align-1",
        "older_run": RUNS[older],
        "newer_run": RUNS[repeat],
        "matrix": IDENTITY,
        "joint_to_older": IDENTITY,
    }
    write_json(
        folder / "report.json",
        {
            "older": older,
            "newer": repeat,
            "backend": backend,
            "status": "diff",
            "registration": reg,
            "placed": {"reg_id": "align-1"},
        },
    )
    write_json(folder / "registration.json", reg)
    if backend == "local":
        write_json(folder / "_local" / "placed.json", {"reg_id": "align-1"})
        placed = folder / "_local" / "placed"
        sparse = placed / "scene" / "sparse" / "0"
        sparse.mkdir(parents=True)
        for name in ("cameras.bin", "images.bin", "points3D.bin"):
            (sparse / name).touch()
        (placed / "clean.ply").write_bytes(b"ply")
    return folder


def repeat_world(root: Path, backend: str = "modal") -> Path:
    """Commits a, b and an independent repeat r of a's state, aligned to a on `backend`."""
    make_commit(root, "a", sha="a" * 64)
    make_commit(root, "b", sha="b" * 64)
    make_commit(root, "r", sha="c" * 64)
    return make_alignment(root, backend)


@pytest.mark.parametrize("backend", rp.BACKENDS)
def test_a_completed_independent_aligned_repeat_is_accepted(tmp_path: Path, backend: str) -> None:
    repeat_world(tmp_path, backend)
    placement = rp.repeat_placement(tmp_path, "a", "b", "r", backend)
    assert placement == {
        "commit": "r",
        "run_id": "run-r",
        "reg_id": "align-1",
        "matrix": IDENTITY,
        "joint_to_older": IDENTITY,
    }


def refusal(root: Path, repeat: str = "r", backend: str = "modal") -> rp.RepeatRefused:
    with pytest.raises(rp.RepeatRefused) as info:
        rp.repeat_placement(root, "a", "b", repeat, backend)
    return info.value


def test_the_older_or_newer_commit_or_a_copy_of_its_video_is_refused(tmp_path: Path) -> None:
    repeat_world(tmp_path)
    for name in ("a", "b"):
        assert refusal(tmp_path, name).code == rp.SAME_CAPTURE
    make_commit(tmp_path, "r", sha="b" * 64)  # the newer video again under another name
    err = refusal(tmp_path)
    assert err.code == rp.SAME_CAPTURE and "independently filmed" in err.message


def test_a_missing_or_unfinished_repeat_is_refused(tmp_path: Path) -> None:
    repeat_world(tmp_path)
    assert refusal(tmp_path, "ghost").code == rp.MISSING
    make_commit(tmp_path, "r", status="failed", sha="c" * 64)
    err = refusal(tmp_path)
    assert err.code == rp.NOT_COMPLETED and "not a completed commit" in err.message


def test_a_bad_name_is_refused_without_reading_files(tmp_path: Path) -> None:
    repeat_world(tmp_path)
    assert refusal(tmp_path, "x__y").code == rp.BAD_NAME


@pytest.mark.parametrize("backend", rp.BACKENDS)
def test_an_unaligned_repeat_names_the_alignment_command(tmp_path: Path, backend: str) -> None:
    repeat_world(tmp_path, backend)
    (tmp_path / "_diffs" / "a__r" / "report.json").unlink()
    err = refusal(tmp_path, backend=backend)
    flag = " --local" if backend == "local" else ""
    assert err.code == rp.NOT_ALIGNED and f"`revenant diff a r{flag}`" in err.message


def test_a_failed_alignment_is_refused(tmp_path: Path) -> None:
    folder = repeat_world(tmp_path)
    report = json.loads((folder / "report.json").read_text())
    report["registration"]["ok"] = False
    write_json(folder / "report.json", report)
    assert refusal(tmp_path).code == rp.NOT_ALIGNED


@pytest.mark.parametrize(("aligned", "wanted"), [("modal", "local"), ("local", "modal")])
def test_an_alignment_from_the_other_backend_is_refused(tmp_path: Path, aligned: str, wanted: str) -> None:
    repeat_world(tmp_path, aligned)
    err = refusal(tmp_path, backend=wanted)
    assert err.code == rp.OTHER_BACKEND
    assert f"aligned on {aligned}" in err.message and f"runs on {wanted}" in err.message


@pytest.mark.parametrize("rebuilt", ["a", "r"])
def test_an_alignment_of_earlier_runs_is_stale(tmp_path: Path, rebuilt: str) -> None:
    repeat_world(tmp_path)
    report = tmp_path / rebuilt / "report.json"
    write_json(report, {**json.loads(report.read_text()), "run_id": "run-new"})
    assert refusal(tmp_path).code == rp.STALE


def test_a_superseded_modal_registration_is_stale(tmp_path: Path) -> None:
    folder = repeat_world(tmp_path)
    reg = json.loads((folder / "registration.json").read_text())
    write_json(folder / "registration.json", {**reg, "reg_id": "align-2"})  # a stopped rerun
    assert refusal(tmp_path).code == rp.STALE


@pytest.mark.parametrize("damage", ["placed-json", "splat", "model"])
def test_a_missing_or_changed_local_cache_is_stale(tmp_path: Path, damage: str) -> None:
    folder = repeat_world(tmp_path, "local") / "_local"
    if damage == "placed-json":
        write_json(folder / "placed.json", {"reg_id": "align-2"})
    elif damage == "splat":
        (folder / "placed" / "clean.ply").unlink()
    else:
        (folder / "placed" / "scene" / "sparse" / "0" / "images.bin").unlink()
    err = refusal(tmp_path, backend="local")
    assert err.code == rp.STALE and "cached local placement" in err.message


def test_candidates_report_each_commit_and_skip_the_pair(tmp_path: Path) -> None:
    repeat_world(tmp_path)
    make_commit(tmp_path, "s", sha="d" * 64)  # completed, never aligned
    out = rp.repeat_candidates(tmp_path, "a", "b", ["a", "b", "r", "s", "ghost"], "modal")
    assert [(x["commit"], x["eligible"], x["code"]) for x in out] == [
        ("r", True, None),
        ("s", False, rp.NOT_ALIGNED),
        ("ghost", False, rp.MISSING),
    ]
    assert all(x["reason"] for x in out if not x["eligible"])
