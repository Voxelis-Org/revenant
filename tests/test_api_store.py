"""Unit tests for api/store.py (docs/api.md: Storage, Shapes, Modules). CPU only, synthetic files."""

from __future__ import annotations

import json
import os
import re
import tempfile
import threading
from pathlib import Path

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from api import store
from api.common import DIFF_FILES, VIDEO_EXTENSIONS, BadRequest, Conflict, Forbidden, NotFound
from pipeline.colmap_io import write_model
from pipeline.fsutil import atomic_write_json
from pipeline.paths import COMMIT_NAME, STEPS
from tests.fakes import synthetic_model

ISO_Z = re.compile(r"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ$")
BAD_NAMES = ["", "-a", "_a", "A", "a/b", "..", ".", "a.b", "a b", "../x", "a" * 65, "é", "a\n", None, 3]
SUMMARY_KEYS = [
    "name",
    "place",
    "status",
    "has_splat",
    "has_view",
    "run_id",
    "started_at",
    "finished_at",
    "cleaned_gaussians",
    "video_name",
    "failure",
]
COUNTS = {"added": 3, "removed": 12, "unfilmed": 58, "same_share": 0.73, "region_counts": {"added": 1, "removed": 3}}


def make_commit(root: Path, name: str, status: str | None = "completed", *, splat: bool = False, **fields) -> Path:
    """`root/<name>/report.json` written by hand (and an empty splat/clean.ply when `splat`)."""
    folder = root / name
    report = {
        "commit_name": name,
        "video_name": f"{name}.mp4",
        "status": status,
        "failure": None,
        "run_id": "20261121-083315-a0a434",
        "started_at": "2026-11-21T08:33:15Z",
        "finished_at": "2026-11-21T08:39:33Z",
        "cleaned_gaussians": 864,
        **fields,
    }
    atomic_write_json(folder / "report.json", report)
    if splat:
        (folder / "splat").mkdir()
        (folder / "splat" / "clean.ply").write_bytes(b"ply\n")
    return folder


def make_diff(root: Path, older: object, newer: object, *, folder: str | None = None, ply: bool = False, **fields):
    """`root/_diffs/<folder or older__newer>/report.json` written by hand."""
    d = root / "_diffs" / (folder or f"{older}__{newer}")
    report = {"older": older, "newer": newer, "status": "diff", "reason": None, "seconds": 12.5, "counts": COUNTS}
    atomic_write_json(d / "report.json", {**report, **fields})
    if ply:
        (d / "diff.ply").write_bytes(b"ply\n")
    return d


def manifest(root: Path, place: str) -> dict:
    return json.loads((root / "_places" / f"{place}.json").read_text())


def tree(root: Path) -> list[str]:
    return sorted(str(p.relative_to(root)) for p in root.rglob("*")) if root.exists() else []


# --- places --------------------------------------------------------------------------------------


def test_create_read_and_list_an_empty_place(tmp_path: Path) -> None:
    detail = store.create_place(tmp_path, "kitchen")
    assert detail == {
        "place": "kitchen",
        "created_at": detail["created_at"],
        "base": None,
        "commits": [],
        "diffs": [],
    }
    assert ISO_Z.match(detail["created_at"])
    assert manifest(tmp_path, "kitchen") == {"place": "kitchen", "created_at": detail["created_at"], "commits": []}
    assert store.read_place(tmp_path, "kitchen") == detail
    store.create_place(tmp_path, "attic")
    assert [p["place"] for p in store.list_places(tmp_path)] == ["attic", "kitchen"]
    assert store.list_places(tmp_path)[1] == {
        "place": "kitchen",
        "created_at": detail["created_at"],
        "base": None,
        "commits": [],
    }


def test_create_place_adopts_completed_commits(tmp_path: Path) -> None:
    make_commit(tmp_path, "test2-b", splat=True)
    make_commit(tmp_path, "test2-a", splat=True)
    detail = store.create_place(tmp_path, "desk", ["test2-b", "test2-a"])  # manifest order, not name order
    assert detail["base"] == "test2-b"
    assert [c["name"] for c in detail["commits"]] == ["test2-b", "test2-a"]
    first = detail["commits"][0]
    assert list(first) == SUMMARY_KEYS
    assert first == {
        "name": "test2-b",
        "place": "desk",
        "status": "completed",
        "has_splat": True,
        "has_view": False,
        "run_id": "20261121-083315-a0a434",
        "started_at": "2026-11-21T08:33:15Z",
        "finished_at": "2026-11-21T08:39:33Z",
        "cleaned_gaussians": 864,
        "video_name": "test2-b.mp4",
        "failure": None,
    }
    assert manifest(tmp_path, "desk")["commits"] == ["test2-b", "test2-a"]
    assert store.list_places(tmp_path) == [
        {"place": "desk", "created_at": detail["created_at"], "base": "test2-b", "commits": ["test2-b", "test2-a"]}
    ]
    assert store.place_of(tmp_path, "test2-a") == "desk"
    assert store.place_of(tmp_path, "other") is None


@pytest.mark.parametrize("name", BAD_NAMES)
def test_bad_place_names_are_bad_requests(tmp_path: Path, name: object) -> None:
    make_commit(tmp_path, "c")
    with pytest.raises(BadRequest):
        store.create_place(tmp_path, name, ["c"])
    with pytest.raises(BadRequest):
        store.read_place(tmp_path, name)
    for call in (store.add_commit, store.remove_commit):
        with pytest.raises(BadRequest):
            call(tmp_path, name, "c")
    assert not (tmp_path / "_places").exists()


@pytest.mark.parametrize("name", BAD_NAMES)
def test_bad_commit_names_are_bad_requests(tmp_path: Path, name: object) -> None:
    store.create_place(tmp_path, "p")
    before = manifest(tmp_path, "p")
    with pytest.raises(BadRequest):
        store.create_place(tmp_path, "q", [name])
    for call in (store.add_commit, store.remove_commit):
        with pytest.raises(BadRequest):
            call(tmp_path, "p", name)
    for call in (store.place_of, store.commit_summary, store.commit_report, store.commit_sparse):
        with pytest.raises(BadRequest):
            call(tmp_path, name)
    with pytest.raises(BadRequest):
        store.commit_file(tmp_path, name, "splat/clean.ply")
    with pytest.raises(BadRequest):
        store.upload_path(tmp_path, name, ".mp4")
    assert manifest(tmp_path, "p") == before
    assert not (tmp_path / "_places" / "q.json").exists()


def test_create_place_conflicts_when_the_place_exists(tmp_path: Path) -> None:
    store.create_place(tmp_path, "p")
    before = manifest(tmp_path, "p")
    with pytest.raises(Conflict):
        store.create_place(tmp_path, "p")
    assert manifest(tmp_path, "p") == before


@pytest.mark.parametrize(
    ("commits", "words"),
    [
        ("a", "list"),
        ({"a": 1}, "list"),
        (["a", "a"], "more than once"),
        (["missing"], "not a completed commit"),
        (["failed"], "not a completed commit"),
        (["running"], "not a completed commit"),
        (["broken"], "not a completed commit"),
        (["a", "folder-only"], "not a completed commit"),
    ],
)
def test_create_place_refuses_bad_commit_lists(tmp_path: Path, commits: object, words: str) -> None:
    make_commit(tmp_path, "a")
    make_commit(tmp_path, "failed", "failed")
    make_commit(tmp_path, "running", None)
    (tmp_path / "broken").mkdir()
    (tmp_path / "broken" / "report.json").write_text("{not json")
    (tmp_path / "folder-only").mkdir()
    with pytest.raises(BadRequest, match=words):
        store.create_place(tmp_path, "p", commits)  # type: ignore[arg-type]
    assert not (tmp_path / "_places").exists()


def test_create_place_conflicts_when_a_commit_has_a_place(tmp_path: Path) -> None:
    make_commit(tmp_path, "a")
    make_commit(tmp_path, "b")
    store.create_place(tmp_path, "p", ["a"])
    with pytest.raises(Conflict, match="'p'"):
        store.create_place(tmp_path, "q", ["b", "a"])
    assert not (tmp_path / "_places" / "q.json").exists()
    assert store.place_of(tmp_path, "b") is None


def test_add_commit_appends_a_pending_commit(tmp_path: Path) -> None:
    make_commit(tmp_path, "base")
    created = store.create_place(tmp_path, "p", ["base"])
    detail = store.add_commit(tmp_path, "p", "new-1")
    assert detail["base"] == "base"
    assert [c["name"] for c in detail["commits"]] == ["base", "new-1"]
    assert detail["commits"][1] == {
        "name": "new-1",
        "place": "p",
        "status": "pending",
        "has_splat": False,
        "has_view": False,
        **dict.fromkeys(SUMMARY_KEYS[5:]),
    }
    assert manifest(tmp_path, "p") == {"place": "p", "created_at": created["created_at"], "commits": ["base", "new-1"]}
    assert not (tmp_path / "new-1").exists()  # nothing is created for the commit itself
    detail = store.add_commit(tmp_path, "p", "new-2")
    assert detail["commits"][-1]["name"] == "new-2"
    assert store.place_of(tmp_path, "new-2") == "p"


def test_add_commit_errors(tmp_path: Path) -> None:
    make_commit(tmp_path, "adopted")
    store.create_place(tmp_path, "p", ["adopted"])
    store.create_place(tmp_path, "q")
    store.add_commit(tmp_path, "p", "x")
    (tmp_path / "used").mkdir()  # upload names are single-use: a folder without a report still counts
    (tmp_path / "used-file").write_text("")
    before = (manifest(tmp_path, "p"), manifest(tmp_path, "q"))
    with pytest.raises(NotFound):
        store.add_commit(tmp_path, "nope", "y")
    with pytest.raises(NotFound):  # the place is checked before the commit name (upload rules)
        store.add_commit(tmp_path, "nope", "Bad")
    for place, commit in [("p", "x"), ("q", "x"), ("q", "adopted"), ("q", "used"), ("q", "used-file")]:
        with pytest.raises(Conflict):
            store.add_commit(tmp_path, place, commit)
    assert (manifest(tmp_path, "p"), manifest(tmp_path, "q")) == before


def test_remove_commit_edits_the_manifest_only(tmp_path: Path) -> None:
    make_commit(tmp_path, "a", splat=True)
    make_commit(tmp_path, "b")
    created = store.create_place(tmp_path, "p", ["a", "b"])
    store.add_commit(tmp_path, "p", "c")
    files = tree(tmp_path / "a")
    detail = store.remove_commit(tmp_path, "p", "a")
    assert detail["base"] == "b"
    assert [c["name"] for c in detail["commits"]] == ["b", "c"]
    assert manifest(tmp_path, "p")["created_at"] == created["created_at"]
    assert tree(tmp_path / "a") == files  # outputs stay
    assert store.place_of(tmp_path, "a") is None
    assert store.commit_summary(tmp_path, "a")["place"] is None
    with pytest.raises(NotFound):
        store.remove_commit(tmp_path, "p", "a")
    with pytest.raises(NotFound):
        store.remove_commit(tmp_path, "nope", "b")
    store.remove_commit(tmp_path, "p", "c")  # a pending commit can be removed too
    assert store.read_place(tmp_path, "p")["commits"][0]["name"] == "b"
    assert store.create_place(tmp_path, "q", ["a"])["base"] == "a"  # a removed commit can be adopted again


def test_damaged_manifests_are_skipped_and_never_overwritten(tmp_path: Path) -> None:
    store.create_place(tmp_path, "good")
    folder = tmp_path / "_places"
    good = manifest(tmp_path, "good")
    damaged = {
        "notjson": "{oops",
        "alist": "[]",
        "renamed": json.dumps({**good, "place": "someone-else"}),
        "dups": json.dumps({**good, "place": "dups", "commits": ["a", "a"]}),
        "badname": json.dumps({**good, "place": "badname", "commits": ["../x"]}),
        "nocreated": json.dumps({"place": "nocreated", "commits": []}),
        "notlist": json.dumps({**good, "place": "notlist", "commits": "a"}),
    }
    for name, text in damaged.items():
        (folder / f"{name}.json").write_text(text)
    (folder / "Upper.json").write_text(json.dumps({**good, "place": "Upper"}))
    (folder / ".good.json.tmp-1-abc").write_text(json.dumps(good))
    (folder / "good.txt").write_text(json.dumps(good))
    (folder / "dir.json").mkdir()
    assert [p["place"] for p in store.list_places(tmp_path)] == ["good"]
    for name in damaged:
        with pytest.raises(NotFound, match="damaged"):
            store.read_place(tmp_path, name)
        with pytest.raises(NotFound):
            store.add_commit(tmp_path, name, "new")
        with pytest.raises(NotFound):
            store.remove_commit(tmp_path, name, "a")
        with pytest.raises(Conflict):
            store.create_place(tmp_path, name)
        assert (folder / f"{name}.json").read_text() == damaged[name]
    assert store.place_of(tmp_path, "a") is None  # "dups" is damaged, so "a" has no place


def test_read_place_lists_diffs_between_its_commits_in_manifest_order(tmp_path: Path) -> None:
    for name in ("m", "b", "z", "outside"):
        make_commit(tmp_path, name)
    store.create_place(tmp_path, "p", ["m", "b", "z"])
    make_diff(tmp_path, "m", "b", ply=True)
    make_diff(tmp_path, "b", "z", status="no_diff", reason="poor alignment", counts=None)
    make_diff(tmp_path, "m", "z")
    make_diff(tmp_path, "z", "m")  # newer before older in the manifest: not one of the place's diffs
    make_diff(tmp_path, "m", "outside")
    (tmp_path / "_diffs" / "m__b" / "newer_aligned.ply").write_bytes(b"")
    detail = store.read_place(tmp_path, "p")
    assert [(d["older"], d["newer"]) for d in detail["diffs"]] == [("m", "b"), ("m", "z"), ("b", "z")]
    assert detail["diffs"][0] == {
        "older": "m",
        "newer": "b",
        "status": "diff",
        "reason": None,
        "seconds": 12.5,
        "has_ply": True,
        "counts": COUNTS,
        "repeat_before": None,
    }
    assert detail["diffs"][2]["counts"] == dict.fromkeys(COUNTS)
    assert detail["diffs"][2]["reason"] == "poor alignment"
    assert detail["diffs"][1]["has_ply"] is False
    (tmp_path / "_diffs" / "m__z" / "report.json").write_text("{broken")
    assert [(d["older"], d["newer"]) for d in store.read_place(tmp_path, "p")["diffs"]] == [("m", "b"), ("b", "z")]


def test_concurrent_adds_lose_no_update(tmp_path: Path) -> None:
    store.create_place(tmp_path, "p")
    names = [f"c{i:02d}" for i in range(16)]
    errors: list[BaseException] = []

    def add(name: str) -> None:
        try:
            store.add_commit(tmp_path, "p", name)
        except BaseException as exc:  # pragma: no cover - reported below
            errors.append(exc)

    threads = [threading.Thread(target=add, args=(n,)) for n in names]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errors == []
    assert sorted(manifest(tmp_path, "p")["commits"]) == names


# --- commits -------------------------------------------------------------------------------------


def test_commit_summary_without_a_report_is_pending(tmp_path: Path) -> None:
    pending = {
        "name": "c",
        "place": None,
        "status": "pending",
        "has_splat": False,
        "has_view": False,
        **dict.fromkeys(SUMMARY_KEYS[5:]),
    }
    assert store.commit_summary(tmp_path, "c") == pending  # no folder at all
    (tmp_path / "c" / "splat").mkdir(parents=True)
    (tmp_path / "c" / "splat" / "clean.ply").write_bytes(b"ply\n")
    assert store.commit_summary(tmp_path, "c") == pending  # a splat without a report
    for text in ("{not json", "[1, 2]", "\xff"):
        (tmp_path / "c" / "report.json").write_text(text, encoding="latin-1")
        assert store.commit_summary(tmp_path, "c") == pending


def test_commit_summary_reads_the_report(tmp_path: Path) -> None:
    failure = {"stage": "cameras", "description": "too few images"}
    make_commit(tmp_path, "c", "failed", failure=failure, cleaned_gaussians=None)
    s = store.commit_summary(tmp_path, "c")
    assert list(s) == SUMMARY_KEYS
    assert (s["status"], s["failure"], s["has_splat"], s["cleaned_gaussians"]) == ("failed", failure, False, None)
    atomic_write_json(tmp_path / "c" / "report.json", {"commit_name": "c", "status": None, "run_id": "r1"})
    s = store.commit_summary(tmp_path, "c")
    assert (s["status"], s["run_id"], s["video_name"], s["finished_at"]) == ("pending", "r1", None, None)


def test_list_commits_merges_folders_and_place_commits(tmp_path: Path) -> None:
    assert store.list_commits(tmp_path / "missing") == []
    make_commit(tmp_path, "done", splat=True)
    make_commit(tmp_path, "inplace", "failed")
    store.create_place(tmp_path, "p")
    store.add_commit(tmp_path, "p", "pending-1")
    atomic_write_json(tmp_path / "_places" / "p.json", {**manifest(tmp_path, "p"), "commits": ["pending-1", "inplace"]})
    (tmp_path / "noreport").mkdir()
    (tmp_path / "broken").mkdir()
    (tmp_path / "broken" / "report.json").write_text("{")
    make_commit(tmp_path, "Upper")
    (tmp_path / "_diffs").mkdir()
    (tmp_path / "_diffs" / "report.json").write_text("{}")
    (tmp_path / "file").write_text("")
    got = store.list_commits(tmp_path)
    assert [c["name"] for c in got] == ["done", "inplace", "pending-1"]
    assert [(c["place"], c["status"], c["has_splat"]) for c in got] == [
        (None, "completed", True),
        ("p", "failed", False),
        ("p", "pending", False),
    ]
    assert got[0] == store.commit_summary(tmp_path, "done")


def test_commit_report_fills_reused_step_seconds(tmp_path: Path) -> None:
    steps = {
        "frames": {"ran": False, "reused": True, "seconds": None},
        "cameras": {"ran": False, "reused": True, "seconds": None},
        "train": {"ran": True, "reused": False, "seconds": 316.0},
        "clean": {"ran": False, "reused": False, "seconds": None},
    }
    folder = make_commit(tmp_path, "c", steps=steps)
    reports = folder / "reports"
    atomic_write_json(reports / "frames.json", {"step": "frames", "seconds": 14.3})
    atomic_write_json(reports / "train.json", {"step": "train", "seconds": 1.0, "counts": {"loss_log": [[0, 0.49]]}})
    cameras = {"seconds": 310.1, "counts": {"solve_check": {"dropped_names": ["x.jpg"]}}}
    atomic_write_json(reports / "cameras.json", cameras)
    (reports / "clean.json").write_text("{broken")
    r = store.commit_report(tmp_path, "c")
    assert r["steps"] == {
        "frames": {"ran": False, "reused": True, "seconds": 14.3, "from_earlier_run": True},
        "cameras": {"ran": False, "reused": True, "seconds": 310.1, "from_earlier_run": True},
        "train": {"ran": True, "reused": False, "seconds": 316.0},
        "clean": {"ran": False, "reused": False, "seconds": None},
        "check": {},
    }
    assert r["loss_log"] == [[0, 0.49]]
    assert r["dropped_names"] == ["x.jpg"]
    assert r["status"] == "completed" and r["video_name"] == "c.mp4"
    assert r["has_splat"] is False
    (folder / "splat").mkdir()
    (folder / "splat" / "clean.ply").write_bytes(b"ply\n")
    assert store.commit_report(tmp_path, "c")["has_splat"] is True
    assert store.commit_report(tmp_path, "c")["has_view"] is False


def test_viewing_copies_are_offered_only_when_fresh_and_served(tmp_path: Path) -> None:
    """T19: splat/clean.sog and the diff's .sog copies are served, and offered (has_view,
    view_files) only when not older than their PLY."""
    import os

    make_commit(tmp_path, "c", splat=True)
    ply = tmp_path / "c" / "splat" / "clean.ply"
    sog = ply.with_suffix(".sog")
    sog.write_bytes(b"PK")
    assert store.commit_summary(tmp_path, "c")["has_view"] is True
    assert store.commit_file(tmp_path, "c", "splat/clean.sog") == sog.resolve()
    stamp = ply.stat().st_mtime_ns
    os.utime(sog, ns=(stamp - 10**9, stamp - 10**9))  # a copy of an earlier splat
    assert store.commit_report(tmp_path, "c")["has_view"] is False
    d = make_diff(tmp_path, "a", "b", ply=True)
    (d / "diff.sog").write_bytes(b"PK")
    assert store.diff_report(tmp_path, "a", "b")["view_files"] == ["diff.sog"]
    assert store.diff_file(tmp_path, "a", "b", "diff.sog") == (d / "diff.sog").resolve()
    with pytest.raises(NotFound):
        store.diff_file(tmp_path, "a", "b", "older_shown.sog")


def test_diff_report_lists_the_check_sheets(tmp_path: Path) -> None:
    d = make_diff(tmp_path, "a", "b")
    assert store.diff_report(tmp_path, "a", "b")["views"] == []
    views = d / "views"
    views.mkdir()
    for name in ("001595.png", "000087.png", "notes.txt", "x.png", "1.PNG"):
        (views / name).write_bytes(b"png")
    (views / "000123.png").mkdir()  # a folder, not a sheet
    assert store.diff_report(tmp_path, "a", "b")["views"] == ["000087.png", "001595.png"]
    assert "views" not in json.loads((d / "report.json").read_text())  # the file itself is not changed


def test_legacy_diff_reports_hide_sheets_from_an_earlier_run(tmp_path: Path) -> None:
    d = make_diff(tmp_path, "a", "b")
    old_view = d / "views" / "1.png"
    old_view.parent.mkdir()
    old_view.write_bytes(b"old")
    before = (d / "report.json").stat().st_mtime_ns - 10**9
    os.utime(old_view, ns=(before, before))
    assert store.diff_report(tmp_path, "a", "b")["views"] == []
    with pytest.raises(NotFound):
        store.diff_file(tmp_path, "a", "b", "views/1.png")


@pytest.mark.parametrize(
    ("status", "published", "visible"),
    [("diff", ["2.png", "3.png", "../1.png"], ["2.png"]), ("diff", [], []), ("no_diff", ["2.png"], [])],
)
def test_only_check_sheets_published_for_the_current_diff_are_served(
    tmp_path: Path, status: str, published: list[str], visible: list[str]
) -> None:
    d = make_diff(tmp_path, "a", "b", status=status, views=published)
    (d / "views").mkdir()
    for name in ("1.png", "2.png"):
        (d / "views" / name).write_bytes(b"png")
    assert store.diff_report(tmp_path, "a", "b")["views"] == visible
    with pytest.raises(NotFound):
        store.diff_file(tmp_path, "a", "b", "views/1.png")
    if visible:
        assert store.diff_file(tmp_path, "a", "b", "views/2.png") == (d / "views" / "2.png").resolve()
    else:
        with pytest.raises(NotFound):
            store.diff_file(tmp_path, "a", "b", "views/2.png")


def test_commit_report_without_step_reports_and_missing(tmp_path: Path) -> None:
    make_commit(tmp_path, "c", steps=None)
    r = store.commit_report(tmp_path, "c")
    assert r["steps"] == {step: {} for step in STEPS}
    assert (r["loss_log"], r["dropped_names"]) == (None, None)
    atomic_write_json(tmp_path / "c" / "reports" / "cameras.json", {"counts": {"solve_check": []}})
    atomic_write_json(tmp_path / "c" / "reports" / "train.json", {"counts": None})
    r = store.commit_report(tmp_path, "c")
    assert (r["loss_log"], r["dropped_names"]) == (None, None)
    with pytest.raises(NotFound):
        store.commit_report(tmp_path, "nope")
    (tmp_path / "broken").mkdir()
    (tmp_path / "broken" / "report.json").write_text("{")
    with pytest.raises(NotFound):
        store.commit_report(tmp_path, "broken")


def test_commit_sparse(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    model = synthetic_model(["b.jpg", "a.jpg", "c.jpg"], 32, 24, n_points=7, model_id=1)
    write_model(tmp_path / "c" / "scene" / "sparse" / "0", model)
    s = store.commit_sparse(tmp_path, "c")
    assert list(s) == ["points", "colors", "cameras", "forward", "up", "names", "total_points"]
    assert s["names"] == ["a.jpg", "b.jpg", "c.jpg"]
    assert s["total_points"] == 7
    assert s["points"] == np.round(model.points3d.xyz, 4).ravel().tolist()
    assert s["colors"] == model.points3d.rgb.ravel().tolist()
    # synthetic poses: identity rotation, t = (-0.05 k, 0, 0) for image k, so the centre is (0.05 k, 0, 0)
    assert np.allclose(np.reshape(s["cameras"], (3, 3)), [[0.05, 0, 0], [0, 0, 0], [0.1, 0, 0]])
    assert np.allclose(np.reshape(s["forward"], (3, 3)), [[0, 0, 1]] * 3)
    assert np.allclose(np.reshape(s["up"], (3, 3)), [[0, -1, 0]] * 3)
    json.dumps(s, allow_nan=False)

    monkeypatch.setattr(store, "MAX_POINTS", 3)
    capped = store.commit_sparse(tmp_path, "c")
    assert len(capped["points"]) == 9 and len(capped["colors"]) == 9 and capped["total_points"] == 7
    assert capped == store.commit_sparse(tmp_path, "c")  # fixed seed
    rows = {tuple(p) for p in np.round(model.points3d.xyz, 4).tolist()}
    assert {tuple(p) for p in np.reshape(capped["points"], (3, 3)).tolist()} <= rows


def test_commit_sparse_not_found(tmp_path: Path) -> None:
    with pytest.raises(NotFound):
        store.commit_sparse(tmp_path, "c")
    make_commit(tmp_path, "c")
    sparse = tmp_path / "c" / "scene" / "sparse" / "0"
    write_model(sparse, synthetic_model(["a.jpg"], 32, 24, n_points=3, model_id=1))
    (sparse / "images.bin").unlink()
    with pytest.raises(NotFound):
        store.commit_sparse(tmp_path, "c")


ALLOWED_COMMIT_FILES = [
    "splat/clean.ply",
    "scene/images/000001.jpg",
    "scene/images/a_b-c.jpeg",
    "scene/images/0.png",
    "frames/000042.jpg",
    "frames/x.png",
    *[f"reports/{step}.json" for step in STEPS],
]
REFUSED_COMMIT_FILES = [
    "",
    "report.json",
    "splat/trained.ply",
    "splat/clean.PLY",
    "SPLAT/clean.ply",
    "/splat/clean.ply",
    "./splat/clean.ply",
    "splat//clean.ply",
    "splat/clean.ply/",
    "splat\\clean.ply",
    "scene/sparse/0/images.bin",
    "scene/images/a.JPG",
    "scene/images/a.gif",
    "scene/images/sub/a.jpg",
    "scene/images/../../report.json",
    "scene/images/.hidden.jpg",
    "scene/images/.jpg",
    "frames/../report.json",
    "frames/a.jpg\n",
    "match/000001.jpg",
    "logs/ffmpeg.log",
    "reports/probe.json",
    "reports/Train.json",
    "reports/train.json/x",
    "reports/../report.json",
]


def test_commit_file_allow_list(tmp_path: Path) -> None:
    folder = make_commit(tmp_path, "c")
    for rel in ALLOWED_COMMIT_FILES + ["report.json", "splat/trained.ply", "scene/images/a.JPG", "logs/ffmpeg.log"]:
        (folder / rel).parent.mkdir(parents=True, exist_ok=True)
        (folder / rel).write_bytes(b"x")
    for rel in ALLOWED_COMMIT_FILES:
        assert store.commit_file(tmp_path, "c", rel) == (folder / rel).resolve()
    for rel in REFUSED_COMMIT_FILES:
        with pytest.raises(NotFound):
            store.commit_file(tmp_path, "c", rel)
    with pytest.raises(NotFound):
        store.commit_file(tmp_path, "c", None)  # type: ignore[arg-type]
    with pytest.raises(NotFound):
        store.commit_file(tmp_path, "c", "frames/missing.jpg")
    with pytest.raises(NotFound):
        store.commit_file(tmp_path, "nope", "splat/clean.ply")


def test_commit_file_symlink_outside_is_forbidden(tmp_path: Path) -> None:
    root = tmp_path / "outputs"
    folder = make_commit(root, "c")
    outside = tmp_path / "secret"
    outside.mkdir()
    (outside / "x.ply").write_bytes(b"secret")
    (outside / "000001.jpg").write_bytes(b"secret")
    (folder / "splat").mkdir()
    (folder / "splat" / "clean.ply").symlink_to(outside / "x.ply")
    (folder / "frames").symlink_to(outside, target_is_directory=True)
    (folder / "reports").mkdir()
    (folder / "reports" / "train.json").symlink_to(folder / "report.json")  # inside the folder: fine
    with pytest.raises(Forbidden):
        store.commit_file(root, "c", "splat/clean.ply")
    with pytest.raises(Forbidden):
        store.commit_file(root, "c", "frames/000001.jpg")
    assert store.commit_file(root, "c", "reports/train.json") == (folder / "report.json").resolve()


# --- diffs ---------------------------------------------------------------------------------------


def test_diff_summary_and_report(tmp_path: Path) -> None:
    d = make_diff(tmp_path, "a", "b", ply=True, counts={**COUNTS, "older_gaussians": 9})
    assert store.diff_summary(tmp_path, "a", "b") == {
        "older": "a",
        "newer": "b",
        "status": "diff",
        "reason": None,
        "seconds": 12.5,
        "has_ply": True,
        "counts": COUNTS,
        "repeat_before": None,
    }
    assert store.diff_report(tmp_path, "a", "b") == {
        **json.loads((d / "report.json").read_text()),
        "views": [],
        "view_files": [],
    }
    make_diff(tmp_path, "a", "c", status="no_diff", reason="too little overlap", counts={"added": 1})
    s = store.diff_summary(tmp_path, "a", "c")
    assert (s["status"], s["reason"], s["has_ply"]) == ("no_diff", "too little overlap", False)
    assert s["counts"] == {**dict.fromkeys(COUNTS), "added": 1}
    for older, newer in [("b", "a"), ("a", "z")]:
        for call in (store.diff_summary, store.diff_report):
            with pytest.raises(NotFound):
                call(tmp_path, older, newer)
    (d / "report.json").write_text("{")
    with pytest.raises(NotFound):
        store.diff_summary(tmp_path, "a", "b")
    for older, newer in [("a", "a"), ("A", "b"), ("a", "../b"), ("a", None)]:
        for call in (store.diff_summary, store.diff_report):
            with pytest.raises(BadRequest):
                call(tmp_path, older, newer)
        with pytest.raises(BadRequest):
            store.diff_file(tmp_path, older, newer, "diff.ply")


def test_list_diffs_takes_names_from_the_report_fields(tmp_path: Path) -> None:
    assert store.list_diffs(tmp_path) == []
    # A folder an older pipeline wrote for ("a__x", "b"): it could equally be ("a", "x__b"), so names
    # holding "__" are never diffed now (pipeline.paths.diff_dir) and the folder is skipped.
    make_diff(tmp_path, "a__x", "b", folder="a__x__b")
    make_diff(tmp_path, "a", "zz")
    make_diff(tmp_path, "a_", "b")  # folder "a___b" sorts before "a__zz", the pair after ("a", "zz")
    make_diff(tmp_path, "c", "d", status="no_diff", counts=None)
    for older, newer in [("z9", "a"), ("b", "a"), ("a", "b"), ("0", "1")]:
        make_diff(tmp_path, older, newer)
    make_diff(tmp_path, "q", "p", folder="p__q")  # names that do not match their folder
    make_diff(tmp_path, "e", "e")  # the same commit twice
    make_diff(tmp_path, "g", None, folder="g__h")
    (tmp_path / "_diffs" / "e__f").mkdir()
    (tmp_path / "_diffs" / "e__f" / "report.json").write_text("{")
    (tmp_path / "_diffs" / "g__i").mkdir()
    (tmp_path / "_diffs" / "notes.txt").write_text("")
    got = store.list_diffs(tmp_path)
    assert [(d["older"], d["newer"]) for d in got] == [
        ("0", "1"),
        ("a", "b"),
        ("a", "zz"),
        ("a_", "b"),
        ("b", "a"),
        ("c", "d"),
        ("z9", "a"),
    ]
    assert got[5]["counts"] == dict.fromkeys(COUNTS)
    (tmp_path / "_diffs" / "a__x__b" / "diff.ply").write_bytes(b"x")
    for older, newer in [("a__x", "b"), ("a", "x__b")]:
        for call in (store.diff_summary, store.diff_report):
            with pytest.raises(BadRequest, match="__"):
                call(tmp_path, older, newer)
        with pytest.raises(BadRequest, match="__"):
            store.diff_file(tmp_path, older, newer, "diff.ply")


def test_a_place_with_a_double_underscore_commit_lists_no_diff_for_it(tmp_path: Path) -> None:
    for name in ("a", "b__c", "d"):
        make_commit(tmp_path, name)
    store.create_place(tmp_path, "desk", ["a", "b__c", "d"])
    make_diff(tmp_path, "a", "d")
    make_diff(tmp_path, "a", "b__c", folder="a__b__c")
    assert [(x["older"], x["newer"]) for x in store.read_place(tmp_path, "desk")["diffs"]] == [("a", "d")]


def test_diff_file_allow_list(tmp_path: Path) -> None:
    d = make_diff(tmp_path, "a", "b")
    allowed = [*DIFF_FILES, "views/000087.png", "views/1.png"]
    refused = [
        "",
        "report.json",
        "diff.json",
        "registration.json",
        "placed.json",
        "DIFF.PLY",
        "diff.ply/",
        "/diff.ply",
        "views/a.png",
        "views/1.jpg",
        "views/1.PNG",
        "views/",
        "views/.png",
        "views/1.png/x",
        "views/../report.json",
        "views/\u0661.png",  # an Arabic-Indic digit is not [0-9]
        "views/sub/1.png",
    ]
    (d / "views").mkdir()
    for rel in allowed + ["diff.json", "views/a.png", "views/1.jpg"]:
        (d / rel).write_bytes(b"x")
    for rel in allowed:
        assert store.diff_file(tmp_path, "a", "b", rel) == (d / rel).resolve()
    for rel in refused:
        with pytest.raises(NotFound):
            store.diff_file(tmp_path, "a", "b", rel)
    with pytest.raises(NotFound):
        store.diff_file(tmp_path, "a", "b", "views/2.png")
    outside = tmp_path / "elsewhere.png"
    outside.write_bytes(b"x")
    (d / "views" / "3.png").symlink_to(outside)
    with pytest.raises(Forbidden):
        store.diff_file(tmp_path, "a", "b", "views/3.png")


# --- uploads -------------------------------------------------------------------------------------


def test_upload_path(tmp_path: Path) -> None:
    root = tmp_path / "outputs"
    for ext in VIDEO_EXTENSIONS:
        assert store.upload_path(root, "c-1", ext) == root / "_uploads" / "c-1" / f"video{ext}"
    for ext in (".MP4", ".avi", "mp4", "", ".mp4 ", "/../x.mp4", ".mp4/x", None):
        with pytest.raises(BadRequest):
            store.upload_path(root, "c-1", ext)  # type: ignore[arg-type]
    assert not root.exists()


# --- properties ----------------------------------------------------------------------------------

NAMES = st.from_regex(r"[a-z0-9][a-z0-9_-]{0,63}", fullmatch=True)


@given(place=NAMES, commit=NAMES)
def test_accepted_names_round_trip_through_create_and_read(place: str, commit: str) -> None:
    assert COMMIT_NAME.fullmatch(place) and COMMIT_NAME.fullmatch(commit)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        make_commit(root, commit)
        created = store.create_place(root, place, [commit])
        detail = store.read_place(root, place)
        assert detail == created
        assert (detail["place"], detail["base"]) == (place, commit)
        assert [(c["name"], c["place"], c["status"]) for c in detail["commits"]] == [(commit, place, "completed")]
        assert [p["place"] for p in store.list_places(root)] == [place]
        assert store.place_of(root, commit) == place


@given(name=st.text(max_size=70).filter(lambda s: COMMIT_NAME.fullmatch(s) is None))
def test_refused_names_write_nothing(name: str) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        with pytest.raises(BadRequest):
            store.create_place(root, name)
        with pytest.raises(BadRequest):
            store.upload_path(root, name, ".mp4")
        assert tree(root) == []
