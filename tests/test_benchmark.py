"""Benchmark manifests and comparisons (pipeline/benchmark.py) on small synthetic run folders.

Every number here is made up for the test; nothing is measured.
"""

from __future__ import annotations

import dataclasses
import json
import zlib
from pathlib import Path

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from infra.modal.trainer import holdout_views
from pipeline import benchmark as bm
from pipeline.colmap_io import read_cameras, read_images, read_model, write_model
from tests.fakes import synthetic_model

VIDEO_A = "a" * 64
VIDEO_B = "b" * 64
NAMES = [f"{i:06d}.jpg" for i in range(0, 200, 10)]  # 20 images


def write_run(
    root: Path,
    name: str,
    *,
    video: str = VIDEO_A,
    scores: dict | None | str = "default",
    every: int = 8,
    names: list[str] = NAMES,
    width: int = 64,
    settings: dict | None = None,
    scene: bool = True,
    train: bool = True,
    simulated: bool = False,
    run_id: str | None = None,
    preset: str | None = None,
    train_images: int | None = None,
) -> Path:
    """A finished run folder as Revenant writes it. `scores=None` means held-out scoring was off;
    `scores="absent"` writes a train.json from before held-out scoring existed."""
    run = root / name
    (run / "reports").mkdir(parents=True)
    run_id = run_id or f"20261201-000000-{zlib.crc32(name.encode()) % 0xFFFFFF:06x}"
    report = {
        "commit_name": name,
        "video_name": "clip.mov",
        "video_sha256": video,
        "status": "completed",
        "simulated": simulated,
        "run_id": run_id,
        "run_ids": [run_id],
        "duration_s": 20.0,
        "decoded_frames": 600,
        "selected_frames": len(names),
        "placed_images": len(names),
        "kept_images": len(names),
        "artifact": {"path": "splat/clean.ply", "sha256": "c" * 63 + name[-1], "gaussians": 1000},
        "started_at": "2026-12-01T00:00:00Z",
        "finished_at": "2026-12-01T00:10:00Z",
    }
    if preset is not None:
        report["preset"] = preset
        report["train_options"] = []
    (run / "report.json").write_text(json.dumps(report))
    frames = {
        "step": "frames",
        "status": "success",
        "video_sha256": video,
        "settings": {"frame_cap": 150, "windows_per_second": 15},
        "counts": {"probe": {"duration_s": 20.0, "width": 1920, "height": 1080, "fps": 30.0, "rotation": 0}},
    }
    (run / "reports" / "frames.json").write_text(json.dumps(frames))
    cameras = {
        "step": "cameras",
        "status": "success",
        "settings": {"colmap_version": "4.2.1", "camera_model": "OPENCV", "sequential_overlap": 25},
        "counts": {"mapper_used": "global_mapper", "scene_images": len(names)},
        "versions": {"colmap": "4.2.1"},
    }
    (run / "reports" / "cameras.json").write_text(json.dumps(cameras))
    if train:
        counts = {
            "strategy": "mcmc",
            "steps": 15000,
            "reached_steps": 15000,
            "stop_reason": "training length",
            "geometry": {"requested": "none", "used": "none"},
            "images": train_images if train_images is not None else len(names),
            "gpu": "fake",
            "run_id": run_id,
        }
        if scores == "default":
            scores = {"psnr": 30.0, "psnr_color_fit": 31.0, "ssim": 0.95}
        if scores != "absent":
            counts["holdout"] = None if scores is None else {"views": len(names) // every, "every": every, **scores}
        train_settings = {"steps": 15000, "exposure_lr": 0.001, "holdout_every": every if scores else 0}
        train_settings.update(settings or {})
        train_report = {
            "step": "train",
            "status": "success",
            "simulated": simulated,
            "video_sha256": video,
            "settings": train_settings,
            "counts": counts,
            "versions": {"gsplat": "1.5.3"},
        }
        (run / "reports" / "train.json").write_text(json.dumps(train_report))
    if scene:
        write_model(run / "scene" / "sparse" / "0", synthetic_model(names, width, 48, model_id=1))
    return run


def compare_runs(base: Path, cand: Path) -> dict:
    return bm.compare(bm.build_entry(base), bm.build_entry(cand))


def test_holdout_indices_match_the_trainer() -> None:
    for count in (0, 1, 7, 8, 20, 149, 150):
        for every in (0, 1, 2, 8, 10):
            assert bm.holdout_indices(count, every) == holdout_views(count, every)


@given(count=st.integers(0, 400), every=st.integers(0, 50))
def test_holdout_indices_property(count: int, every: int) -> None:
    assert bm.holdout_indices(count, every) == holdout_views(count, every)


def test_scene_readers_agree_with_read_model(tmp_path: Path) -> None:
    folder = tmp_path / "m"
    write_model(folder, synthetic_model(NAMES, 64, 48))
    model = read_model(folder)
    assert read_images(folder).names == model.images.names
    np.testing.assert_array_equal(read_images(folder).qvec, model.images.qvec)
    np.testing.assert_array_equal(read_cameras(folder).params[0], model.cameras.params[0])


# --- the manifest ----------------------------------------------------------------------------


def test_entry_records_capture_camera_training_holdout_and_run_ids(tmp_path: Path) -> None:
    run = write_run(tmp_path, "base", run_id="20261201-010101-abcdef", preset="default")
    e = bm.build_entry(run)
    assert e["missing"] == []
    assert e["capture"]["video_sha256"] == VIDEO_A and e["capture"]["width"] == 1920
    assert e["camera"]["camera_model"] == "OPENCV" and e["camera"]["scene_intrinsics"][0]["model"] == "PINHOLE"
    assert len(e["camera"]["solve_sha256"]) == 64 and len(e["camera"]["intrinsics_sha256"]) == 64
    assert e["training"]["settings"]["holdout_every"] == 8 and e["training"]["preset"] == "default"
    assert e["holdout"]["state"] == "scored"
    assert e["holdout"]["names"] == [NAMES[7], NAMES[15]]  # every 8th image from index 7
    assert e["holdout"]["scores"] == {"psnr": 30.0, "psnr_color_fit": 31.0, "ssim": 0.95}
    assert e["run"]["run_id"] == e["run"]["train_run_id"] == "20261201-010101-abcdef"


def test_entry_names_missing_evidence(tmp_path: Path) -> None:
    old = bm.build_entry(write_run(tmp_path, "old", scores="absent"))
    assert old["holdout"]["state"] == "not_recorded"
    assert any("predates held-out scoring" in m["reason"] for m in old["missing"])
    assert old["training"]["preset"] is None  # reports from before presets carry none

    off = bm.build_entry(write_run(tmp_path, "off", scores=None))
    assert off["holdout"]["state"] == "off"
    assert any("holdout_every=0" in m["reason"] for m in off["missing"])

    no_scene = bm.build_entry(write_run(tmp_path, "noscene", scene=False))
    fields = {m["field"] for m in no_scene["missing"]}
    assert {"camera.solve_sha256", "camera.intrinsics_sha256", "holdout.names"} <= fields
    assert no_scene["camera"]["solve_sha256"] is None and no_scene["holdout"]["names"] is None
    assert no_scene["holdout"]["scores"]["psnr"] == 30.0  # scores still copied

    no_train = bm.build_entry(write_run(tmp_path, "notrain", train=False))
    assert any(m["field"] == "reports.train" for m in no_train["missing"])
    assert no_train["holdout"]["state"] == "unknown"

    empty = tmp_path / "empty"
    empty.mkdir()
    e = bm.build_entry(empty)
    assert {"report", "reports.frames", "reports.cameras", "reports.train"} <= {m["field"] for m in e["missing"]}


def test_scene_changed_after_training_is_not_trusted(tmp_path: Path) -> None:
    e = bm.build_entry(write_run(tmp_path, "changed", train_images=19))
    assert e["camera"]["solve_sha256"] is None and e["holdout"]["names"] is None
    assert any("changed after training" in m["reason"] for m in e["missing"])


def test_manifest_round_trip_and_version_check(tmp_path: Path) -> None:
    a = write_run(tmp_path, "base")
    b = write_run(tmp_path, "cand")
    out = tmp_path / "manifest.json"
    assert bm.main(["manifest", f"baseline={a}", str(b), "--out", str(out)]) == 0
    m = bm.load_manifest(out)
    assert m["schema"] == bm.MANIFEST_SCHEMA and m["version"] == 1
    assert [e["label"] for e in m["runs"]] == ["baseline", "cand"]
    bad = dict(m, version=99)
    out.write_text(json.dumps(bad))
    with pytest.raises(ValueError, match="version 99"):
        bm.load_manifest(out)
    with pytest.raises(ValueError, match="duplicate labels"):
        bm.build_manifest([("x", a), ("x", b)])


# --- comparability and comparison --------------------------------------------------------------


def test_comparable_pair_applies_t12_to_raw_and_colour_fit_separately(tmp_path: Path) -> None:
    base = write_run(tmp_path, "base")
    cand = write_run(
        tmp_path,
        "cand",
        scores={"psnr": 32.5, "psnr_color_fit": 32.0, "ssim": 0.96},
        settings={"exposure_lr": 0.0},
    )
    c = compare_runs(base, cand)
    assert c["schema"] == bm.COMPARISON_SCHEMA
    assert c["comparability"]["verdict"] == bm.COMPARABLE
    assert all(ch["state"] == bm.MATCH for ch in c["comparability"]["checks"])
    assert c["scores"]["psnr"]["delta"] == 2.5 and c["scores"]["psnr"]["kind"] == "raw"
    assert c["scores"]["psnr_color_fit"]["delta"] == 1.0 and c["scores"]["psnr_color_fit"]["kind"] == "colour-fitted"
    t12 = c["t12"]
    assert t12["applied"] and t12["results"]["psnr"]["met"] is True
    assert t12["results"]["psnr_color_fit"]["met"] is False
    assert t12["not_assessed"]  # blotches and the owner's side-by-side are never decided here
    assert c["setting_differences"] == [{"key": "exposure_lr", "baseline": 0.001, "candidate": 0.0}]


def test_threshold_is_a_setting(tmp_path: Path) -> None:
    base = write_run(tmp_path, "base")
    cand = write_run(tmp_path, "cand", scores={"psnr": 31.0, "psnr_color_fit": 32.0, "ssim": 0.95})
    c = bm.compare(bm.build_entry(base), bm.build_entry(cand), bm.BenchmarkSettings(t12_min_psnr_gain_db=0.5))
    assert c["t12"]["results"]["psnr"]["met"] is True
    assert dataclasses.is_dataclass(bm.BenchmarkSettings) and bm.BenchmarkSettings().t12_min_psnr_gain_db == 2.0


@pytest.mark.parametrize(
    ("change", "check"),
    [
        ({"video": VIDEO_B}, "same_capture"),
        ({"width": 80}, "same_intrinsics"),
        ({"names": [f"{i:06d}.jpg" for i in range(1, 201, 10)]}, "same_camera"),
        ({"every": 10}, "same_holdout"),
        ({"simulated": True}, "real_runs"),
    ],
)
def test_mismatched_pairs_are_incomparable(tmp_path: Path, change: dict, check: str) -> None:
    base = write_run(tmp_path, "base")
    cand = write_run(tmp_path, "cand", scores={"psnr": 40.0, "psnr_color_fit": 40.0, "ssim": 0.99}, **change)
    c = compare_runs(base, cand)
    states = {ch["name"]: ch["state"] for ch in c["comparability"]["checks"]}
    assert c["comparability"]["verdict"] == bm.INCOMPARABLE
    assert states[check] == bm.MISMATCH
    assert not c["t12"]["applied"] and c["t12"]["results"] == {}
    assert c["scores"]["psnr"]["delta"] is None  # no gain is reported across incomparable runs
    assert c["scores"]["psnr"]["candidate"] == 40.0  # the recorded values stay visible
    assert "incomparable" in c["scores"]["psnr"]["delta_note"]


def test_holdout_mismatch_counts_shared_images(tmp_path: Path) -> None:
    other = [*NAMES[:10], *[f"{i:06d}.jpg" for i in range(101, 201, 10)]]
    c = compare_runs(write_run(tmp_path, "base"), write_run(tmp_path, "cand", names=other))
    holdout = next(ch for ch in c["comparability"]["checks"] if ch["name"] == "same_holdout")
    assert holdout["state"] == bm.MISMATCH and "1 of 2 held-out images shared" in holdout["detail"]


@pytest.mark.parametrize(
    ("change", "check"),
    [
        ({"scores": "absent"}, "same_holdout"),
        ({"scores": None}, "same_holdout"),
        ({"scene": False}, "same_camera"),
        ({"train": False}, "finished"),
    ],
)
def test_incomplete_pairs_lack_evidence(tmp_path: Path, change: dict, check: str) -> None:
    c = compare_runs(write_run(tmp_path, "base"), write_run(tmp_path, "cand", **change))
    states = {ch["name"]: ch["state"] for ch in c["comparability"]["checks"]}
    assert c["comparability"]["verdict"] == bm.INSUFFICIENT
    assert states[check] == bm.UNKNOWN
    assert bm.MISMATCH not in states.values()
    assert not c["t12"]["applied"]
    assert c["missing"]["candidate"]


def test_same_run_twice_warns(tmp_path: Path) -> None:
    run = write_run(tmp_path, "base")
    c = compare_runs(run, run)
    assert c["comparability"]["verdict"] == bm.COMPARABLE
    assert any("same training run" in w for w in c["comparability"]["warnings"])


def test_markdown_labels_unavailable_values(tmp_path: Path) -> None:
    c = compare_runs(write_run(tmp_path, "base"), write_run(tmp_path, "cand", scores=None))
    text = bm.render_markdown(c)
    assert "**Evidence: insufficient evidence**" in text
    assert "| psnr | raw | 30.000 dB | unavailable | unavailable (no held-out psnr for the candidate) |" in text
    assert "| psnr_color_fit | colour-fitted |" in text
    assert "Not applied: evidence is insufficient_evidence." in text
    assert "held-out scoring was off (holdout_every=0)" in text


def test_cli_compare_writes_both_forms_and_strict_exit(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    base = write_run(tmp_path, "base")
    good = write_run(tmp_path, "good", scores={"psnr": 33.0, "psnr_color_fit": 33.5, "ssim": 0.97})
    other = write_run(tmp_path, "other", video=VIDEO_B)
    js, md = tmp_path / "c.json", tmp_path / "c.md"
    assert bm.main(["compare", str(base), str(good), "--json", str(js), "--markdown", str(md), "--strict"]) == 0
    result = json.loads(js.read_text())
    assert result["comparability"]["verdict"] == "comparable" and result["t12"]["results"]["psnr"]["met"] is True
    assert "- psnr (raw): gain +3.000 dB, met" in md.read_text()
    assert "- psnr_color_fit (colour-fitted): gain +2.500 dB, met" in md.read_text()
    assert bm.main(["compare", str(base), str(other), "--strict"]) == 2
    assert "Evidence: incomparable" in capsys.readouterr().out

    manifest = tmp_path / "m.json"
    assert bm.main(["manifest", f"b={base}", f"g={good}", "--out", str(manifest)]) == 0
    assert bm.main(["compare", "b", "g", "--manifest", str(manifest), "--strict"]) == 0
    assert bm.main(["compare", "b", "nope", "--manifest", str(manifest)]) == 1
    capsys.readouterr()
    assert bm.main(["inspect", str(manifest), str(other)]) == 0
    out = capsys.readouterr().out
    assert "holdout scored, every 8, views 2" in out and "other" in out
