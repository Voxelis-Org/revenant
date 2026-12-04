"""Build the desk viewer data with uv run python scripts/export_home_demo.py.

Pass --bedroom for the December 3 wall-refinement run on the Showcase page. Both exports
copy previously generated SOG files and read solved cameras from outputs/ without starting Modal:

  regions.json   the diff's regions with plain labels where a check sheet shows the object
  scene.json     run numbers, world up, start viewpoints and the older capture's camera path

The diff splats are in the older commit's frame, so the older commit's own camera solve gives the
viewpoints.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from pipeline.fsutil import atomic_write_json, sha256_file  # noqa: E402
from pipeline.scene import camera_centres, read_scene  # noqa: E402

FILES = {"diff": "diff.sog", "before": "older_shown.sog", "after": "newer_aligned.sog"}
TRACK_STOPS = 70  # camera-path stops for "Play capture path", evenly spaced over the older video


@dataclass(frozen=True)
class Demo:
    older: str
    newer: str
    source: Path
    destination: str
    date: str
    viewpoints: tuple[tuple[str, str], ...]
    labels: dict[tuple[str, int], tuple[str, str]]
    modal_app: str | None = None


# Cameras of the older video; the first is where the page starts. 000000 sees all four named
# regions; 000162 and 001605 are check sheets (DIFF/views/).
DESK = Demo(
    older="desk-a-20261204",
    newer="desk-b-20261204",
    source=REPO / "outputs",
    destination="live",
    date="2026-12-04",
    viewpoints=(
        ("000000.jpg", "Whole drawer"),
        ("000162.jpg", "Oil bottle"),
        ("001605.jpg", "Booklet"),
        ("001341.jpg", "MOTI box"),
    ),
    # Compared with the check sheets and older frames 001028 and 001472.
    labels={
        ("removed", 7725): ("MOTI box", "The red MOTI soap box that sat on the jar at the left."),
        ("removed", 7034): ("Oil bottle", "The amber bottle that stood between the two roll-ons."),
        ("removed", 6351): ("Booklet", "The yellow booklet at the back of the drawer."),
        ("added", 3294): (
            "Face-wash box (moved)",
            "The face-wash box, moved a little between the videos: green where it now stands.",
        ),
    },
    modal_app="ap-6ThrTnnq4rNFtTBm7jGnYu",  # diff log in outputs/_desk-20261204
)
BEDROOM = Demo(
    older="capture-0653-20261203",
    newer="capture-0660-20261203",
    source=REPO / "outputs" / "_wall-refinement-20261203",
    destination="bedroom",
    date="2026-12-03",
    viewpoints=(
        ("002620.jpg", "Pillows and bed"),
        ("000101.jpg", "Laptop and table"),
        ("002112.jpg", "Bedside corner"),
    ),
    # Region centres were projected into these cameras and checked against the before, after and diff panels.
    labels={
        ("removed", 13564): (
            "Open laptop and tabletop",
            "The laptop was open in the first capture and shut in the second.",
        ),
        ("removed", 3361): ("Pillows (earlier position)", "Red marks where the pillows were before being rearranged."),
        ("removed", 1646): ("Bag by the bed", "The bag by the curtain is absent in the later capture."),
        ("added", 4708): ("Pillows (later position)", "Green marks where the pillows are in the later capture."),
    },
)


def _helpers():
    spec = importlib.util.spec_from_file_location("export_web_splat", REPO / "scripts" / "export_web_splat.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def track(scene_dir: Path, look_depth: float) -> list[dict]:
    scene = read_scene(scene_dir)
    order = sorted(range(len(scene.names)), key=lambda i: scene.names[i])
    picks = [order[round(k)] for k in np.linspace(0, len(order) - 1, min(TRACK_STOPS, len(order)))]
    centres = camera_centres(scene.world_to_cam)
    out = []
    for i in picks:
        forward = scene.world_to_cam[i][2, :3]
        frame = Path(scene.names[i]).stem
        out.append(
            {
                "frame": frame,
                "label": f"Frame {frame}",
                "p": [round(float(v), 4) for v in centres[i]],
                "look": [round(float(v), 4) for v in centres[i] + look_depth * forward],
            }
        )
    return out


def export(demo: Demo) -> None:
    helpers = _helpers()
    diff_dir = demo.source / "_diffs" / f"{demo.older}__{demo.newer}"
    diff = json.loads((diff_dir / "diff.json").read_text())
    report = json.loads((diff_dir / "report.json").read_text())
    regions = helpers.regions_json(demo.older, demo.newer, diff)
    unnamed = {"removed": 0, "added": 0, "appearance": 0}
    for region in regions["regions"]:
        label = demo.labels.get((region["kind"], region["gaussians"]))
        if label:
            region["label"], region["note"], region["named"] = *label, True
        else:
            unnamed[region["kind"]] = unnamed.get(region["kind"], 0) + 1
            region["label"] = f"Unidentified {region['kind']} region {unnamed[region['kind']]}"
            region["note"] = "No object identified in the check sheets; it may be a reconstruction artifact."
            region["named"] = False
    out = REPO / "web" / "demo" / demo.destination
    out.mkdir(parents=True, exist_ok=True)
    files = {}
    for mode, name in FILES.items():
        target = out / f"{mode}.sog"
        shutil.copyfile(diff_dir / name, target)
        files[mode] = {"file": target.name, "bytes": target.stat().st_size, "sha256": sha256_file(target)}
    counts = diff["counts"]
    named = [r for r in regions["regions"] if r.get("named")] or regions["regions"]
    scene_dir = demo.source / demo.older
    cameras = helpers.cameras_json(scene_dir, named, demo.viewpoints)
    scene = {
        "run": {
            "older": demo.older,
            "newer": demo.newer,
            "older_run": report["older_run"],
            "newer_run": report["newer_run"],
            "diff_date": demo.date,
            "modal_app": demo.modal_app,
            "diff_seconds": round(float(report["seconds"]), 1),
            "older_gaussians": counts["older_gaussians"],
            "newer_gaussians": counts["newer_gaussians"],
            "older_views": report["registration"]["older_images"],
            "newer_views": report["registration"]["newer_images"],
            "added": counts["added"],
            "removed": counts["removed"],
            "unfilmed": counts["unfilmed"],
            "same_share": round(float(counts["same_share"]), 4),
            "seen_again_share": round(float(counts["seen_again_share"]), 4),
            "region_counts": counts.get("region_counts"),
        },
        **cameras,
        "track": track(scene_dir / "scene", 1.0),
        "files": files,
    }
    atomic_write_json(out / "regions.json", regions)
    atomic_write_json(out / "scene.json", scene)
    print(f"wrote {out.relative_to(REPO)}: {', '.join(f['file'] for f in files.values())} and two JSON files")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bedroom", action="store_true", help="export the Showcase bedroom comparison")
    export(BEDROOM if parser.parse_args().bedroom else DESK)
    return 0


if __name__ == "__main__":
    sys.exit(main())
