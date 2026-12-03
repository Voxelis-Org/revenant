"""The desk diff on the public homepage (web/demo/index.html): uv run python scripts/export_home_demo.py

Free and local: no Modal. Copies the three SOG viewing copies of the December 4 rerun of the desk
drawer videos through the current pipeline (`desk-a-20261204` -> `desk-b-20261204`, docs/devlog.md)
into web/demo/live/ and writes, from local files only:

  regions.json   the diff's regions with plain labels where a check sheet shows the object
  scene.json     run numbers, world up, start viewpoints and the older capture's camera path

The diff splats are in the older commit's frame, so the older commit's own camera solve gives the
viewpoints.
"""

from __future__ import annotations

import importlib.util
import json
import shutil
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from pipeline.fsutil import atomic_write_json, sha256_file  # noqa: E402
from pipeline.scene import camera_centres, read_scene  # noqa: E402

OLDER, NEWER = "desk-a-20261204", "desk-b-20261204"
DIFF = REPO / "outputs" / "_diffs" / f"{OLDER}__{NEWER}"
SCENE = REPO / "outputs" / OLDER
OUT = REPO / "web" / "demo" / "live"
FILES = {"diff": "diff.sog", "before": "older_shown.sog", "after": "newer_aligned.sog"}
# Cameras of the older video; the first is where the page starts. 000000 sees all four named
# regions; 000162 and 001605 are check sheets (DIFF/views/).
VIEWPOINTS = (
    ("000000.jpg", "Whole drawer"),
    ("000162.jpg", "Oil bottle"),
    ("001605.jpg", "Booklet"),
    ("001341.jpg", "MOTI box"),
)
# Read on 2026-12-04 by projecting each region centre into the older video's cameras and looking
# at the check sheets and at the frames where the centre lands mid-picture (001028, 001472).
# The two regions not listed (1,182 removed, 1,450 added) show no object that clearly changed.
LABELS = {
    ("removed", 7725): ("MOTI box", "The red MOTI soap box that sat on the jar at the left."),
    ("removed", 7034): ("Oil bottle", "The amber bottle that stood between the two roll-ons."),
    ("removed", 6351): ("Booklet", "The yellow booklet at the back of the drawer."),
    ("added", 3294): (
        "Face-wash box (moved)",
        "The face-wash box, moved a little between the videos: green where it now stands.",
    ),
}
TRACK_STOPS = 70  # camera-path stops for "Play capture path", evenly spaced over the older video
MODAL_APP = "ap-6ThrTnnq4rNFtTBm7jGnYu"  # the diff, workspace joshiaarsh4311alt (outputs/_desk-20261204/diff.log)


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


def main() -> int:
    helpers = _helpers()
    diff = json.loads((DIFF / "diff.json").read_text())
    report = json.loads((DIFF / "report.json").read_text())
    regions = helpers.regions_json(OLDER, NEWER, diff)
    unnamed = {"removed": 0, "added": 0, "appearance": 0}
    for region in regions["regions"]:
        label = LABELS.get((region["kind"], region["gaussians"]))
        if label:
            region["label"], region["note"], region["named"] = *label, True
        else:
            unnamed[region["kind"]] = unnamed.get(region["kind"], 0) + 1
            region["label"] = f"Unidentified {region['kind']} region {unnamed[region['kind']]}"
            region["note"] = "No object identified in the check sheets; it may be a reconstruction artifact."
            region["named"] = False
    OUT.mkdir(parents=True, exist_ok=True)
    files = {}
    for mode, name in FILES.items():
        target = OUT / f"{mode}.sog"
        shutil.copyfile(DIFF / name, target)
        files[mode] = {"file": target.name, "bytes": target.stat().st_size, "sha256": sha256_file(target)}
    counts = diff["counts"]
    named = [r for r in regions["regions"] if r.get("named")] or regions["regions"]
    cameras = helpers.cameras_json(SCENE, named, VIEWPOINTS)
    scene = {
        "run": {
            "older": OLDER,
            "newer": NEWER,
            "older_run": report["older_run"],
            "newer_run": report["newer_run"],
            "diff_date": "2026-12-04",
            "modal_app": MODAL_APP,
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
        "track": track(SCENE / "scene", 1.0),
        "files": files,
    }
    atomic_write_json(OUT / "regions.json", regions)
    atomic_write_json(OUT / "scene.json", scene)
    print(f"wrote {OUT.relative_to(REPO)}: {', '.join(f['file'] for f in files.values())} and two JSON files")
    return 0


if __name__ == "__main__":
    sys.exit(main())
