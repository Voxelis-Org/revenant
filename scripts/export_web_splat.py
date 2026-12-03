"""Draft files for the 3D demo: REVENANT_APPROVED_SPEND=1 uv run python scripts/export_web_splat.py

Runs the Modal app `revenant-export` (infra/modal/export.py) ephemerally on a finished diff whose
PLYs are on the Run_Volume, and writes into the ignored directory outputs/web3d/:

  <prefix>-diff.splat     diff.ply, every tinted (added, removed, appearance, unfilmed) Gaussian kept
  <prefix>-before.splat   older_shown.ply, the older commit without floaters
  <prefix>-after.splat    newer_aligned.ply, the newer commit in the older frame
  <prefix>-regions.json   the diff's regions with plain labels (from the local diff.json)
  <prefix>-scene.json     run provenance, start viewpoints from the older commit's solve, file counts

The PLYs are never read on this Mac (AGENTS.md rule 3); only the local diff.json, report.json
and the older commit's scene/sparse/0 (a few MB) are. If the PLYs are not on the volume the
script stops: it never uploads them. `--meta-only` rewrites the two JSON files without Modal.

Existing .splat files can be replaced with `--overwrite`. Drafts are reviewed in
SuperSplat, and the approved exports go into the demo under their `-redacted.splat` names.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import date
from pathlib import Path, PurePosixPath

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pipeline.fsutil import atomic_write_bytes, atomic_write_json  # noqa: E402
from pipeline.paths import diff_dir, outputs_root  # noqa: E402
from pipeline.scene import camera_centres, read_scene  # noqa: E402
from pipeline.web_splat import ROW_BYTES, WebSplatSettings  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "outputs" / "web3d"
SOURCES = ("diff", "before", "after")  # infra.modal.export.SOURCES names, in that order

# Plain names of the test2-a -> test2-b regions, matched by (kind, Gaussians) so no other diff gets
# them. Found 2026-11-29 by projecting each region centre into cameras 000087 and 000606 of
# test2-a's solve and reading the check sheets outputs/_diffs/test2-a__test2-b/views/000087.png
# and 000606.png: the centres land on the amber oil bottle (between the two roll-ons), the
# booklet (back of the drawer) and the red MOTI box (left); the added one on the face-wash box.
KNOWN_LABELS: dict[tuple[str, str], dict[tuple[str, int], tuple[str, str]]] = {
    ("test2-a", "test2-b"): {
        ("removed", 4717): ("Oil bottle", "The amber bottle that stood between the two roll-ons."),
        ("removed", 4329): ("Booklet", "The yellow booklet at the back of the drawer."),
        ("removed", 3911): ("MOTI box", "The red box that sat on the jar at the left."),
        ("added", 3453): (
            "Face-wash box (moved)",
            "The face-wash box, moved a little between the videos: green where it now stands.",
        ),
    },
}
# Viewpoints: (image name in the older commit's solve, label). The first is where the page starts.
# Both are the cameras of the demo page's flat renders (web/demo: "Overhead" 000606, "Front" 000087);
# 000606 sees all four regions (centres projected 2026-11-29).
VIEWPOINTS = (("000606.jpg", "Overhead (camera 000606)"), ("000087.jpg", "Front (camera 000087)"))


def _round(values: object, digits: int = 4) -> list[float]:
    return [round(float(v), digits) for v in np.asarray(values, dtype=np.float64).ravel()]


def regions_json(older: str, newer: str, diff: dict) -> dict:
    """The diff's regions (kind, Gaussians, centre, size, box) with plain labels where known."""
    known = KNOWN_LABELS.get((older, newer), {})
    out = []
    for i, region in enumerate(diff["counts"].get("regions", [])):
        kind = str(region["kind"])
        label, note = known.get((kind, int(region["gaussians"])), (f"{kind.capitalize()} object", ""))
        out.append(
            {
                "id": i,
                "kind": kind,
                "label": label,
                "note": note,
                "gaussians": int(region["gaussians"]),
                "centre": _round(region["centre"]),
                "size": _round(region["size"]),
                "box_min": _round(region["box_min"]),
                "box_max": _round(region["box_max"]),
            }
        )
    return {"older": older, "newer": newer, "units": "scene units of the older commit's solve", "regions": out}


def world_up(world_to_cam: np.ndarray) -> np.ndarray:
    """The scene's up direction, assuming the phone was held without roll: every camera's x axis
    (image right) is then horizontal, so up is the unit vector most nearly orthogonal to all of
    them (the smallest eigenvector of sum r r^T), signed like the cameras' own up (-y image axis).
    The COLMAP frame is not levelled (no align step yet), so its -y is not up in general."""
    rot = np.asarray(world_to_cam, dtype=np.float64)[:, :3, :3]
    right, up = rot[:, 0], -rot[:, 1]
    _, vectors = np.linalg.eigh(right.T @ right)
    g = vectors[:, 0]
    return g if g @ up.sum(axis=0) >= 0 else -g


def cameras_json(older_root: Path, regions: list[dict], viewpoints: tuple = VIEWPOINTS) -> dict:
    """The world up and real camera poses of the older commit's solve, in the splats' frame (the
    diff is in the older commit's frame; older_shown.ply is that commit's own clean.ply). Each
    viewpoint looks where its camera looked, with the orbit pivot on the view axis at the depth
    of the regions' middle."""
    scene = read_scene(older_root / "scene")
    centres = camera_centres(scene.world_to_cam)
    up = world_up(scene.world_to_cam)
    roll = np.degrees(np.abs(np.arcsin(np.clip(scene.world_to_cam[:, 0, :3] @ up, -1, 1))))
    middle = np.mean([r["centre"] for r in regions], axis=0) if regions else np.zeros(3)
    out = []
    for name, label in viewpoints:
        if name not in scene.names:
            continue
        i = scene.names.index(name)
        forward = scene.world_to_cam[i][2, :3]  # camera +z in the world
        depth = max(0.5, float(forward @ (middle - centres[i])))
        width, height = float(scene.sizes[i, 0]), float(scene.sizes[i, 1])
        fov_x = float(np.degrees(2 * np.arctan(0.5 * width / scene.K[i][0, 0])))
        fov_y = float(np.degrees(2 * np.arctan(0.5 * height / scene.K[i][1, 1])))
        out.append(
            {
                "label": label,
                "image": name,
                "position": _round(centres[i]),
                "look": _round(centres[i] + depth * forward),
                "roll_deg": round(float(roll[i]), 1),
                "fov_x_deg": round(fov_x, 2),
                "fov_y_deg": round(fov_y, 2),
            }
        )
    return {
        "up": _round(up),
        "up_from": f"{len(scene.names)} cameras of {older_root.name}, assumed roll-free",
        "roll_deg_median": round(float(np.median(roll)), 1),
        "roll_deg_p90": round(float(np.percentile(roll, 90)), 1),
        "viewpoints": out,
    }


def scene_json(older: str, newer: str, diff: dict, report: dict, regions: list[dict], previous: dict) -> dict:
    counts = diff["counts"]
    return {
        "run": {
            "older": older,
            "newer": newer,
            "older_run": report.get("older_run"),
            "newer_run": report.get("newer_run"),
            "diff_seconds": round(float(report["seconds"]), 1) if report.get("seconds") is not None else None,
            "diff_date": "2026-11-21" if (older, newer) == ("test2-a", "test2-b") else None,
            "added": counts.get("added"),
            "removed": counts.get("removed"),
            "unfilmed": counts.get("unfilmed"),
            "same_share": round(float(counts["same_share"]), 4) if "same_share" in counts else None,
            "region_counts": counts.get("region_counts"),
        },
        **cameras_json(outputs_root() / older, regions),
        "files": previous.get("files", {}),
        "export": previous.get("export", {}),
    }


def export_splats(older: str, newer: str, budget: int) -> dict:
    """Run `web_splats` on Modal; SystemExit before any spend when the PLYs are not on the volume."""
    from pipeline.spend_gate import require_approved

    require_approved(os.environ)  # the export module checks again before `import modal`
    import modal

    from infra.modal import export

    remote = export.diff_job_dir(older, newer)
    present = {
        PurePosixPath(e.path.lstrip("/")).name for e in export.runs_volume.listdir(str(remote)) if e.type.name == "FILE"
    }
    missing = [ply for ply, _ in export.SOURCES if ply not in present]
    if missing:
        raise SystemExit(
            f"{', '.join(missing)} not on the volume at {remote}; nothing was exported. Run "
            f"`revenant diff {older} {newer}` on Modal first (this script never uploads the PLYs)."
        )
    start = time.perf_counter()
    with modal.enable_output(), export.app.run():
        out = export.web_splats.remote(older, newer, budget)
    out["wall_seconds"] = round(time.perf_counter() - start, 1)
    return out


def check_labels(labels: dict, counts: dict) -> None:
    """diff.ply's `change` column must hold exactly the diff.json counts of each tinted kind."""
    for kind in ("added", "removed", "appearance", "unfilmed"):
        if int(labels.get(kind, 0)) != int(counts.get(kind, 0)):
            raise SystemExit(
                f"diff.ply on the volume has {labels.get(kind, 0)} {kind} Gaussians, diff.json says "
                f"{counts.get(kind)}: the volume holds a different diff; nothing was written"
            )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--older", default="test2-a")
    parser.add_argument("--newer", default="test2-b")
    parser.add_argument("--budget", type=int, default=WebSplatSettings().budget, help="Gaussians per file")
    parser.add_argument("--prefix", default="desk", help="file name prefix in the output folder")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--meta-only", action="store_true", help="only rewrite the JSON files; no Modal")
    parser.add_argument("--overwrite", action="store_true", help="replace existing .splat files (even hand-cleaned)")
    args = parser.parse_args(argv)

    folder = diff_dir(outputs_root(), args.older, args.newer)
    diff = json.loads((folder / "diff.json").read_text())
    report = json.loads((folder / "report.json").read_text()) if (folder / "report.json").is_file() else {}
    if not diff.get("ok"):
        print(f"the diff {args.older} -> {args.newer} has no diff.ply: {diff.get('reason')}", file=sys.stderr)
        return 1
    out_dir: Path = args.out
    scene_path = out_dir / f"{args.prefix}-scene.json"
    previous = json.loads(scene_path.read_text()) if scene_path.is_file() else {}
    regions = regions_json(args.older, args.newer, diff)

    if not args.meta_only:
        targets = [f"{args.prefix}-{name}.splat" for name in SOURCES]
        existing = [name for name in targets if (out_dir / name).exists()]
        if existing and not args.overwrite:
            print(
                f"{', '.join(existing)} already in {out_dir}; nothing was exported or spent. They may be hand-cleaned "
                "(SuperSplat): pass --out to export elsewhere, or --overwrite to replace them.",
                file=sys.stderr,
            )
            return 1
        result = export_splats(args.older, args.newer, args.budget)
        check_labels(result["labels"], diff["counts"])
        files = {}
        for name in SOURCES:
            data = result["files"][name]
            if len(data) % ROW_BYTES:
                raise SystemExit(f"{name}: {len(data)} bytes is not a whole number of .splat rows")
            file_name = f"{args.prefix}-{name}.splat"
            atomic_write_bytes(out_dir / file_name, data)
            files[name] = {"file": file_name, **result["counts"][name]}
        previous = {
            "files": files,
            "export": {
                "date": date.today().isoformat(),
                "modal_app": "revenant-export",
                "volume_path": result["volume_path"],
                "budget": args.budget,
                "keep_labels": list(WebSplatSettings().keep_labels),
                "labels_in_diff": result["labels"],
                "seconds": result["seconds"],
                "wall_seconds": result["wall_seconds"],
            },
        }
    atomic_write_json(out_dir / f"{args.prefix}-regions.json", regions)
    atomic_write_json(scene_path, scene_json(args.older, args.newer, diff, report, regions["regions"], previous))
    for name, info in previous.get("files", {}).items():
        print(f"{name}: {info['gaussians']:,} Gaussians, {info['bytes'] / 1e6:.2f} MB ({info['file']})")
    export = previous.get("export", {})
    if export and not args.meta_only:
        print(f"Modal seconds per file {export['seconds']}, wall {export['wall_seconds']} s")
    print(f"wrote {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
