"""Filesystem operations shared by local and Modal comparisons."""

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from pipeline.cleanup import clean_splat
from pipeline.paths import run_paths
from pipeline.place import place_newer
from pipeline.register import Sim3, register_commits
from pipeline.reports import read_step_report
from pipeline.settings import Settings
from pipeline.tools import ColmapCli, scipy_kdtree


def used_prior_mode(root: Path) -> str:
    saved = read_step_report(run_paths(root.parent, root.name), "train") or {}
    counts = saved.get("counts")
    geometry = counts.get("geometry") if isinstance(counts, dict) else None
    mode = geometry.get("used") if isinstance(geometry, dict) else None
    return mode if mode in ("depth", "walls") else "none"


def register_and_place(
    work: Path,
    older_match: Path,
    older_solved: Path,
    newer_match: Path,
    newer_solved: Path,
    newer_frames: Path,
    scene: Path,
    *,
    colmap: ColmapCli,
) -> dict:
    s = Settings()
    result = register_commits(work, older_match, older_solved, newer_match, newer_solved, colmap, s.cameras, s.register)
    if result.get("ok") and result.get("model_folder"):
        result["placed"] = place_newer(
            work / "sparse" / result["model_folder"],
            newer_frames,
            work / "placement",
            scene,
            Sim3.from_matrix(np.array(result["joint_to_older"])),
            colmap,
            s.cameras.tie_points,
            s.register.tool_timeout_s,
        )
    return result


def clean_placement(placed: Path) -> dict:
    return asdict(
        clean_splat(
            placed / "trained.ply",
            placed / "clean.ply",
            Settings().clean,
            scipy_kdtree,
            scene_dir=placed / "scene",
        )
    )


def view_sheets(older_scene: Path, job_dir: Path, count: int):
    """Yield PNG sheets of the photo, older splat, diff and aligned newer splat."""
    import io

    import numpy as np
    from PIL import Image

    from infra.modal.render import gsplat_renderer
    from pipeline.scene import read_scene
    from pipeline.splat_ply import read_splat

    scene = read_scene(older_scene)
    names = ("older_shown.ply", "newer_aligned.ply", "diff.ply")
    renders = {n: gsplat_renderer(read_splat(job_dir / n)) for n in names if (job_dir / n).is_file()}
    picks = np.linspace(0, len(scene.names) - 1, max(1, count)).round().astype(int)
    for i in sorted(set(picks.tolist())):
        w2c, k = np.asarray(scene.world_to_cam[i]), np.asarray(scene.K[i], dtype=np.float64).copy()
        f = min(1.0, 800 / max(int(scene.sizes[i, 0]), int(scene.sizes[i, 1])))
        k[:2] *= f
        w, h = max(1, round(int(scene.sizes[i, 0]) * f)), max(1, round(int(scene.sizes[i, 1]) * f))
        with Image.open(scene.image_paths[i]) as photo:
            tiles = [np.asarray(photo.convert("RGB").resize((w, h)))]
        for n in names:
            rgb = renders[n](w2c, k, w, h)[0] if n in renders else np.zeros((h, w, 3))
            tiles.append((np.clip(rgb, 0, 1) * 255).astype(np.uint8))
        sheet = np.concatenate([np.concatenate(tiles[:2], axis=1), np.concatenate(tiles[2:], axis=1)], axis=0)
        buf = io.BytesIO()
        Image.fromarray(sheet).save(buf, format="PNG")
        yield Path(scene.names[i]).stem + ".png", buf.getvalue()


def compare(old_dir: Path, placed: Path, job_dir: Path, *, repeat_before: Path | None = None) -> dict:
    """Write the splats and report for a diff in the older commit's frame."""
    from infra.modal.render import gsplat_renderer
    from pipeline.diff import diff_commits
    from pipeline.fsutil import atomic_write_json
    from pipeline.scene import read_scene
    from pipeline.settings import Settings
    from pipeline.splat_ply import read_splat, write_splat

    for name in ("diff.ply", "newer_aligned.ply", "older_shown.ply"):
        (job_dir / name).unlink(missing_ok=True)
    repeat = None
    if repeat_before is not None:
        repeat = read_splat(repeat_before / "clean.ply"), read_scene(repeat_before / "scene")
    result = diff_commits(
        read_splat(old_dir / "splat/clean.ply"),
        read_splat(placed / "clean.ply"),
        read_scene(old_dir / "scene"),
        read_scene(placed / "scene"),
        gsplat_renderer,
        Settings().diff,
        lambda line: print(line, flush=True),
        repeat_before=repeat,
    )
    write_splat(job_dir / "newer_aligned.ply", result.newer_aligned)
    write_splat(job_dir / "older_shown.ply", result.older_shown)
    if result.diff is not None:
        write_splat(job_dir / "diff.ply", result.diff)
    out = json.loads(json.dumps({"ok": result.ok, "reason": result.reason, "counts": result.counts}, default=float))
    atomic_write_json(job_dir / "diff.json", out)
    return out
