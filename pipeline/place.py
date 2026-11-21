"""Place the newer commit in the older commit's frame (product.md: "every later commit is placed
in its frame"), from the joint solve of registration.

The newer commit's own solve can misplace part of its video: test2-b's put 15 of its 88 cameras
about 12 units off the joint solve (measured 2026-11-20), and a splat trained on those poses is
full of streaks. The joint solve ties both videos to the same points, so its poses of the newer
frames are used instead: the newer images are cut out of the joint model, checked like any solve
(largest group tied by shared points), undistorted from the colour frames and moved into the
older frame with the joint -> older similarity. The result is an ordinary Scene_Folder.

Pure parts work on ColmapModel arrays; `place_newer` runs COLMAP's image_undistorter.
"""

from __future__ import annotations

import os
import shutil
from dataclasses import replace
from pathlib import Path

import numpy as np

from pipeline.colmap_io import ColmapModel, read_model, write_model
from pipeline.diff import quat_mul, rotation_to_quat
from pipeline.register import NEWER, Sim3
from pipeline.scene import quat_to_rotation
from pipeline.solve_check import drop_images, solve_check
from pipeline.tools import ColmapTool


def _moved_poses(qvec: np.ndarray, tvec: np.ndarray, t: Sim3) -> tuple[np.ndarray, np.ndarray]:
    """cam_from_world poses after the world moved by x' = s R x + c: R_c' = R_c R^T,
    t_c' = s t_c - R_c' c (camera coordinates scale with the world). Pure."""
    qvec = np.asarray(qvec, dtype=np.float64).reshape(-1, 4)
    tvec = np.asarray(tvec, dtype=np.float64).reshape(-1, 3)
    if len(qvec) == 0:
        return qvec.copy(), tvec.copy()
    q_inv = rotation_to_quat(t.rotation.T)
    q_new = quat_mul(qvec, np.broadcast_to(q_inv, qvec.shape).copy())  # rot(q_c) rot(q_inv) = R_c R^T
    q_new /= np.maximum(np.linalg.norm(q_new, axis=1, keepdims=True), 1e-12)
    r_new = quat_to_rotation(q_new)
    t_new = t.scale * tvec - np.einsum("nij,j->ni", r_new, t.translation)
    return q_new, t_new


def transform_model(model: ColmapModel, t: Sim3) -> ColmapModel:
    """The model with its world moved by `t`: image and frame poses, 3D points. Pure."""
    q, tv = _moved_poses(model.images.qvec, model.images.tvec, t)
    images = replace(model.images, qvec=q, tvec=tv)
    points = replace(model.points3d, xyz=t.apply(model.points3d.xyz))
    frames = model.frames
    if frames is not None and len(frames.ids):
        pose = np.asarray(frames.rig_from_world, dtype=np.float64)
        fq, ft = _moved_poses(pose[:, :4], pose[:, 4:], t)
        frames = replace(frames, rig_from_world=np.concatenate([fq, ft], axis=1))
    return ColmapModel(cameras=model.cameras, images=images, points3d=points, rigs=model.rigs, frames=frames)


def strip_prefix(model: ColmapModel, prefix: str) -> ColmapModel:
    """Image names without `prefix/` ("newer/000123.jpg" -> "000123.jpg"). Pure."""
    p = prefix + "/"
    names = [n[len(p) :] if n.startswith(p) else n for n in model.images.names]
    return replace(model, images=replace(model.images, names=names))


def newer_part(model: ColmapModel, tie: int) -> tuple[ColmapModel, dict]:
    """Only the newer images of the joint model, then its largest group tied by >= `tie`
    shared points. Pure."""
    names = model.images.names
    keep = np.array([n.startswith(NEWER + "/") for n in names], dtype=bool)
    only = drop_images(model, model.images.ids[keep])
    checked, result = solve_check(only, tie)
    return checked, {
        "joint_newer_images": int(keep.sum()),
        "kept": len(result.kept),
        "dropped": [n.partition("/")[2] for n in result.dropped],
    }


def place_newer(
    joint_model: Path,
    newer_frames: Path,
    work: Path,
    out_scene: Path,
    joint_to_older: Sim3,
    colmap: ColmapTool,
    tie: int,
    timeout_s: float,
) -> dict:
    """Write `out_scene/` (images/ and sparse/0/) holding the newer commit's frames, undistorted,
    with the joint solve's poses moved into the older frame. Returns counts for the report."""
    work, out_scene = Path(work), Path(out_scene)
    if work.exists():
        shutil.rmtree(work)
    model_dir, colour, undist = work / "newer_model", work / "colour" / NEWER, work / "undistorted"
    for d in (model_dir, colour, undist):
        d.mkdir(parents=True)
    model, counts = newer_part(read_model(joint_model), tie)
    if len(model.images.ids) == 0:
        raise RuntimeError("the joint solve holds no newer image")
    write_model(model_dir, model)
    for name in model.images.names:
        plain = name.partition("/")[2]
        shutil.copy2(Path(newer_frames) / plain, colour / plain)
    result = colmap.run(
        "image_undistorter",
        [
            ("image_path", str((work / "colour").absolute())),
            ("input_path", str(model_dir.absolute())),
            ("output_path", str(undist.absolute())),
            ("output_type", "COLMAP"),
        ],
        timeout_s=timeout_s,
        log_path=work / "image_undistorter.log",
    )
    if result.exit_code != 0 or result.timed_out:
        raise RuntimeError(f"image_undistorter failed while placing the newer commit (exit {result.exit_code})")
    sparse = undist / "sparse"
    if not any(sparse.glob("*.bin")):
        subs = sorted(p for p in sparse.iterdir() if p.is_dir()) if sparse.is_dir() else []
        sparse = subs[0] if subs else sparse
    placed = strip_prefix(transform_model(read_model(sparse), joint_to_older), NEWER)
    if out_scene.exists():
        shutil.rmtree(out_scene)
    (out_scene / "sparse" / "0").mkdir(parents=True)
    write_model(out_scene / "sparse" / "0", placed)
    os.replace(undist / "images" / NEWER, out_scene / "images")
    counts["scene_images"] = len(placed.images.ids)
    counts["scene_points3d"] = len(placed.points3d.ids)
    return counts
