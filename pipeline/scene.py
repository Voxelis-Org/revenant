"""Scene reading for training (Requirements 10.4, 11.2).

Reads the Scene_Folder (`sparse/0/` with PINHOLE cameras, and `images/`) into arrays the
Trainer uses. Imported by `infra/modal/trainer.py`, so this module stays numpy-only.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from pipeline.colmap_io import CAMERA_MODELS, CAMERAS_BIN, ColmapModel, read_model
from pipeline.errors import ColmapFormatError

PINHOLE_ID = 1  # CAMERA_MODELS[1] == ("PINHOLE", 4): fx, fy, cx, cy


@dataclass(frozen=True)
class TrainingScene:
    names: tuple[str, ...]
    image_paths: tuple[Path, ...]
    K: np.ndarray  # (I, 3, 3) float64, from PINHOLE fx fy cx cy
    world_to_cam: np.ndarray  # (I, 4, 4) float64, from qvec (w, x, y, z) and tvec
    sizes: np.ndarray  # (I, 2) int64 width, height
    points_xyz: np.ndarray  # (P, 3) float64
    points_rgb: np.ndarray  # (P, 3) uint8


def quat_to_rotation(q: np.ndarray) -> np.ndarray:
    """(N, 4) quaternions (w, x, y, z) -> (N, 3, 3) rotation matrices. Each quaternion is
    normalised first; a zero quaternion gives NaN."""
    q = np.asarray(q, dtype=np.float64).reshape(-1, 4)
    with np.errstate(invalid="ignore", divide="ignore"):
        q = q / np.linalg.norm(q, axis=1, keepdims=True)
    w, x, y, z = q.T
    r = np.empty((len(q), 3, 3), dtype=np.float64)
    r[:, 0, 0] = 1 - 2 * (y * y + z * z)
    r[:, 0, 1] = 2 * (x * y - w * z)
    r[:, 0, 2] = 2 * (x * z + w * y)
    r[:, 1, 0] = 2 * (x * y + w * z)
    r[:, 1, 1] = 1 - 2 * (x * x + z * z)
    r[:, 1, 2] = 2 * (y * z - w * x)
    r[:, 2, 0] = 2 * (x * z - w * y)
    r[:, 2, 1] = 2 * (y * z + w * x)
    r[:, 2, 2] = 1 - 2 * (x * x + y * y)
    return r


def camera_centres(world_to_cam: np.ndarray) -> np.ndarray:
    """(N, 4, 4) world-to-camera matrices -> (N, 3) camera centres, -R^T t."""
    m = np.asarray(world_to_cam, dtype=np.float64)
    rot, t = m[:, :3, :3], m[:, :3, 3]
    return -np.einsum("nji,nj->ni", rot, t)


def scene_extent(world_to_cam: np.ndarray, outlier_factor: float, margin: float) -> float:
    """The largest distance of a camera centre from the per-axis median centre, over the
    cameras within `outlier_factor` times the median such distance, times `margin`
    (docs/reconstruction-notes.md: within 5x the median distance, plus 10 %). 0.0 without cameras."""
    centres = camera_centres(world_to_cam)
    if len(centres) == 0:
        return 0.0
    dist = np.linalg.norm(centres - np.median(centres, axis=0), axis=1)
    near = dist[dist <= outlier_factor * np.median(dist)]
    return float(near.max() * margin) if len(near) else 0.0


def read_scene(scene_dir: Path) -> TrainingScene:
    """Read `scene_dir/sparse/0` and the image paths under `scene_dir/images`. Refuses any
    camera that is not PINHOLE with a ColmapFormatError naming cameras.bin."""
    scene_dir = Path(scene_dir)
    return scene_from_model(scene_dir, read_model(scene_dir / "sparse" / "0"))


def scene_from_model(scene_dir: Path, model: ColmapModel) -> TrainingScene:
    """Build the training scene from a PINHOLE model already in memory."""
    sparse0 = scene_dir / "sparse" / "0"
    cams, im, pts = model.cameras, model.images, model.points3d

    cam_row: dict[int, int] = {}
    for row, (cam_id, model_id) in enumerate(zip(cams.ids.tolist(), cams.model_ids.tolist(), strict=True)):
        if model_id != PINHOLE_ID:
            name = CAMERA_MODELS.get(model_id, (str(model_id),))[0]
            raise ColmapFormatError(
                sparse0 / CAMERAS_BIN, f"camera {cam_id} uses {name}; the scene needs PINHOLE cameras"
            )
        cam_row[cam_id] = row

    n = len(im.ids)
    k = np.zeros((n, 3, 3), dtype=np.float64)
    sizes = np.zeros((n, 2), dtype=np.int64)
    for i, cam_id in enumerate(im.camera_ids.tolist()):
        row = cam_row.get(cam_id)
        if row is None:
            raise ColmapFormatError(sparse0 / "images.bin", f"image {int(im.ids[i])} refers to missing camera {cam_id}")
        fx, fy, cx, cy = cams.params[row][:4]
        k[i] = [[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]]
        sizes[i] = [int(cams.widths[row]), int(cams.heights[row])]

    w2c = np.tile(np.eye(4), (n, 1, 1))
    if n:
        w2c[:, :3, :3] = quat_to_rotation(im.qvec)
        w2c[:, :3, 3] = im.tvec
    return TrainingScene(
        names=tuple(im.names),
        image_paths=tuple(scene_dir / "images" / name for name in im.names),
        K=k,
        world_to_cam=w2c,
        sizes=sizes,
        points_xyz=np.asarray(pts.xyz, dtype=np.float64).copy(),
        points_rgb=np.asarray(pts.rgb, dtype=np.uint8).copy(),
    )


def upward_coverage_degrees(scene: TrainingScene, min_up_agreement: float) -> float | None:
    """Highest sampled image ray above the horizon inferred from the capture's picture-up axes."""
    if not scene.names:
        return None
    rotations = scene.world_to_cam[:, :3, :3]
    up = -rotations[:, 1, :].mean(axis=0)
    agreement = np.linalg.norm(up)
    if not np.isfinite(agreement) or agreement == 0 or agreement < min_up_agreement:
        return None

    # Sample centre, corners and edge midpoints, allowing for roll and off-centre intrinsics.
    axis = np.array([0.0, 0.5, 1.0])
    pixels = np.stack(np.meshgrid(axis, axis), axis=-1).reshape(-1, 2) * scene.sizes[:, None, :]
    focal = scene.K[:, (0, 1), (0, 1)]
    if not np.isfinite(scene.K).all() or np.any(focal <= 0) or np.any(scene.sizes <= 0):
        return None
    xy = (pixels - scene.K[:, None, :2, 2]) / focal[:, None, :]
    rays = np.dstack((xy, np.ones(xy.shape[:2])))
    camera_up = rotations @ (up / agreement)
    sine = np.einsum("npi,ni->np", rays, camera_up) / np.linalg.norm(rays, axis=2)
    return float(np.degrees(np.arcsin(np.clip(sine.max(), -1.0, 1.0))))
