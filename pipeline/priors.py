"""Fit image depth to the observed COLMAP points and prepare it for training."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from pipeline.colmap_io import ColmapModel
from pipeline.fsutil import atomic_open
from pipeline.scene import TrainingScene
from pipeline.settings import DepthSettings


@dataclass(frozen=True)
class DepthPrior:
    depth: np.ndarray  # camera z in COLMAP units, 0 for missing pixels
    normal: np.ndarray | None = None  # camera-space normal used by the wall pass


def resized_intrinsics(k: np.ndarray, size: tuple[int, int], shape: tuple[int, int]) -> np.ndarray:
    """Scale a PINHOLE matrix from full image width/height to prior height/width."""
    h, w = shape
    result = k.copy()
    result[0] *= w / size[0]
    result[1] *= h / size[1]
    return result


def image_rgb(path: Path, max_edge: int) -> np.ndarray:
    with Image.open(path) as image:
        rgb = image.convert("RGB")
        rgb.thumbnail((max_edge, max_edge), Image.Resampling.LANCZOS)
        return np.asarray(rgb)


def pixel_rays(k: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Camera rays through array pixel centres (COLMAP's top-left centre is 0.5, 0.5)."""
    return np.stack(((x + 0.5 - k[0, 2]) / k[0, 0], (y + 0.5 - k[1, 2]) / k[1, 1], np.ones_like(x)), axis=-1)


def camera_facing_normals(normal: np.ndarray, k: np.ndarray) -> np.ndarray:
    """(H, W, 3) unit camera-space normals turned to face the camera (n . ray < 0), 0 where the
    normal is missing; `k` is the prior map's own PINHOLE matrix. Whatever sign the depth model
    uses, the trainer compares like with like (its rendered normals face the camera too). Pure."""
    n = np.asarray(normal, dtype=np.float64)
    h, w = n.shape[:2]
    y, x = np.mgrid[0:h, 0:w].astype(np.float64)
    rays = pixel_rays(np.asarray(k, dtype=np.float64), x, y)
    length = np.linalg.norm(n, axis=-1, keepdims=True)
    ok = np.isfinite(n).all(axis=-1, keepdims=True) & (length > 1e-6)
    unit = np.where(ok, n / np.where(ok, length, 1.0), 0.0)
    flip = (unit * rays).sum(axis=-1, keepdims=True) > 0
    return np.where(flip, -unit, unit).astype(np.float32)


def observed_depths(
    model: ColmapModel, scene: TrainingScene, index: int, k: np.ndarray, shape: tuple[int, int]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return prior pixel indices and camera z for the 3D points this image observed."""
    images, points = model.images, model.points3d
    start, stop = images.p2d_offsets[index : index + 2]
    ids = np.unique(images.p2d_point3d[start:stop])
    order = np.argsort(points.ids)
    sorted_ids = points.ids[order]
    rows = np.searchsorted(sorted_ids, ids)
    inside = rows < len(sorted_ids)
    rows = rows[inside]
    rows = order[rows[sorted_ids[rows] == ids[inside]]]
    pose = scene.world_to_cam[index]
    camera = points.xyz[rows] @ pose[:3, :3].T + pose[:3, 3]
    camera = camera[np.isfinite(camera).all(axis=1) & (camera[:, 2] > 0)]
    z = camera[:, 2]
    xy = (camera @ k[:2].T) / z[:, None]
    h, w = shape
    inside = ((xy >= 0) & (xy < [w, h])).all(axis=1)
    xy = xy[inside].astype(np.int64)
    # Use only the nearest observed point per pixel when projections overlap.
    nearest = np.argsort(z[inside], kind="stable")
    _, first = np.unique(xy[nearest], axis=0, return_index=True)
    chosen = nearest[first]
    return xy[chosen, 0], xy[chosen, 1], z[inside][chosen]


def fit_depth(
    raw: np.ndarray,
    valid: np.ndarray,
    normal: np.ndarray,
    observed: tuple[np.ndarray, np.ndarray, np.ndarray],
    settings: DepthSettings,
) -> DepthPrior | None:
    """Robust affine inverse-depth fit; preserve the prediction's footprint."""
    valid = valid & np.isfinite(raw) & (raw > 0)
    x, y, z = observed
    good = valid[y, x] & np.isfinite(z) & (z > 0)
    if good.sum() < settings.min_points:
        return None
    source = 1.0 / raw[y[good], x[good]].astype(np.float64)
    target = 1.0 / z[good]
    inverse_median = np.median(source)
    source /= inverse_median
    columns = np.column_stack((source, np.ones_like(source)))
    candidates = [(float(np.median(target / source)), 0.0)]  # scale-only when the depth range is small
    rng = np.random.default_rng(0)
    for a, b in rng.integers(len(source), size=(64, 2)):
        dx = source[a] - source[b]
        if abs(dx) > 0.01:
            slope = (target[a] - target[b]) / dx
            if slope > 0:
                candidates.append((slope, target[a] - slope * source[a]))

    def errors(coefficients: np.ndarray) -> np.ndarray:
        predicted = coefficients @ columns.T
        return np.divide(
            np.abs(predicted - target), predicted, out=np.full_like(predicted, np.inf), where=predicted > 0
        )

    coefficients = np.asarray(candidates)
    error = errors(coefficients)
    counts = (error <= settings.max_fit_error).sum(axis=1)
    best = int(np.lexsort((np.median(error, axis=1), -counts))[0])
    if counts[best] < max(settings.min_points, np.ceil(0.6 * len(source))):
        return None
    inliers = error[best] <= settings.max_fit_error
    fit = coefficients[best]
    if np.ptp(source[inliers]) > 0.05:
        refined = np.linalg.lstsq(columns[inliers], target[inliers], rcond=None)[0]
        if refined[0] > 0 and np.median(errors(refined)) <= np.median(error[best]):
            fit = refined

    calibrated = fit[0] / (raw[valid].astype(np.float64) * inverse_median) + fit[1]
    # The learned prior is usable only within a generous range around the observed scene depth.
    lo, hi = np.quantile(target[inliers], [0.05, 0.95])
    supported = (calibrated >= lo / 4) & (calibrated <= hi * 4)
    depth = np.zeros(raw.shape, dtype=np.float32)
    depth[valid] = np.divide(1, calibrated, out=np.zeros_like(calibrated), where=supported)
    return DepthPrior(depth, np.where(np.isfinite(normal) & (depth[..., None] > 0), normal, 0).astype(np.float32))


def write_priors(path: Path, priors: Mapping[int, DepthPrior]) -> None:
    arrays = {f"depth_{index}": frame.depth for index, frame in priors.items()}
    arrays.update({f"normal_{i}": p.normal for i, p in priors.items() if p.normal is not None})
    with atomic_open(path) as file:
        np.savez(file, **arrays)


def read_priors(path: Path, frame_count: int, *, with_normals: bool = True) -> dict[int, DepthPrior]:
    """Read the atomic archive written for this training scene."""
    priors = {}
    with np.load(path, allow_pickle=False) as archive:
        for i in range(frame_count):
            key = f"depth_{i}"
            if key not in archive.files:
                continue
            depth = archive[key]
            normal_key = f"normal_{i}"
            normal = archive[normal_key] if with_normals and normal_key in archive.files else None
            if depth.ndim != 2 or not np.isfinite(depth).all() or np.any(depth < 0):
                raise ValueError(f"invalid depth for frame {i} in {path.name}")
            if normal is not None and normal.shape != (*depth.shape, 3):
                raise ValueError(f"invalid normals for frame {i} in {path.name}")
            priors[i] = DepthPrior(depth, normal)
    return priors


def prior_seeds(
    scene: TrainingScene, priors: Mapping[int, DepthPrior], cap: int, extent: float
) -> tuple[np.ndarray, np.ndarray]:
    """Sample bounded, coloured points along prior rays outside occupied SfM voxels."""
    if not priors or cap <= 0:
        return np.empty((0, 3)), np.empty((0, 3), dtype=np.uint8)
    seed_points, seed_colors = [], []
    frames = sorted(priors, key=scene.names.__getitem__)
    if len(frames) > cap:
        frames = [frames[i] for i in np.linspace(0, len(frames) - 1, cap, dtype=int)]
    per_frame = max(1, cap // len(frames))
    for i in frames:
        depth = priors[i].depth
        y, x = np.nonzero(depth > 0)
        select = np.linspace(0, len(x) - 1, min(per_frame, len(x)), dtype=int)
        y, x = y[select], x[select]
        k = resized_intrinsics(scene.K[i], scene.sizes[i], depth.shape)
        pose = scene.world_to_cam[i]
        camera = pixel_rays(k, x, y) * depth[y, x, None]
        seed_points.append((camera - pose[:3, 3]) @ pose[:3, :3])
        with Image.open(scene.image_paths[i]) as image:
            rgb = np.asarray(image.convert("RGB").resize(depth.shape[::-1], Image.Resampling.LANCZOS))
        seed_colors.append(rgb[y, x])

    xyz = np.concatenate(seed_points)
    colors = np.concatenate(seed_colors)
    voxel = 0.004 * extent  # proposed minimum spacing in scene units for warm-start points
    occupied = {tuple(row) for row in np.floor(scene.points_xyz / voxel)}
    keep = []
    for i, cell in enumerate(map(tuple, np.floor(xyz / voxel))):
        if cell not in occupied:
            occupied.add(cell)
            keep.append(i)
    return xyz[keep], colors[keep]
