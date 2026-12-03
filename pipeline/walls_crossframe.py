"""Cross-frame wall stages: fuse, world planes, correction, flatten, despeckle and the per-frame choice.

Ported from Voxelis-Kiroween's walls step as it stood on 2026-12-01 (`splatpipe/walls/crossframe.py`
and the planes and flatten stages of `splatpipe/walls/planes.py`, merged in Voxelis PR #22), written
again for Revenant's priors: one `DepthPrior` per solved frame at the prior size, each with its own
PINHOLE matrix and the scene's world-to-camera pose.

The per-frame patch search in `pipeline/walls.py` decides which frames are trusted: those where at
least one planar patch passed the multi-view check. The stages here then run in Voxelis's order:

1. fuse: each trusted frame's pixel takes exp(median ln z) of its own depth and its trusted
   neighbours' projected depths within `fuse_tolerance`, when there are at least `fuse_min_values`.
2. world planes: the trusted frames' fused planar regions are fitted with robust planes in the world
   and merged; a plane seen in at least `plane_min_frames` frames is kept.
3. correction: every frame's pixel takes the agreeing median of its trusted neighbours' fused depths
   when it is more than `correction_tolerance` (in ln z) off it, and a pixel with no depth takes it
   too, so the correction also fills holes.
4. flatten: a planar region whose pixels lie within `flatten_tolerance` of a world plane (normal within
   `flatten_degrees`) for at least `flatten_min_share` of its pixels is moved onto that plane.
5. despeckle: a pixel more than `despeckle_tolerance` off the median of its window takes the median.
6. the per-frame choice: a frame keeps its plain depth prior when its walls depth sits more than
   `point_max_offset` nearer or farther than its own camera-solve points (signed median of ln), or,
   for an untrusted frame, when its median |ln| error at those points is above
   `fallback_max_sparse_error`.

Each stage reads the depths the previous stage left for every frame, so the frame order changes
nothing. Pure numpy; scipy only through `pipeline.walls.planar_regions`.

Not ported (noted in docs/tasks.md): Voxelis's per-frame bas-relief solve with its score tables and
self-check, and its projection and plane-registration fallbacks for failed frames. Here an untrusted
frame's walls depth is its own depth prior after the correction, flatten and despeckle.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from pipeline.priors import DepthPrior, camera_facing_normals, pixel_rays
from pipeline.settings import WallSettings

PASSED, FALLBACK, DEPTH_PRIOR = "passed", "fallback", "depth_prior"


@dataclass(frozen=True)
class Frame:
    """One prior frame: its depth prior, its prior-size PINHOLE matrix, its world-to-camera pose,
    its place in the clip and the camera z of the camera-solve points it observed at prior pixels."""

    prior: DepthPrior
    k: np.ndarray
    pose: np.ndarray
    number: int
    points: tuple[np.ndarray, np.ndarray, np.ndarray]  # x, y, camera z


@dataclass(frozen=True)
class Plane:
    normal: np.ndarray  # unit, world
    offset: float  # normal . X = offset
    frames: frozenset[int]
    pixels: int


# --- helpers ---------------------------------------------------------------------------------


def _has(depth: np.ndarray) -> np.ndarray:
    with np.errstate(invalid="ignore"):
        return np.isfinite(depth) & (depth > 0)


def _median_last(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact median of the non-NaN values along the last axis and their count; NaN where none."""
    count = np.count_nonzero(~np.isnan(values), axis=-1)
    if values.shape[-1] == 0:
        return np.full(values.shape[:-1], np.nan), count
    ordered = np.sort(values, axis=-1)
    low = np.take_along_axis(ordered, np.maximum((count - 1) // 2, 0)[..., None], axis=-1)[..., 0]
    high = np.take_along_axis(ordered, (count // 2)[..., None], axis=-1)[..., 0]
    with np.errstate(invalid="ignore", over="ignore"):
        median = np.where(count % 2 == 1, low, (low + high) / 2)
    return np.where(count > 0, median, np.nan), count


def _grid_rays(k: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    h, w = shape
    y, x = np.mgrid[0:h, 0:w].astype(np.float64)
    return pixel_rays(np.asarray(k, dtype=np.float64), x, y)


def neighbours(frame: int, frames: Mapping[int, Frame], trusted: Sequence[int], s: WallSettings) -> list[int]:
    """Trusted frames other than `frame` within `neighbour_window` picks, nearest first, at most
    `neighbour_frames` (Voxelis `neighbours`)."""
    own = frames[frame].number
    near = sorted(
        (abs(frames[j].number - own), frames[j].number, j)
        for j in trusted
        if j != frame and abs(frames[j].number - own) <= s.neighbour_window
    )
    return [j for _, _, j in near[: s.neighbour_frames]]


def project_depth(depth: np.ndarray, source: Frame, target: Frame, shape: tuple[int, int]) -> np.ndarray:
    """`source`'s pixels with a depth, moved into `target`'s camera and z-buffered onto its prior
    grid (nearest point per pixel, COLMAP pixel rule as in `observed_depths`); NaN where none lands."""
    has = _has(depth)
    rays = _grid_rays(source.k, depth.shape)[has]
    camera = rays * depth[has][:, None]
    world = (camera - source.pose[:3, 3]) @ source.pose[:3, :3]
    points = world @ target.pose[:3, :3].T + target.pose[:3, 3]
    z = points[:, 2]
    front = np.isfinite(points).all(axis=1) & (z > 0)
    points, z = points[front], z[front]
    xy = (points @ target.k[:2].T) / z[:, None]
    h, w = shape
    inside = ((xy >= 0) & (xy < [w, h])).all(axis=1)
    cols, rows = xy[inside].astype(np.int64).T
    out = np.full(h * w, np.inf)
    np.minimum.at(out, rows * w + cols, z[inside])
    out[np.isinf(out)] = np.nan
    return out.reshape(shape)


def projected_values(
    frame: int, depths: Mapping[int, np.ndarray], frames: Mapping[int, Frame], near: Sequence[int]
) -> np.ndarray:
    shape = depths[frame].shape
    if not near:
        return np.full((*shape, 0), np.nan)
    return np.stack([project_depth(depths[j], frames[j], frames[frame], shape) for j in near], axis=-1)


def agreeing_median(values: np.ndarray, tolerance: float, min_frames: int) -> np.ndarray:
    """Median of the values within `tolerance` of the nearest one, where there are at least
    `min_frames` of them; NaN elsewhere (Voxelis `agreeing_median`)."""
    if values.shape[-1] == 0:
        return np.full(values.shape[:-1], np.nan)
    nearest = np.where(np.isnan(values), np.inf, values).min(axis=-1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        keep = np.abs(values / nearest - 1) <= tolerance
    median, count = _median_last(np.where(keep, values, np.nan))
    return np.where(count >= min_frames, median, np.nan)


# --- the stages ------------------------------------------------------------------------------


def fuse_frame(own: np.ndarray, projected: np.ndarray, s: WallSettings) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        close = np.abs(projected / own[..., None] - 1) <= s.fuse_tolerance
        pool = np.log(np.concatenate([own[..., None], np.where(close, projected, np.nan)], axis=-1))
    median, count = _median_last(pool)
    takes = _has(own) & (count >= s.fuse_min_values)
    with np.errstate(over="ignore", invalid="ignore"):
        return np.where(takes, np.exp(median), own)


def correct_frame(depth: np.ndarray, projected: np.ndarray, s: WallSettings) -> np.ndarray:
    target = agreeing_median(projected, s.agree_tolerance, s.agree_min_frames)
    with np.errstate(divide="ignore", invalid="ignore"):
        off = np.abs(np.log(depth / target)) > s.correction_tolerance
    has = _has(depth)
    return np.where(_has(target) & ((has & off) | ~has), target, depth)


def despeckle_frame(depth: np.ndarray, s: WallSettings) -> np.ndarray:
    window = s.despeckle_window
    if window < 1 or window % 2 == 0:
        raise ValueError("despeckle_window must be an odd whole number")
    has = _has(depth)
    h, w = depth.shape
    half = window // 2
    padded = np.full((h + 2 * half, w + 2 * half), np.nan)
    padded[half : half + h, half : half + w] = np.where(has, depth, np.nan)
    stack = np.stack(
        [padded[r : r + h, c : c + w] for r in range(window) for c in range(window)],
        axis=-1,
    )
    median, count = _median_last(stack)
    with np.errstate(divide="ignore", invalid="ignore"):
        off = np.abs(depth / median - 1) > s.despeckle_tolerance
    return np.where(has & (count >= s.despeckle_min_valid) & off, median, depth)


def robust_plane(points: np.ndarray, s: WallSettings) -> tuple[np.ndarray, float] | None:
    """Tukey-reweighted principal-component plane (unit normal, offset) through `points` (n, 3)."""
    if len(points) < 3:
        return None
    weights = np.ones(len(points))
    normal, centre = np.array([0.0, 0, 1]), points.mean(axis=0)
    for _ in range(s.tukey_iterations):
        if weights.sum() <= 3:
            return None
        centre = (weights[:, None] * points).sum(axis=0) / weights.sum()
        offsets = points - centre
        cov = (weights[:, None] * offsets).T @ offsets
        normal = np.linalg.eigh(cov)[1][:, 0]
        residual = offsets @ normal
        scale = 1.4826 * np.median(np.abs(residual))
        if scale <= 1e-12:
            break
        u = residual / (s.tukey_constant * scale)
        weights = np.where(np.abs(u) < 1, (1 - u * u) ** 2, 0.0)
    return normal, float(normal @ centre)


def _facets(depth: np.ndarray, normal: np.ndarray | None, s: WallSettings) -> list[np.ndarray]:
    from pipeline.walls import planar_regions

    if normal is None:
        return []
    return planar_regions(np.where(_has(depth), depth, 0), normal, s)


def world_planes(
    depths: Mapping[int, np.ndarray], frames: Mapping[int, Frame], trusted: Sequence[int], s: WallSettings
) -> list[Plane]:
    """Robust world planes through the trusted frames' fused planar regions, merged largest first,
    kept when made by at least `plane_min_frames` frames and holding `plane_min_share` of the
    largest kept plane's pixels (Voxelis world planes)."""
    facets = []  # (pixels, frame, world points sample, distance of the facet from its camera)
    for i in trusted:
        depth, frame = depths[i], frames[i]
        rays = _grid_rays(frame.k, depth.shape).reshape(-1, 3)
        centre = -frame.pose[:3, :3].T @ frame.pose[:3, 3]
        for region in _facets(depth, frame.prior.normal, s):
            z = depth.reshape(-1)[region]
            keep = _has(z)
            if keep.sum() < s.min_patch_pixels:
                continue
            sample = np.linspace(0, keep.sum() - 1, min(int(keep.sum()), s.plane_sample), dtype=int)
            camera = rays[region][keep][sample] * z[keep][sample, None]
            world = (camera - frame.pose[:3, 3]) @ frame.pose[:3, :3]
            facets.append((int(keep.sum()), i, world, float(np.median(np.linalg.norm(world - centre, axis=1)))))
    facets.sort(key=lambda f: -f[0])
    groups: list[dict] = []
    for pixels, i, world, distance in facets:
        fit = robust_plane(world, s)
        if fit is None:
            continue
        n, d = fit
        for g in groups:
            cos = float(n @ g["normal"])
            sign = 1.0 if cos >= 0 else -1.0
            if (
                abs(cos) >= np.cos(np.radians(s.plane_merge_degrees))
                and abs(sign * d - g["offset"]) <= s.plane_merge_offset * distance
            ):
                g["points"].append(world)
                g["frames"].add(i)
                g["pixels"] += pixels
                refit = robust_plane(np.concatenate(g["points"]), s)
                if refit is not None:
                    flip = 1.0 if refit[0] @ g["normal"] >= 0 else -1.0
                    g["normal"], g["offset"] = flip * refit[0], flip * refit[1]
                break
        else:
            groups.append({"normal": n, "offset": d, "points": [world], "frames": {i}, "pixels": pixels})
    kept = [g for g in groups if len(g["frames"]) >= s.plane_min_frames]
    if not kept:
        return []
    largest = max(g["pixels"] for g in kept)
    return [
        Plane(g["normal"], g["offset"], frozenset(g["frames"]), g["pixels"])
        for g in kept
        if g["pixels"] >= s.plane_min_share * largest
    ]


def flatten_frame(
    depth: np.ndarray, frame: Frame, planes: Sequence[Plane], s: WallSettings
) -> tuple[np.ndarray, np.ndarray | None, int]:
    """Move each planar region onto the world plane nearest it in angle (within `flatten_degrees`),
    through the region's middle, when at least `flatten_min_share` of its pixels lie within
    `flatten_tolerance` of it. Returns the depth, the camera normals given to moved pixels (NaN
    elsewhere) and the number of regions flattened."""
    if not planes:
        return depth, None, 0
    rot = frame.pose[:3, :3]
    camera_normals = np.stack([rot @ p.normal for p in planes])
    rays = _grid_rays(frame.k, depth.shape).reshape(-1, 3)
    out = depth.reshape(-1).copy()
    normals = np.full((out.size, 3), np.nan)
    flattened = 0
    for region in _facets(depth, frame.prior.normal, s):
        z = out[region]
        keep = _has(z)
        if keep.sum() < s.min_patch_pixels:
            continue
        points = rays[region][keep] * z[keep][:, None]
        fit = robust_plane(points, s)
        if fit is None:
            continue
        cos = np.abs(camera_normals @ fit[0])
        best = int(np.argmax(cos))
        if cos[best] < np.cos(np.radians(s.flatten_degrees)):
            continue
        n = camera_normals[best]
        offset = float(np.median(points @ n))
        facing = rays[region] @ n
        with np.errstate(divide="ignore", invalid="ignore"):
            onto = offset / facing
            close = keep & _has(onto) & (np.abs(onto / z - 1) <= s.flatten_tolerance)
        if close.sum() < s.flatten_min_share * keep.sum():
            continue
        out[region[close]] = onto[close]
        normals[region[close]] = n
        flattened += 1
    return out.reshape(depth.shape), normals.reshape((*depth.shape, 3)), flattened


def point_errors(depth: np.ndarray, points: tuple[np.ndarray, np.ndarray, np.ndarray]) -> tuple[float, float, int]:
    """(signed median ln(walls / point z), median |ln|, count) over the frame's camera-solve points
    where both depths are finite and above 0 (Voxelis `point_offset` and `sparse_error`)."""
    x, y, z = points
    walls = depth[y, x] if len(x) else np.zeros(0)
    ok = _has(walls) & _has(z)
    if not ok.any():
        return np.nan, np.nan, 0
    ratio = np.log(walls[ok] / z[ok])
    return float(np.median(ratio)), float(np.median(np.abs(ratio))), int(ok.sum())


def frame_choice(trusted: bool, offset: float, error: float, count: int, s: WallSettings) -> tuple[str, str | None]:
    """`passed` (trusted), `fallback` (untrusted, close to its points) or `depth_prior` with the reason."""
    if not trusted and count >= s.scale_min_points and not error <= s.fallback_max_sparse_error:
        return DEPTH_PRIOR, "sparse_error"
    if count >= s.point_min_points and np.isfinite(offset) and abs(offset) > s.point_max_offset:
        return DEPTH_PRIOR, "point_offset"
    return (PASSED if trusted else FALLBACK), None


# --- the whole chain -------------------------------------------------------------------------


def cross_frame(
    frames: Mapping[int, Frame], solved: Mapping[int, np.ndarray], trusted: Sequence[int], s: WallSettings
) -> tuple[dict[int, DepthPrior], dict]:
    """Run the stages on every frame. `solved` holds each frame's depth after the patch search
    (its depth prior where nothing was accepted). Returns the walls prior of every frame and a
    report; a frame whose choice is `depth_prior` gets its depth prior back unchanged."""
    trusted = [i for i in trusted if i in frames]
    depths = {i: np.asarray(solved[i], dtype=np.float64) for i in frames}
    near = {i: neighbours(i, frames, trusted, s) for i in frames}

    fused = dict(depths)
    for i in trusted:
        fused[i] = fuse_frame(depths[i], projected_values(i, depths, frames, near[i]), s)
    planes = world_planes(fused, frames, trusted, s)

    corrected = {i: correct_frame(fused[i], projected_values(i, fused, frames, near[i]), s) for i in frames}
    out: dict[int, DepthPrior] = {}
    outcomes = {PASSED: 0, FALLBACK: 0, DEPTH_PRIOR: 0}
    reasons: dict[str, int] = {}
    flattened = filled = changed = 0
    for i, frame in frames.items():
        depth, plane_normals, count = flatten_frame(corrected[i], frame, planes, s)
        depth = despeckle_frame(depth, s)
        offset, error, points = point_errors(depth, frame.points)
        outcome, reason = frame_choice(i in trusted, offset, error, points, s)
        outcomes[outcome] += 1
        if outcome == DEPTH_PRIOR:
            reasons[reason or ""] = reasons.get(reason or "", 0) + 1
            out[i] = frame.prior
            continue
        flattened += count
        original = frame.prior.depth
        added = _has(depth) & ~(original > 0)
        filled += int(added.sum())
        result = np.where(_has(depth), depth, 0).astype(np.float32)
        normal = frame.prior.normal
        if normal is not None:
            normal = np.where(added[..., None], 0, normal).astype(np.float32)
            if plane_normals is not None:
                moved = np.isfinite(plane_normals).all(axis=-1)
                facing = camera_facing_normals(np.where(moved[..., None], plane_normals, 0), frame.k)
                normal = np.where(moved[..., None], facing, normal).astype(np.float32)
        if not np.array_equal(result, original):
            changed += 1
        out[i] = DepthPrior(result, normal)
    report = {
        "trusted_frames": len(trusted),
        "world_planes": len(planes),
        "flattened_regions": flattened,
        "filled_pixels": filled,
        "changed_frames": changed,
        "outcomes": outcomes,
        "depth_prior_reasons": reasons,
    }
    return out, report
