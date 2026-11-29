"""Refine planar depth in regions supported by different views of the same capture."""

from __future__ import annotations

import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from pipeline.priors import DepthPrior, image_rgb, pixel_rays, resized_intrinsics
from pipeline.scene import TrainingScene
from pipeline.settings import WallSettings


@dataclass(frozen=True)
class WallView:
    depth: np.ndarray
    detail: np.ndarray
    k: np.ndarray
    pose: np.ndarray


def planar_regions(depth: np.ndarray, normal: np.ndarray, settings: WallSettings) -> list[np.ndarray]:
    """Connected patch indices bounded by changes in depth or surface normal."""
    from scipy import ndimage

    length = np.linalg.norm(normal, axis=-1)
    valid = (depth > 0) & (length > 0.5)
    unit = np.divide(normal, length[..., None], out=np.zeros_like(normal), where=valid[..., None])
    interior = valid.copy()
    for axis in (0, 1):
        z, n, inner = (np.swapaxes(a, 0, axis) for a in (depth, unit, interior))
        continuous = np.abs(z[1:] - z[:-1]) <= settings.depth_edge * np.minimum(z[1:], z[:-1])
        continuous &= np.einsum("...i,...i->...", n[1:], n[:-1]) >= settings.normal_agreement
        inner[1:] &= continuous
        inner[:-1] &= continuous
    labels, count = ndimage.label(interior)
    flat = labels.ravel()
    sizes = np.bincount(flat, minlength=count + 1)
    # Group once so numerous small fragments do not cause a full image scan per region.
    order = np.argsort(flat, kind="stable")
    bounds = np.concatenate(([0], np.cumsum(sizes)))
    large = np.flatnonzero(sizes[1:] >= settings.min_patch_pixels) + 1
    return [order[bounds[i] : bounds[i + 1]] for i in large]


def _plane_depth(rays: np.ndarray, depth: np.ndarray, normal: np.ndarray, s: WallSettings) -> np.ndarray | None:
    # A world-space plane has affine inverse depth on pinhole rays.
    sample = np.linspace(0, len(depth) - 1, min(len(depth), 4096), dtype=int)
    inv = 1 / depth[sample]
    design = rays[sample]
    coeff, _, rank, _ = np.linalg.lstsq(design, inv, rcond=None)
    if rank < 3:
        return None
    residual = np.abs(design @ coeff - inv) / inv
    trusted = residual <= s.plane_residual
    if np.mean(trusted) < 0.9:
        return None
    coeff, _, rank, _ = np.linalg.lstsq(design[trusted], inv[trusted], rcond=None)
    agreement = np.abs(normal[sample] @ (coeff / max(np.linalg.norm(coeff), 1e-12)))
    if rank < 3 or np.median(agreement) < s.normal_agreement:
        return None
    inverse_depth = rays @ coeff
    if np.any(inverse_depth <= 0):
        return None
    return 1 / inverse_depth


def _project(
    view: WallView, source: WallView, rays: np.ndarray, depths: np.ndarray, tolerance: float
) -> tuple[np.ndarray, np.ndarray]:
    from scipy import ndimage

    rot = source.pose[:3, :3] @ view.pose[:3, :3].T
    offset = source.pose[:3, 3] - rot @ view.pose[:3, 3]
    points = (rays @ rot.T)[None, ...] * depths[..., None] + offset
    z = points[..., 2]
    xy = np.divide(points @ source.k[:2].T, np.where(z > 0, z, 1)[..., None]) - 0.5
    pixels = np.stack((xy[..., 1], xy[..., 0]))
    sampled = ndimage.map_coordinates(source.detail, pixels, order=1, mode="constant", cval=np.nan)
    reference_z = ndimage.map_coordinates(source.depth, pixels, order=0, mode="constant", cval=0)
    valid = (
        (depths > 0)
        & (z > 0)
        & (reference_z > 0)
        & (np.abs(z - reference_z) <= tolerance * reference_z)
        & np.isfinite(sampled)
    )
    return sampled, valid


def _correlation(reference: np.ndarray, sample: np.ndarray, min_texture: float) -> float:
    x, y = reference - reference.mean(), sample - sample.mean()
    scale_x, scale_y = np.linalg.norm(x), np.linalg.norm(y)
    if min(scale_x, scale_y) < np.sqrt(len(x)) * min_texture:
        return np.nan
    return float((x @ y) / (scale_x * scale_y))


def _paired_gains(
    target: WallView, source: WallView, rays: np.ndarray, depths: np.ndarray, reference: np.ndarray, s: WallSettings
) -> list[float]:
    # Pair each proposed depth with the old depth on the same visible set of pixels.
    projected, valid = _project(target, source, rays, depths, s.max_reprojection_error)
    gains = []
    for i in range(1, len(depths)):
        paired = valid[0] & valid[i]
        if paired.sum() < s.min_samples:
            gains.append(np.nan)
            continue
        old = _correlation(reference[paired], projected[0, paired], s.min_texture)
        new = _correlation(reference[paired], projected[i, paired], s.min_texture)
        gains.append(new - old)
    return gains


def _trusted_candidate(gains: np.ndarray, minimum: float) -> int | None:
    """Pick on alternating source views, then confirm on at least two held-out views."""
    fit, held = gains[::2], gains[1::2]
    scores = np.full(gains.shape[1], -np.inf)
    for i, values in enumerate(fit.T):
        finite = values[np.isfinite(values)]
        if len(finite) >= 2:
            scores[i] = np.median(finite)
    candidate = int(np.argmax(scores))
    confirm = held[:, candidate]
    confirm = confirm[np.isfinite(confirm)]
    if scores[candidate] < minimum or len(confirm) < 2 or np.median(confirm) < minimum:
        return None
    return candidate


def refine_view(
    view: WallView, normal: np.ndarray, sources: Sequence[WallView], s: WallSettings, *, deadline: float = np.inf
) -> tuple[np.ndarray, int]:
    """Update only supported pixels in planar patches whose depth improves photo agreement."""
    result = view.depth.copy()
    corrected = 0
    if len(sources) < 4:
        return result, corrected
    for region in planar_regions(view.depth, normal, s):
        if time.monotonic() >= deadline:
            break
        y, x = np.unravel_index(region, view.depth.shape)
        rays = pixel_rays(view.k, x, y)
        original = view.depth[y, x]
        plane = _plane_depth(rays, original, normal[y, x], s)
        if plane is None:
            continue
        scores = view.detail[y, x]
        sample = np.linspace(0, len(x) - 1, min(len(x), s.max_samples), dtype=int)
        if scores[sample].std() < s.min_texture:
            continue
        variants = np.asarray(s.scales)[:, None] * plane[sample]
        close = np.abs(variants / original[sample] - 1) <= s.max_change
        depths = np.vstack((original[sample], np.where(close, variants, 0)))
        gains = np.asarray([_paired_gains(view, source, rays[sample], depths, scores[sample], s) for source in sources])
        candidate = _trusted_candidate(gains, s.min_score_gain)
        if candidate is None:
            continue
        proposed = plane * s.scales[candidate]
        within = np.abs(proposed / original - 1) <= s.max_change
        result[y[within], x[within]] = proposed[within]
        corrected += 1
    return result, corrected


def refine_walls(
    scene: TrainingScene, priors: Mapping[int, DepthPrior], s: WallSettings
) -> tuple[dict[int, DepthPrior], dict]:
    """Refine a bounded set of priors without letting one frame's output change another's input."""
    from scipy import ndimage

    deadline = time.monotonic() + s.budget_s
    views = {}
    for i, prior in priors.items():
        rgb = image_rgb(scene.image_paths[i], max(prior.depth.shape))
        grey = rgb @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
        detail = grey - ndimage.gaussian_filter(grey, sigma=2)
        k = resized_intrinsics(scene.K[i], scene.sizes[i], prior.depth.shape)
        views[i] = WallView(prior.depth, detail, k, scene.world_to_cam[i])

    frames = sorted(range(len(scene.names)), key=scene.names.__getitem__)
    order = {index: number for number, index in enumerate(frames)}
    result = dict(priors)
    patches = refined = checked = 0
    # Stagger the order so a deadline still gives progress throughout the clip.
    for i in sorted(views, key=lambda i: (order[i] % 4, order[i])):
        if time.monotonic() >= deadline:
            break
        normal = priors[i].normal
        if normal is None:
            continue
        gaps = [j for j in views if s.min_view_gap <= abs(order[i] - order[j]) <= s.max_frame_gap]
        ranked = sorted(gaps, key=lambda j: (abs(order[i] - order[j]), order[j]))
        sources: list[int] = []
        for j in ranked:
            if all(abs(order[j] - order[pick]) >= s.min_view_gap for pick in sources):
                sources.append(j)
            if len(sources) >= s.max_sources:
                break
        depth, accepted = refine_view(views[i], normal, [views[j] for j in sources], s, deadline=deadline)
        checked += 1
        if accepted:
            result[i] = DepthPrior(depth)
            refined += 1
            patches += accepted
    return result, {"checked_frames": checked, "refined_frames": refined, "refined_patches": patches}
