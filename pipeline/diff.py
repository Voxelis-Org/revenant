"""Diff of two commits (build order step 3), in the older commit's frame.

A port of the earlier work's render-based comparison (omnisplat view_changes.py, 2026-11-18),
which found test2's three removed objects (booklet, oil bottle, red box) with no floaters around
them. Every Gaussian of both splats is judged per camera view, with depth renders:

1. Own surface: each splat is rendered from its own cameras. A Gaussian within `real_margin`
   (relative depth) of its own rendered surface in `min_real_views` views is a real part; the
   rest are floaters.
2. Floater-free renders: each splat again with only its real parts of opacity >= min_opacity,
   so fuzz in front of a surface cannot hide what lies behind it.
3. The other commit's cameras look at each Gaussian through the other splat's floater-free
   render. Where they saw past it (the other surface lies beyond it) in at least
   `min_gone_views` views and `gone_share` of the views that judged it, it is gone: removed for
   an older Gaussian, added for a newer one. Views where it was hidden say nothing. Fewer than
   `min_other_views` judging views: the other video never filmed it (unfilmed).
4. Gone Gaussians are grouped on a voxel grid; a group counts with at least `min_cluster` of
   them (or, when `min_cluster_floor` is set, at least that many and a 2-98 % extent of at least
   `min_region_share` of the box diagonal), and then its loosely gone neighbours come along so
   the whole object is marked. Slivers along an edge (a lid a little more open) are dropped.
5. Colour evidence (T16): a newer Gaussian the depth test calls the same is rendered by both
   commits' floater-free splats from both videos' cameras. Where it lies on both rendered
   surfaces, the two colours are compared (per-view gain match for exposure, then a Lab distance).
   Different in at least `min_colour_views` views and `colour_share` of those compared: changed
   appearance (a curtain or a poster swapped), grouped like the gone ones.

Before the comparison the newer splat is refined onto the older one by trimmed ICP of their
solid Gaussians' centres (what changed stays out of the trimmed share).

Shown (product.md): the newer commit as filmed, its added parts tinted green and its parts of
changed appearance amber; the removed parts of the older commit solid red where they stood; the
older parts the newer video never looked at in grey. Floaters (Gaussians floating in front of
their own surface in most of their views) are left out of the diff and of the aligned copies, so
the views show no garbage.

The renderer comes in as a factory (gsplat on the Modal GPU, a numpy z-buffer in tests).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from pipeline.scene import TrainingScene
from pipeline.settings import DiffSettings
from pipeline.splat_ply import GaussianArrays

SH_C0 = 0.28209479177387814
SAME, ADDED, REMOVED, APPEARANCE, UNFILMED, FLOATER = 1, 2, 3, 4, 5, 7
NAMES = {
    SAME: "same",
    ADDED: "added",
    REMOVED: "removed",
    APPEARANCE: "appearance",
    UNFILMED: "unfilmed",
    FLOATER: "floater",
}
MARGINS = (0.01, 0.02, 0.03, 0.05, 0.08)  # relative depth margins the evidence is counted at
GREEN = np.array([0.1, 1.0, 0.3])  # added (earlier work's ADDED_TINT)
RED = np.array([1.0, 0.12, 0.2])  # removed (earlier work's REMOVED_TINT)
AMBER = np.array([1.0, 0.7, 0.05])  # changed appearance (T16; web/viewer.js APPEARANCE "#ffb30d")

# (world_to_cam 4x4, K 3x3, width, height) -> (rgb (H, W, 3), depth (H, W), alpha (H, W))
Render = Callable[[np.ndarray, np.ndarray, int, int], tuple[np.ndarray, np.ndarray, np.ndarray]]
RendererFactory = Callable[[GaussianArrays], Render]
View = tuple[np.ndarray, np.ndarray, int, int]


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(np.asarray(x, dtype=np.float64), -60, 60)))


def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def rotation_to_quat(r: np.ndarray) -> np.ndarray:
    """(3, 3) rotation -> (w, x, y, z) unit quaternion, w >= 0."""
    m = np.asarray(r, dtype=np.float64)
    tr = np.trace(m)
    if tr > 0:
        s = 2.0 * np.sqrt(tr + 1.0)
        q = [0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s]
    else:
        i = int(np.argmax(np.diag(m)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = 2.0 * np.sqrt(1.0 + m[i, i] - m[j, j] - m[k, k])
        q = [0.0, 0.0, 0.0, 0.0]
        q[0] = (m[k, j] - m[j, k]) / s
        q[1 + i] = 0.25 * s
        q[1 + j] = (m[j, i] + m[i, j]) / s
        q[1 + k] = (m[k, i] + m[i, k]) / s
    q = np.array(q)
    q /= np.linalg.norm(q)
    return q if q[0] >= 0 else -q


def quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Hamilton product a * b; a is (4,) or (N, 4), b is (N, 4); (w, x, y, z)."""
    a = np.broadcast_to(np.asarray(a, dtype=np.float64), np.shape(b))
    b = np.asarray(b, dtype=np.float64)
    aw, ax, ay, az = a.T
    bw, bx, by, bz = b.T
    return np.stack(
        [
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ],
        axis=1,
    )


def colours(g: GaussianArrays) -> np.ndarray:
    return np.clip(0.5 + SH_C0 * np.asarray(g.f_dc, dtype=np.float64), 0.0, 1.0)


def sh0(
    positions: np.ndarray, rgb: np.ndarray, alpha: np.ndarray, scales: np.ndarray, rotations: np.ndarray
) -> GaussianArrays:
    """A degree-0 splat from plain arrays (tests and simple callers)."""
    n = len(positions)
    return GaussianArrays(
        sh_degree=0,
        positions=np.asarray(positions, dtype=np.float32),
        normals=None,
        f_dc=((np.asarray(rgb) - 0.5) / SH_C0).astype(np.float32),
        f_rest=np.zeros((n, 3, 0), dtype=np.float32),
        opacity=logit(alpha).astype(np.float32),
        scales=np.asarray(scales, dtype=np.float32),
        rotations=np.asarray(rotations, dtype=np.float32),
        extras={},
    )


def subset(g: GaussianArrays, mask: np.ndarray) -> GaussianArrays:
    m = np.asarray(mask, dtype=bool)
    return GaussianArrays(
        sh_degree=g.sh_degree,
        positions=g.positions[m],
        normals=None if g.normals is None else g.normals[m],
        f_dc=g.f_dc[m],
        f_rest=g.f_rest[m],
        opacity=g.opacity[m],
        scales=g.scales[m],
        rotations=g.rotations[m],
        extras={k: v[m] for k, v in g.extras.items()},
    )


def move_rigid(g: GaussianArrays, rotation: np.ndarray, shift: np.ndarray) -> GaussianArrays:
    """`g` moved by x' = R x + t (positions and orientations). View-dependent colour is left as
    it is, which is right for the small turns of a fine alignment."""
    rot = np.asarray(g.rotations, dtype=np.float64)
    rot = rot / np.maximum(np.linalg.norm(rot, axis=1, keepdims=True), 1e-12)
    pos = np.asarray(g.positions, dtype=np.float64) @ np.asarray(rotation).T + np.asarray(shift)
    return GaussianArrays(
        sh_degree=g.sh_degree,
        positions=pos.astype(np.float32),
        normals=None,
        f_dc=g.f_dc,
        f_rest=g.f_rest,
        opacity=g.opacity,
        scales=g.scales,
        rotations=quat_mul(rotation_to_quat(rotation), rot).astype(np.float32),
        extras=dict(g.extras),
    )


# --- views and evidence ------------------------------------------------------------------------


def camera_views(scene: TrainingScene, max_views: int, max_edge: int) -> list[View]:
    """Up to `max_views` cameras spread evenly over the video, intrinsics scaled so the longest
    image edge is at most `max_edge` pixels. Pure."""
    n = len(scene.names)
    idx = range(n) if n <= max_views else np.linspace(0, n - 1, max_views).round().astype(int).tolist()
    out = []
    for i in sorted(set(idx)):
        w, h = int(scene.sizes[i, 0]), int(scene.sizes[i, 1])
        f = min(1.0, max_edge / max(w, h))
        k = np.asarray(scene.K[i], dtype=np.float64).copy()
        k[:2] *= f
        out.append((np.asarray(scene.world_to_cam[i], dtype=np.float64), k, max(1, round(w * f)), max(1, round(h * f))))
    return out


def pixels(xyz: np.ndarray, view: View) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """(index, u, v, depth) of the centres `xyz` in front of the camera and inside the image:
    their row in `xyz`, integer pixel column and row, and camera depth. Pure."""
    w2c, k, w, h = view
    p = xyz @ w2c[:3, :3].T.astype(xyz.dtype) + w2c[:3, 3].astype(xyz.dtype)
    z = p[:, 2]
    front = z > 1e-6
    with np.errstate(divide="ignore", invalid="ignore"):
        u = np.floor(k[0, 0] * p[:, 0] / z + k[0, 2])
        v = np.floor(k[1, 1] * p[:, 1] / z + k[1, 2])
    idx = np.flatnonzero(front & (u >= 0) & (u < w) & (v >= 0) & (v < h))
    return idx, u[idx].astype(np.int64), v[idx].astype(np.int64), z[idx]


def depth_relation(xyz: np.ndarray, view: View, depth: np.ndarray, alpha: np.ndarray, min_alpha: float) -> np.ndarray:
    """(rendered depth - Gaussian depth) / Gaussian depth at each centre's pixel; NaN where the
    centre is out of view or the pixel is covered less than `min_alpha`. Pure."""
    rel = np.full(len(xyz), np.nan, dtype=np.float32)
    idx, ui, vi, zi = pixels(xyz, view)
    covered = alpha[vi, ui] >= min_alpha
    idx, ui, vi, zi = idx[covered], ui[covered], vi[covered], zi[covered]
    rel[idx] = (depth[vi, ui] - zi) / zi
    return rel


@dataclass
class Evidence:
    """Per Gaussian, counted over views: views that judged it, and at each margin of MARGINS
    those where it lay on the rendered surface, in front of it (the camera saw past it) and
    behind it (hidden)."""

    views: np.ndarray  # (N,) uint16
    on: np.ndarray  # (N, M) uint16
    past: np.ndarray  # (N, M) uint16
    front: np.ndarray  # (N, M) uint16


def gather(xyz: np.ndarray, views: list[View], render: Render, min_alpha: float) -> Evidence:
    """Evidence of the points `xyz` from `views` of one render. Pure apart from `render`."""
    xyz = np.asarray(xyz, dtype=np.float32)
    n, m = len(xyz), len(MARGINS)
    ev = Evidence(np.zeros(n, np.uint16), *(np.zeros((n, m), np.uint16) for _ in range(3)))
    for view in views:
        w2c, k, w, h = view
        _, depth, alpha = render(w2c, k, w, h)
        rel = depth_relation(xyz, view, np.asarray(depth), np.asarray(alpha), min_alpha)
        seen = np.isfinite(rel)
        ev.views += seen
        r = np.nan_to_num(rel)
        for j, margin in enumerate(MARGINS):
            ev.on[:, j] += seen & (np.abs(r) <= margin)
            ev.past[:, j] += seen & (r > margin)
            ev.front[:, j] += seen & (r < -margin)
    return ev


def margin_index(m: float) -> int:
    return int(np.argmin([abs(m - x) for x in MARGINS]))


def is_real(own: Evidence, s: DiffSettings) -> np.ndarray:
    return own.on[:, margin_index(s.real_margin)] >= s.min_real_views


def gone(other: Evidence, margin: float, min_views: int, share: float) -> tuple[np.ndarray, np.ndarray]:
    """(gone, judged views): seen past in >= min_views views and >= share of those that judged
    it (views where it was hidden do not judge). Pure."""
    j = margin_index(margin)
    past = other.past[:, j].astype(np.float64)
    judged = other.views.astype(np.float64) - other.front[:, j]
    return (past >= min_views) & (past >= share * np.maximum(judged, 1)), judged


def classify(own: Evidence, other: Evidence, opacity: np.ndarray, s: DiffSettings) -> np.ndarray:
    """SAME, REMOVED (gone; read as ADDED for the newer splat), UNFILMED or FLOATER. Pure."""
    g, judged = gone(other, s.gone_margin, s.min_gone_views, s.gone_share)
    labels = np.full(len(judged), SAME, np.uint8)
    labels[judged < s.min_other_views] = UNFILMED
    labels[g & (judged >= s.min_other_views)] = REMOVED
    labels[~is_real(own, s) | (np.asarray(opacity) < s.min_opacity)] = FLOATER
    return labels


def loosely_gone(own: Evidence, other: Evidence, s: DiffSettings) -> np.ndarray:
    """A weaker gone: seen past by `loose_margin` in half the judging views (two at least)."""
    g, _ = gone(other, s.loose_margin, 2, 0.5)
    return is_real(own, s) & g


def floaters(own: Evidence, own_clean: Evidence, s: DiffSettings) -> np.ndarray:
    """Garbage: not on its own surface, and in front of its own floater-free surface in most
    of its views (free space between the camera and the scene). Pure."""
    g, _ = gone(own_clean, s.floater_margin, s.floater_min_views, s.floater_share)
    return ~is_real(own, s) & g


def repeat_conflicts(
    removed: np.ndarray,
    added: np.ndarray,
    repeat: GaussianArrays,
    scene: TrainingScene,
    make_renderer: RendererFactory,
    s: DiffSettings,
) -> tuple[np.ndarray, np.ndarray]:
    """Veto geometric changes contradicted by a repeat capture of the older state.

    The repeat and its cameras must already be in the older frame. Occluded,
    unobserved and conflicting observations leave the original verdict intact.
    """
    views = camera_views(scene, s.max_views, s.max_edge)
    support = gather(repeat.positions, views, make_renderer(repeat), s.min_alpha)
    surface = is_real(support, s) & (sigmoid(repeat.opacity) >= s.min_opacity)
    points = np.concatenate((removed, added), axis=0)
    evidence = gather(points, views, make_renderer(subset(repeat, surface)), s.min_alpha)
    present = is_real(evidence, s)
    absent, _ = gone(evidence, s.gone_margin, s.min_gone_views, s.gone_share)
    n = len(removed)
    return absent[:n] & ~present[:n], present[n:] & ~absent[n:]


# --- colour evidence (T16) -----------------------------------------------------------------------

_XYZ = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]])
_WHITE = _XYZ.sum(axis=1)  # D65 white of linear sRGB (1, 1, 1)


def linear_rgb(rgb: np.ndarray) -> np.ndarray:
    """sRGB (0..1) to linear light. Pure."""
    c = np.clip(np.asarray(rgb, dtype=np.float64), 0.0, 1.0)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def lab(linear: np.ndarray) -> np.ndarray:
    """Linear sRGB (N, 3) to CIE Lab (D65). Pure."""
    t = np.asarray(linear, dtype=np.float64) @ _XYZ.T / _WHITE
    d = 6 / 29
    f = np.where(t > d**3, np.cbrt(np.maximum(t, 0)), t / (3 * d * d) + 4 / 29)
    return np.stack([116 * f[:, 1] - 16, 500 * (f[:, 0] - f[:, 1]), 200 * (f[:, 1] - f[:, 2])], axis=1)


def _box_blur(image: np.ndarray, radius: int) -> np.ndarray:
    """Mean over a (2r+1)^2 window (edges use the pixels inside the image). Pure."""
    a = np.asarray(image, dtype=np.float64)
    if radius <= 0:
        return a
    squeeze = a.ndim == 2
    a = a[..., None] if squeeze else a
    h, w = a.shape[:2]
    c = np.zeros((h + 1, w + 1, a.shape[2]))
    c[1:, 1:] = a.cumsum(0).cumsum(1)
    y0, y1 = np.clip(np.arange(h) - radius, 0, h), np.clip(np.arange(h) + radius + 1, 0, h)
    x0, x1 = np.clip(np.arange(w) - radius, 0, w), np.clip(np.arange(w) + radius + 1, 0, w)
    total = c[y1][:, x1] - c[y0][:, x1] - c[y1][:, x0] + c[y0][:, x0]
    out = total / ((y1 - y0)[:, None, None] * (x1 - x0)[None, :, None])
    return out[..., 0] if squeeze else out


def _straight_colour(rgb: np.ndarray, alpha: np.ndarray, radius: int) -> np.ndarray:
    """The rendered colour blurred and divided by its blurred coverage: gsplat draws on no
    background, so its colour is premultiplied by alpha. Pure."""
    a = _box_blur(np.asarray(alpha, dtype=np.float64), radius)
    return _box_blur(np.asarray(rgb, dtype=np.float64)[..., :3], radius) / np.maximum(a, 1e-6)[..., None]


def colour_distance(a: np.ndarray, b: np.ndarray, luma_weight: float) -> np.ndarray:
    """Lab distance between sRGB colours `a` and `b` (N, 3) after `a` is matched to `b` by one
    gain per channel in linear light (median over the N), so an exposure or white-balance change
    between the videos counts as no change. Lightness is weighted by `luma_weight`. Pure."""
    la, lb = linear_rgb(a), linear_rgb(b)
    gain = np.clip(np.median(lb, axis=0) / np.maximum(np.median(la, axis=0), 1e-4), 0.25, 4.0)
    d = lab(np.clip(la * gain, 0.0, 1.0)) - lab(lb)
    d[:, 0] *= luma_weight
    return np.linalg.norm(d, axis=1)


def colour_evidence(
    xyz: np.ndarray, views: list[View], render_a: Render, render_b: Render, s: DiffSettings
) -> tuple[np.ndarray, np.ndarray]:
    """(compared, different) view counts per point: views where the point lies within
    `colour_depth_margin` of both renders' surfaces, and those of them whose colours differ by
    more than `colour_margin` (colour_distance). Views with fewer than `colour_min_pixels`
    compared points are skipped (too few for the gain match). Pure apart from the renders."""
    xyz = np.asarray(xyz, dtype=np.float32)
    compared = np.zeros(len(xyz), np.uint16)
    different = np.zeros(len(xyz), np.uint16)
    if len(xyz) == 0:
        return compared, different
    for view in views:
        w2c, k, w, h = view
        rgb_a, depth_a, alpha_a = (np.asarray(x) for x in render_a(w2c, k, w, h))
        rgb_b, depth_b, alpha_b = (np.asarray(x) for x in render_b(w2c, k, w, h))
        rel_a = depth_relation(xyz, view, depth_a, alpha_a, s.min_alpha)
        rel_b = depth_relation(xyz, view, depth_b, alpha_b, s.min_alpha)
        with np.errstate(invalid="ignore"):
            both = (np.abs(rel_a) <= s.colour_depth_margin) & (np.abs(rel_b) <= s.colour_depth_margin)
        if both.sum() < s.colour_min_pixels:
            continue
        idx, ui, vi, _ = pixels(xyz, view)
        pick = both[idx]
        idx, ui, vi = idx[pick], ui[pick], vi[pick]
        ca = _straight_colour(rgb_a, alpha_a, s.colour_blur)[vi, ui]
        cb = _straight_colour(rgb_b, alpha_b, s.colour_blur)[vi, ui]
        compared[idx] += 1
        different[idx] += colour_distance(ca, cb, s.colour_luma_weight) > s.colour_margin
    return compared, different


def appearance_changed(compared: np.ndarray, different: np.ndarray, s: DiffSettings) -> tuple[np.ndarray, np.ndarray]:
    """(changed, loosely changed): different in >= min_colour_views views and >= colour_share of
    those compared; the loose test (two views and half of them) brings a group's edges along. Pure."""
    c = np.maximum(np.asarray(compared, dtype=np.float64), 1)
    d = np.asarray(different, dtype=np.float64)
    strict = (d >= s.min_colour_views) & (d >= s.colour_share * c)
    loose = (d >= 2) & (d >= 0.5 * c)
    return strict, loose


# --- grouping ----------------------------------------------------------------------------------


def _components(keys: np.ndarray, reach: int) -> np.ndarray:
    """Connected components of integer cells (K, 3), two cells joined when their L1 distance is
    at most `reach`. Returns a label per cell. Pure numpy (sorted codes + pointer jumping)."""
    k = len(keys)
    labels = np.arange(k)
    if k < 2:
        return labels
    base = keys.min(axis=0) - reach - 1
    span = keys.max(axis=0) - base + reach + 2
    code_of = lambda c: ((c[:, 0] - base[0]) * span[1] + (c[:, 1] - base[1])) * span[2] + (c[:, 2] - base[2])  # noqa: E731
    codes = code_of(keys)
    order = np.argsort(codes)
    sorted_codes = codes[order]
    offsets = [
        (dx, dy, dz)
        for dx in range(-reach, reach + 1)
        for dy in range(-reach, reach + 1)
        for dz in range(-reach, reach + 1)
        if abs(dx) + abs(dy) + abs(dz) <= reach and (dx, dy, dz) > (0, 0, 0)
    ]
    src, dst = [], []
    for off in offsets:
        c = code_of(keys + np.array(off))
        pos = np.clip(np.searchsorted(sorted_codes, c), 0, k - 1)
        hit = sorted_codes[pos] == c
        src.append(np.flatnonzero(hit))
        dst.append(order[pos[hit]])
    a, b = np.concatenate(src), np.concatenate(dst)
    if len(a) == 0:
        return labels
    while True:
        before = labels.copy()
        low = np.minimum(labels[a], labels[b])
        np.minimum.at(labels, a, low)
        np.minimum.at(labels, b, low)
        labels = labels[labels]
        if np.array_equal(before, labels):
            return labels


def keep_clusters(
    xyz: np.ndarray,
    changed: np.ndarray,
    loose: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
    s: DiffSettings,
    stats: dict | None = None,
) -> tuple[np.ndarray, list[dict]]:
    """Groups of changed Gaussians inside the box [lo, hi]. Changed and loosely changed ones are
    grouped together on a grid of `cluster_voxels` cells along the box's longest side; a group
    counts when it holds at least `min_cluster` changed ones, or at least `min_cluster_floor`
    (when set) and a 2-98 % box whose diagonal is `min_region_share` of the box's diagonal; then
    all its members count. Smaller groups (min_cluster / 4) within `join_share` of the box size
    join a kept one. Slivers (second extent under max_thinness of the longest) are dropped.
    Returns (kept mask, groups)."""
    xyz = np.asarray(xyz, dtype=np.float64)
    changed = np.asarray(changed, dtype=bool)
    size = float((hi - lo).max())
    diagonal = float(np.linalg.norm(np.asarray(hi, dtype=np.float64) - lo))
    voxel = size / s.cluster_voxels
    keep = np.zeros(len(xyz), bool)
    with np.errstate(invalid="ignore"):
        inside = np.isfinite(xyz).all(axis=1) & ((xyz >= lo) & (xyz <= hi)).all(axis=1)
    members = np.flatnonzero((changed | loose) & inside)
    if len(members) == 0:
        if stats is not None:
            stats.update(candidates=0, largest_groups=[], largest_group_extents=[], floor_groups=0)
        return keep, []
    cells = np.floor((xyz[members] - lo) / voxel).astype(np.int64)
    keys, cell_of = np.unique(cells, axis=0, return_inverse=True)
    cell_of = cell_of.reshape(-1)
    per = _components(keys, 2 * s.join_cells + 1)[cell_of]  # dilating each cell by join_cells
    strict = np.bincount(per, weights=changed[members].astype(np.float64), minlength=per.max() + 1)
    order = np.argsort(per, kind="stable")
    cuts = np.flatnonzero(np.diff(per[order])) + 1
    rows_of = {int(per[chunk[0]]): members[chunk] for chunk in np.split(order, cuts)}

    def extent(g: int) -> float:
        """The group's 2-98 % box diagonal as a share of the box's diagonal."""
        p = xyz[rows_of[g]]
        return float(np.linalg.norm(np.percentile(p, 98, axis=0) - np.percentile(p, 2, axis=0)) / max(diagonal, 1e-12))

    seeds = np.flatnonzero(strict >= s.min_cluster)
    floor_seeds = []
    if s.min_cluster_floor > 0:
        for g in np.flatnonzero((strict >= s.min_cluster_floor) & (strict < s.min_cluster)).tolist():
            if extent(g) >= s.min_region_share:
                floor_seeds.append(g)
        seeds = np.sort(np.concatenate([seeds, np.asarray(floor_seeds, dtype=seeds.dtype)]))
    if stats is not None:  # what the grouping saw, to tune min_cluster and the floor from real runs
        top = np.argsort(strict, kind="stable")[::-1][:8]
        top = top[strict[top] > 0]
        stats["candidates"] = int(changed[members].sum())
        stats["largest_groups"] = [int(strict[g]) for g in top]
        stats["largest_group_extents"] = [round(extent(int(g)), 5) for g in top]  # share of the box diagonal
        stats["floor_groups"] = len(floor_seeds)
    small = np.flatnonzero((strict >= max(1, s.min_cluster // 4)) & (strict < s.min_cluster))
    reach = s.join_share * size
    group_of = {int(g): int(g) for g in seeds}
    if len(seeds) and len(small):
        coarse = np.floor(xyz[members] / max(reach, 1e-12)).astype(np.int64)
        for g in seeds:
            seed_cells = {tuple(c) for c in np.unique(coarse[per == g], axis=0).tolist()}
            for h in small.tolist():
                if h in group_of:
                    continue
                cells_h = np.unique(coarse[per == h], axis=0)
                near = any(
                    (x + dx, y + dy, z + dz) in seed_cells
                    for x, y, z in cells_h.tolist()
                    for dx in (-1, 0, 1)
                    for dy in (-1, 0, 1)
                    for dz in (-1, 0, 1)
                )
                if near:
                    group_of[h] = int(g)
    groups = []
    for g in seeds.tolist():
        parts = [h for h, root in group_of.items() if root == g]
        m = members[np.isin(per, parts)]
        p = xyz[m]
        w = np.sqrt(np.maximum(np.linalg.eigvalsh(np.cov(p.T)), 0)) if len(p) > 3 else np.zeros(3)
        if w[2] <= 0 or w[1] < s.max_thinness * w[2]:
            continue  # a sliver along an edge
        keep[m] = True
        a, b = np.percentile(p, 2, axis=0), np.percentile(p, 98, axis=0)
        groups.append(
            {
                "gaussians": int(len(m)),
                "centre": ((a + b) / 2).tolist(),
                "size": (b - a).tolist(),
                "box_min": a.tolist(),
                "box_max": b.tolist(),
            }
        )
    groups.sort(key=lambda g: -g["gaussians"])
    return keep, groups


def camera_centres(scene: TrainingScene) -> np.ndarray:
    """(I, 3) camera centres, -R^T t of each world-to-camera matrix. Pure."""
    w2c = np.asarray(scene.world_to_cam, dtype=np.float64).reshape(-1, 4, 4)
    return -np.einsum("ikj,ik->ij", w2c[:, :3, :3], w2c[:, :3, 3])


def view_photos(scene: TrainingScene, views: list[View], max_views: int, max_edge: int) -> list[np.ndarray] | None:
    """The video frames behind `camera_views(scene, max_views, max_edge)`, resized to each view,
    as float RGB in 0..1; None when a frame file is missing (then no photo check). Reads files."""
    from PIL import Image

    n = len(scene.names)
    if len(scene.image_paths) != n:
        return None
    idx = range(n) if n <= max_views else np.linspace(0, n - 1, max_views).round().astype(int).tolist()
    out = []
    for i, (_, _, w, h) in zip(sorted(set(idx)), views, strict=True):
        path = Path(scene.image_paths[i])
        if not path.is_file():
            return None
        with Image.open(path) as im:
            out.append(np.asarray(im.convert("RGB").resize((w, h), Image.Resampling.BILINEAR), np.float64) / 255.0)
    return out


def photo_mismatch(
    groups: list[dict],
    xyz: np.ndarray,
    kept: np.ndarray,
    views: list[View],
    photos: list[np.ndarray],
    render: Render,
    s: DiffSettings,
) -> None:
    """Adds `photo_mismatch` to each region: the share of its own views (where its Gaussians lie
    on the rendered surface) in which its own splat's render does not look like the video frame,
    after one gain per channel matched over the whole frame. Haze or a smear left where the video
    barely looked renders a colour the frame never had (bedroom 2026-12-01: a brown smear in
    front of the doorway, called removed against every other video); a real object matches.
    Pure apart from the render."""
    if not groups:
        return
    xyz = np.asarray(xyz, dtype=np.float64)
    members = []
    for group in groups:
        lo, hi = np.asarray(group["box_min"]), np.asarray(group["box_max"])
        with np.errstate(invalid="ignore"):
            members.append(np.flatnonzero(kept & ((xyz >= lo) & (xyz <= hi)).all(axis=1)))
    looked = np.zeros(len(groups))
    wrong = np.zeros(len(groups))
    for view, photo in zip(views, photos, strict=True):
        rgb, depth, alpha = (np.asarray(x) for x in render(*view))
        colour = _straight_colour(rgb, alpha, s.colour_blur)
        covered = alpha >= s.min_alpha
        if covered.sum() < s.colour_min_pixels:
            continue
        lin_r, lin_p = linear_rgb(colour[covered]), linear_rgb(photo[covered])
        gain = np.clip(np.median(lin_p, axis=0) / np.maximum(np.median(lin_r, axis=0), 1e-4), 0.25, 4.0)
        for g, m in enumerate(members):
            if len(m) == 0:
                continue
            pts = xyz[m].astype(np.float32)
            rel = depth_relation(pts, view, depth, alpha, s.min_alpha)
            idx, ui, vi, _ = pixels(pts, view)
            on = np.abs(rel[idx]) <= s.real_margin
            if on.sum() < s.photo_min_points:
                continue
            ui, vi = ui[on], vi[on]
            d = lab(np.clip(linear_rgb(colour[vi, ui]) * gain, 0, 1)) - lab(linear_rgb(photo[vi, ui]))
            d[:, 0] *= s.colour_luma_weight
            looked[g] += 1
            wrong[g] += float(np.median(np.linalg.norm(d, axis=1))) > s.photo_margin
    for g, group in enumerate(groups):
        group["photo_views"] = int(looked[g])
        group["photo_mismatch"] = float(wrong[g] / looked[g]) if looked[g] else None


def drop_mismatched(groups: list[dict], xyz: np.ndarray, kept: np.ndarray, s: DiffSettings) -> list[dict]:
    """Removes from `kept` (in place) the regions whose photo_mismatch is over s.photo_max_mismatch
    and returns the regions left. Their Gaussians stay in the splat, untinted. Pure."""
    xyz = np.asarray(xyz, dtype=np.float64)
    left = []
    for group in groups:
        share = group.get("photo_mismatch")
        if share is not None and group.get("photo_views", 0) >= s.photo_min_views and share > s.photo_max_mismatch:
            lo, hi = np.asarray(group["box_min"]), np.asarray(group["box_max"])
            with np.errstate(invalid="ignore"):
                kept &= ~((xyz >= lo) & (xyz <= hi)).all(axis=1)
            continue
        left.append(group)
    return left


def region_evidence(
    groups: list[dict],
    xyz: np.ndarray,
    kept: np.ndarray,
    own: Evidence,
    opacity: np.ndarray,
    g: GaussianArrays,
    s: DiffSettings,
) -> None:
    """Adds to each region what its own video says about it: the median number of own views that
    judged its Gaussians and that put them on the surface, their mean opacity and median largest
    scale. For telling real objects from haze the other video sees through (bedroom 2026-12-01: a
    20,700-Gaussian removed region in both the change and the no-change diff). Diagnostics only."""
    xyz = np.asarray(xyz, dtype=np.float64)
    j = margin_index(s.real_margin)
    big = np.exp(np.asarray(g.scales, dtype=np.float64).max(axis=1))
    for group in groups:
        lo, hi = np.asarray(group["box_min"]), np.asarray(group["box_max"])
        with np.errstate(invalid="ignore"):
            m = kept & ((xyz >= lo) & (xyz <= hi)).all(axis=1)
        if not m.any():
            continue
        group["own_views"] = float(np.median(own.views[m]))
        group["own_on_views"] = float(np.median(own.on[m, j]))
        group["opacity"] = float(np.mean(opacity[m]))
        group["scale"] = float(np.median(big[m]))


def filmed_box(
    scenes: list[TrainingScene], quantile: float, pad: float, camera_reach: float = 0.0
) -> tuple[np.ndarray, np.ndarray]:
    """The quantile..1-quantile box of both commits' SfM points, grown on every side by `pad`
    of its longest side. With `camera_reach` > 0 the box is also clipped to the cameras' own box
    grown by camera_reach x the median distance from an SfM point to its nearest camera: points
    seen through a window or down a corridor no longer stretch it (furnished room, 2026-12-01:
    a 42-unit box around a 6-unit scene, so the grouping grid was 7x coarser). Pure."""
    pts = np.concatenate([np.asarray(sc.points_xyz, dtype=np.float64).reshape(-1, 3) for sc in scenes])
    pts = pts[np.isfinite(pts).all(axis=1)]
    if len(pts) < 10:
        raise ValueError("the commits have fewer than 10 SfM points between them")
    lo, hi = np.quantile(pts, quantile, axis=0), np.quantile(pts, 1 - quantile, axis=0)
    grow = pad * float((hi - lo).max())
    lo, hi = lo - grow, hi + grow
    if camera_reach <= 0:
        return lo, hi
    cams = np.concatenate([camera_centres(sc) for sc in scenes])
    cams = cams[np.isfinite(cams).all(axis=1)]
    if len(cams) == 0:
        return lo, hi
    sample = pts[np.linspace(0, len(pts) - 1, min(len(pts), 20_000)).astype(np.int64)]
    nearest = np.full(len(sample), np.inf)
    for start in range(0, len(cams), 256):
        d = np.linalg.norm(sample[:, None, :] - cams[None, start : start + 256, :], axis=2)
        nearest = np.minimum(nearest, d.min(axis=1))
    reach = camera_reach * float(np.median(nearest))
    c_lo, c_hi = cams.min(axis=0) - reach, cams.max(axis=0) + reach
    clipped_lo, clipped_hi = np.maximum(lo, c_lo), np.minimum(hi, c_hi)
    if np.any(clipped_hi <= clipped_lo):
        return lo, hi
    return clipped_lo, clipped_hi


# --- fine alignment ------------------------------------------------------------------------------

_OFFSETS = np.array([[i, j, k] for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)])


class GridNN:
    """Nearest neighbour within one cell size, over points thinned to one per cell (numpy)."""

    def __init__(self, points: np.ndarray, cell: float) -> None:
        self.cell = cell
        keys = np.floor(points / cell).astype(np.int64)
        _, first = np.unique(keys, axis=0, return_index=True)
        first = np.sort(first)
        self.points, keys = points[first], keys[first]
        self.base = keys.min(axis=0) - 2
        self.span = keys.max(axis=0) - self.base + 3
        code = self._code(keys)
        order = np.argsort(code)
        self.codes, self.points = code[order], self.points[order]

    def _code(self, keys: np.ndarray) -> np.ndarray:
        k = keys - self.base
        return (k[:, 0] * self.span[1] + k[:, 1]) * self.span[2] + k[:, 2]

    def query(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(distance, nearest point) per query; inf where nothing is within reach."""
        keys = np.floor(q / self.cell).astype(np.int64)
        best = np.full(len(q), np.inf)
        found = np.zeros_like(q)
        inside = np.all((keys - self.base >= 1) & (keys - self.base < self.span - 1), axis=1)
        for off in _OFFSETS:
            code = self._code(keys + off)
            pos = np.clip(np.searchsorted(self.codes, code), 0, len(self.codes) - 1)
            hit = inside & (self.codes[pos] == code)
            d = np.where(hit, np.linalg.norm(self.points[pos] - q, axis=1), np.inf)
            better = d < best
            best[better] = d[better]
            found[better] = self.points[pos[better]]
        return best, found


def _rigid(src: np.ndarray, dst: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    ms, md = src.mean(0), dst.mean(0)
    u, _, vt = np.linalg.svd((dst - md).T @ (src - ms) / len(src))
    sign = np.eye(3)
    if np.linalg.det(u) * np.linalg.det(vt) < 0:
        sign[2, 2] = -1
    r = u @ sign @ vt
    return r, md - r @ ms


@dataclass
class Fit:
    rotation: np.ndarray = field(default_factory=lambda: np.eye(3))
    shift: np.ndarray = field(default_factory=lambda: np.zeros(3))
    before: float = float("nan")  # median distance of the kept pairs, scene units
    after: float = float("nan")
    pairs: int = 0


def icp(source: np.ndarray, target: np.ndarray, start: float, end: float, s: DiffSettings) -> Fit:
    """Trimmed point-to-point ICP moving `source` onto `target`; the search radius shrinks from
    `start` to `end`, and each round only the `icp_keep` closest pairs count. Pure."""
    rng = np.random.default_rng(0)
    if len(source) < 100 or len(target) < 100:
        return Fit()
    src = source[rng.choice(len(source), min(s.icp_max_points, len(source)), replace=False)]

    def spread(r: np.ndarray, t: np.ndarray) -> tuple[float, int]:
        """Trimmed median distance to the target (searched within about 0.3 % of the box, at
        0.2 % resolution), and the pair count."""
        cell = max(end, start / 8)
        d, _ = GridNN(target, cell).query(src @ r.T + t)
        d = np.sort(d[np.isfinite(d)])
        return (float(np.median(d[: max(1, int(s.icp_keep * len(d)))])), len(d)) if len(d) else (float("nan"), 0)

    r_total, t_total = np.eye(3), np.zeros(3)
    before, _ = spread(r_total, t_total)
    for radius in np.geomspace(start, end, s.icp_iterations):
        d, q = GridNN(target, radius / 2).query(src @ r_total.T + t_total)
        ok = np.isfinite(d)
        if ok.sum() < 100:
            break
        pick = ok & (d <= np.quantile(d[ok], s.icp_keep))
        moved = src @ r_total.T + t_total
        r, t = _rigid(moved[pick], q[pick])
        r_total, t_total = r @ r_total, r @ t_total + t
    after, pairs = spread(r_total, t_total)
    return Fit(r_total, t_total, before, after, pairs)


# --- the diff ----------------------------------------------------------------------------------


def _boost(alpha: np.ndarray) -> np.ndarray:
    """Opacity as if the Gaussian were drawn twice: faint parts of a marked object show, opaque
    ones stay as they are."""
    return 1.0 - (1.0 - np.asarray(alpha, dtype=np.float64)) ** 2


def _tinted(g: GaussianArrays, rgb: np.ndarray, alpha: np.ndarray | None, degree: int) -> GaussianArrays:
    """`g` with a flat colour (view-dependent colour zeroed) at SH `degree`."""
    n = len(g.positions)
    k = (degree + 1) ** 2 - 1
    return GaussianArrays(
        sh_degree=degree,
        positions=g.positions,
        normals=None,
        f_dc=((np.clip(rgb, 0, 1) - 0.5) / SH_C0).astype(np.float32),
        f_rest=np.zeros((n, 3, k), dtype=np.float32),
        opacity=g.opacity if alpha is None else logit(alpha).astype(np.float32),
        scales=g.scales,
        rotations=g.rotations,
        extras={},
    )


def _at_degree(g: GaussianArrays, degree: int) -> GaussianArrays:
    k = (degree + 1) ** 2 - 1
    rest = np.zeros((len(g.positions), 3, k), dtype=np.float32)
    have = min(k, g.f_rest.shape[2])
    rest[:, :, :have] = g.f_rest[:, :, :have]
    return GaussianArrays(
        degree,
        g.positions,
        None,
        g.f_dc,
        rest,
        g.opacity,
        g.scales,
        g.rotations,
        {},
    )


def concat(parts: list[tuple[GaussianArrays, int]]) -> GaussianArrays:
    """One splat from parts of one SH degree, with a `change` column holding each part's label."""
    degree = parts[0][0].sh_degree
    cat = lambda name: np.concatenate([getattr(p, name) for p, _ in parts]).astype(np.float32)  # noqa: E731
    change = np.concatenate([np.full(len(p.positions), label, np.float32) for p, label in parts])
    return GaussianArrays(
        degree,
        cat("positions"),
        None,
        cat("f_dc"),
        cat("f_rest"),
        cat("opacity"),
        cat("scales"),
        cat("rotations"),
        {"change": change},
    )


@dataclass(frozen=True)
class DiffResult:
    ok: bool
    reason: str | None
    counts: dict
    diff: GaussianArrays | None
    newer_aligned: GaussianArrays  # the newer splat after the fine alignment, floaters left out
    older_shown: GaussianArrays  # the older splat, floaters left out


def diff_commits(
    older: GaussianArrays,
    newer: GaussianArrays,
    older_scene: TrainingScene,
    newer_scene: TrainingScene,
    make_renderer: RendererFactory,
    s: DiffSettings,
    log: Callable[[str], None] = lambda line: None,
    *,
    repeat_before: tuple[GaussianArrays, TrainingScene] | None = None,
) -> DiffResult:
    """Label both commits and compose the diff splat (module docstring). Both splats and both
    scenes are in the older commit's frame already (place.py). Pure apart from the renderer."""
    lo, hi = filmed_box([older_scene, newer_scene], s.box_quantile, s.box_pad, s.box_camera_reach)
    size = float((hi - lo).max())
    a_old, a_new = sigmoid(older.opacity), sigmoid(newer.opacity)

    def solid(g: GaussianArrays, a: np.ndarray) -> np.ndarray:
        x = np.asarray(g.positions, dtype=np.float64)
        with np.errstate(invalid="ignore"):
            return x[(a > s.icp_min_opacity) & ((x > lo) & (x < hi)).all(axis=1)]

    fit = icp(solid(newer, a_new), solid(older, a_old), s.icp_start * size, s.icp_end * size, s)
    applied = bool(np.isfinite(fit.after) and np.isfinite(fit.before) and fit.after < fit.before)
    if applied:
        newer = move_rigid(newer, fit.rotation, fit.shift)
        w2c = np.asarray(newer_scene.world_to_cam, dtype=np.float64).copy()
        m = np.eye(4)
        m[:3, :3], m[:3, 3] = fit.rotation, fit.shift
        w2c = w2c @ np.linalg.inv(m)
        newer_scene = TrainingScene(**{**newer_scene.__dict__, "world_to_cam": w2c})
    turn = float(np.degrees(np.arccos(np.clip((np.trace(fit.rotation) - 1) / 2, -1, 1))))
    log(f"diff: fine alignment {fit.before:.4g} -> {fit.after:.4g}, applied {applied}")

    views_old = camera_views(older_scene, s.max_views, s.max_edge)
    views_new = camera_views(newer_scene, s.max_views, s.max_edge)
    x_old, x_new = older.positions, newer.positions
    own_old = gather(x_old, views_old, make_renderer(older), s.min_alpha)
    own_new = gather(x_new, views_new, make_renderer(newer), s.min_alpha)
    clean_old_mask = is_real(own_old, s) & (a_old >= s.min_opacity)
    clean_new_mask = is_real(own_new, s) & (a_new >= s.min_opacity)
    render_old_clean = make_renderer(subset(older, clean_old_mask))
    render_new_clean = make_renderer(subset(newer, clean_new_mask))
    log("diff: own evidence done")
    float_old = floaters(own_old, gather(x_old, views_old, render_old_clean, s.min_alpha), s)
    float_new = floaters(own_new, gather(x_new, views_new, render_new_clean, s.min_alpha), s)
    other_old = gather(x_old, views_new, render_new_clean, s.min_alpha)  # older judged by the newer video
    other_new = gather(x_new, views_old, render_old_clean, s.min_alpha)  # newer judged by the older video
    log("diff: evidence done")

    lab_old = classify(own_old, other_old, a_old, s)
    lab_new = classify(own_new, other_new, a_new, s)
    loose_old = loosely_gone(own_old, other_old, s) & (lab_old != FLOATER)
    loose_new = loosely_gone(own_new, other_new, s) & (lab_new != FLOATER)
    strict_old, strict_new = lab_old == REMOVED, lab_new == REMOVED
    repeat_rejected = None
    if repeat_before is not None:
        old_rows = np.flatnonzero(strict_old | loose_old)
        new_rows = np.flatnonzero(strict_new | loose_new)
        repeat_rejected = {"removed": 0, "added": 0}
        if old_rows.size or new_rows.size:
            old_cut, new_cut = repeat_conflicts(x_old[old_rows], x_new[new_rows], *repeat_before, make_renderer, s)
            strict_old[old_rows[old_cut]] = loose_old[old_rows[old_cut]] = False
            strict_new[new_rows[new_cut]] = loose_new[new_rows[new_cut]] = False
            repeat_rejected = {"removed": int(old_cut.sum()), "added": int(new_cut.sum())}
        log(f"diff: candidates contradicted by repeat capture {repeat_rejected}")
    removed_stats: dict = {}
    added_stats: dict = {}
    removed, removed_groups = keep_clusters(x_old, strict_old, loose_old, lo, hi, s, removed_stats)
    added, added_groups = keep_clusters(x_new, strict_new, loose_new, lo, hi, s, added_stats)
    region_evidence(removed_groups, x_old, removed, own_old, a_old, older, s)
    region_evidence(added_groups, x_new, added, own_new, a_new, newer, s)
    dropped = {"removed": 0, "added": 0}
    if s.photo_check and (removed_groups or added_groups):
        for kind, groups, x, kept, sc, views, render in (
            ("removed", removed_groups, x_old, removed, older_scene, views_old, render_old_clean),
            ("added", added_groups, x_new, added, newer_scene, views_new, render_new_clean),
        ):
            photos = view_photos(sc, views, s.max_views, s.max_edge) if groups else None
            if photos is None:
                continue
            photo_mismatch(groups, x, kept, views, photos, render, s)
            left = drop_mismatched(groups, x, kept, s)
            dropped[kind] = len(groups) - len(left)
            groups[:] = left
        log(f"diff: photo check dropped {dropped['removed']} removed and {dropped['added']} added regions")
    appearance = np.zeros(len(x_new), bool)
    appearance_groups: list[dict] = []
    appearance_stats: dict = {}
    if s.colour_check:  # T16: same shape, different colour, judged from both videos' cameras
        cand = np.flatnonzero((lab_new == SAME) & ~added & ~float_new)
        compared, different = colour_evidence(
            np.asarray(x_new)[cand], views_old + views_new, render_old_clean, render_new_clean, s
        )
        strict, loose = (np.zeros(len(x_new), bool) for _ in range(2))
        strict[cand], loose[cand] = appearance_changed(compared, different, s)
        appearance, appearance_groups = keep_clusters(x_new, strict, loose, lo, hi, s, appearance_stats)
        appearance &= ~added
        log("diff: colour evidence done")
    unfilmed = (lab_old == UNFILMED) & ~removed & ~float_old
    finite_old = np.isfinite(np.asarray(x_old)).all(axis=1)
    finite_new = np.isfinite(np.asarray(x_new)).all(axis=1)
    show_new = finite_new & ~(float_new & ~added)
    show_old = finite_old & ~float_old

    real_old = lab_old != FLOATER
    judged_old = real_old & (lab_old != UNFILMED)
    same_share = float(((lab_old == SAME) & judged_old).sum() / max(1, judged_old.sum()))
    counts = {
        "older_gaussians": int(len(x_old)),
        "newer_gaussians": int(len(x_new)),
        "box_min": lo.tolist(),
        "box_max": hi.tolist(),
        "fine_alignment": {
            "before": fit.before,
            "after": fit.after,
            "pairs": fit.pairs,
            "shift": fit.shift.tolist(),
            "turn_deg": turn,
            "applied": applied,
        },
        # The registration left the scenes this far apart: the diff may miss or invent changes.
        "alignment_uncertain": bool(
            applied and (float(np.linalg.norm(fit.shift)) > s.max_fine_shift * size or turn > s.max_fine_turn_deg)
        ),
        "photo_dropped": dropped,
        "candidates": {"removed": removed_stats, "added": added_stats, "appearance": appearance_stats},
        "seen_again_share": float(judged_old.sum() / max(1, real_old.sum())),
        "same_share": same_share,
        "added": int(added.sum()),
        "removed": int(removed.sum()),
        "appearance": int(appearance.sum()),
        "unfilmed": int(unfilmed.sum()),
        "floaters_older": int(float_old.sum()),
        "floaters_newer": int(float_new.sum()),
        "regions": [{"kind": "removed", **g} for g in removed_groups]
        + [{"kind": "added", **g} for g in added_groups]
        + [{"kind": "appearance", **g} for g in appearance_groups],
        "region_counts": {
            "added": len(added_groups),
            "removed": len(removed_groups),
            "appearance": len(appearance_groups),
        },
    }
    newer_shown = subset(newer, show_new)
    older_shown = subset(older, show_old)
    if repeat_rejected is not None:
        counts["repeat_rejected"] = repeat_rejected
    if same_share < s.min_same_share:
        reason = (
            f"only {same_share:.0%} of the surface both videos filmed lines up; at least {s.min_same_share:.0%} "
            "is needed for a diff (the alignment is off or most of the place changed)"
        )
        return DiffResult(False, reason, counts, None, newer_shown, older_shown)

    degree = newer.sh_degree
    rgb_new = colours(newer)
    keep_new = show_new & ~added & ~appearance
    tint = s.tint
    parts: list[tuple[GaussianArrays, int]] = [(_at_degree(subset(newer, keep_new), degree), SAME)]
    if added.any():
        g = subset(newer, added)
        parts.append((_tinted(g, (1 - tint) * rgb_new[added] + tint * GREEN, None, degree), ADDED))
    if appearance.any():
        g = subset(newer, appearance)
        parts.append((_tinted(g, (1 - tint) * rgb_new[appearance] + tint * AMBER, None, degree), APPEARANCE))
    rgb_old = colours(older)
    if removed.any():
        g = subset(older, removed)
        parts.append((_tinted(g, (1 - tint) * rgb_old[removed] + tint * RED, _boost(a_old[removed]), degree), REMOVED))
    if unfilmed.any():
        g = subset(older, unfilmed)
        luma = rgb_old[unfilmed] @ np.array([0.299, 0.587, 0.114])
        grey = np.repeat((0.25 + 0.5 * np.clip(luma, 0, 1))[:, None], 3, axis=1)
        parts.append((_tinted(g, grey, np.minimum(a_old[unfilmed], 0.7), degree), UNFILMED))
    return DiffResult(True, None, counts, concat(parts), newer_shown, older_shown)
