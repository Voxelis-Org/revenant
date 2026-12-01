"""Diff labels on a tiny synthetic scene, judged with a numpy z-buffer renderer (CPU): a floor
both commits filmed, a box only in the newer commit, a box only in the older one, a wall only
the older video filmed, and faint floaters in front of the newer cameras."""

from __future__ import annotations

import dataclasses

import numpy as np
from hypothesis import given
from hypothesis import strategies as st

from pipeline.diff import (
    ADDED,
    APPEARANCE,
    REMOVED,
    UNFILMED,
    _components,
    colour_distance,
    colours,
    diff_commits,
    icp,
    move_rigid,
    quat_mul,
    repeat_conflicts,
    rotation_to_quat,
    sh0,
)
from pipeline.scene import TrainingScene, quat_to_rotation
from pipeline.settings import DiffSettings


def look_at(centre: np.ndarray, target: np.ndarray) -> np.ndarray:
    z = target - centre
    z /= np.linalg.norm(z)
    x = np.cross(np.array([0.0, 0.0, 1.0]), z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    r = np.stack([x, y, z])
    m = np.eye(4)
    m[:3, :3], m[:3, 3] = r, -r @ centre
    return m


def scene(centres: list[np.ndarray], target: np.ndarray, points: np.ndarray) -> TrainingScene:
    n = len(centres)
    k = np.array([[100.0, 0, 80], [0, 100.0, 60], [0, 0, 1]])
    return TrainingScene(
        names=tuple(f"{i:06d}.jpg" for i in range(n)),
        image_paths=(),
        K=np.repeat(k[None], n, axis=0),
        world_to_cam=np.stack([look_at(c, target) for c in centres]),
        sizes=np.repeat(np.array([[160, 120]]), n, axis=0),
        points_xyz=points,
        points_rgb=np.zeros((len(points), 3), dtype=np.uint8),
    )


def grid(lo: tuple[float, float, float], hi: tuple[float, float, float], step: float) -> np.ndarray:
    axes = [np.arange(a, b + 1e-9, step) if b > a else np.array([a]) for a, b in zip(lo, hi, strict=True)]
    return np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)


def box_surface(lo: tuple[float, ...], hi: tuple[float, ...], step: float) -> np.ndarray:
    pts = grid(lo, hi, step)
    on = np.zeros(len(pts), dtype=bool)
    for axis in range(3):
        on |= np.isclose(pts[:, axis], lo[axis]) | np.isclose(pts[:, axis], hi[axis])
    return pts[on]


def splat(points: np.ndarray, alpha: np.ndarray | float = 0.9, rgb: np.ndarray | None = None) -> object:
    n = len(points)
    rot = np.tile([1.0, 0, 0, 0], (n, 1))
    a = np.broadcast_to(np.asarray(alpha, dtype=np.float64), (n,))
    c = np.full((n, 3), 0.6) if rgb is None else np.broadcast_to(np.asarray(rgb, dtype=np.float64), (n, 3))
    return sh0(points, c, a, np.full((n, 3), np.log(0.01)), rot)


def zbuffer_renderer(g: object):
    """Centres of Gaussians with opacity >= 0.5 drawn as 5x5 pixel squares; nearest depth wins,
    and its flat colour is the pixel's colour."""
    xyz = np.asarray(g.positions, dtype=np.float64)
    keep = 1.0 / (1.0 + np.exp(-np.asarray(g.opacity, dtype=np.float64))) >= 0.5
    xyz = xyz[keep]
    rgb = colours(g)[keep]

    def render(w2c: np.ndarray, k: np.ndarray, w: int, h: int):
        depth = np.full((h, w), np.inf)
        p = xyz @ w2c[:3, :3].T + w2c[:3, 3]
        z = p[:, 2]
        ok = z > 1e-6
        u = np.floor(k[0, 0] * p[ok, 0] / z[ok] + k[0, 2]).astype(int)
        v = np.floor(k[1, 1] * p[ok, 1] / z[ok] + k[1, 2]).astype(int)
        zz, cc = z[ok], rgb[ok]
        offsets = [(du, dv) for du in range(-2, 3) for dv in range(-2, 3)]
        for du, dv in offsets:
            uu, vv = u + du, v + dv
            inside = (uu >= 0) & (uu < w) & (vv >= 0) & (vv < h)
            np.minimum.at(depth, (vv[inside], uu[inside]), zz[inside])
        image = np.zeros((h, w, 3))
        for du, dv in offsets:
            uu, vv = u + du, v + dv
            inside = (uu >= 0) & (uu < w) & (vv >= 0) & (vv < h)
            nearest = inside.copy()
            nearest[inside] = zz[inside] == depth[vv[inside], uu[inside]]
            image[vv[nearest], uu[nearest]] = cc[nearest]
        alpha = np.isfinite(depth).astype(np.float64)
        return image, np.where(np.isfinite(depth), depth, 0.0), alpha

    return render


def test_repeat_veto_needs_visible_conflicting_geometry() -> None:
    surface = np.array([[0.0, 0.0, 2.0]])
    cameras = TrainingScene(
        names=("0.jpg", "1.jpg", "2.jpg"),
        image_paths=(),
        K=np.repeat(np.array([[[40.0, 0, 20], [0, 40.0, 20], [0, 0, 1]]]), 3, axis=0),
        world_to_cam=np.repeat(np.eye(4)[None], 3, axis=0),
        sizes=np.repeat([[40, 40]], 3, axis=0),
        points_xyz=surface,
        points_rgb=np.zeros((1, 3), np.uint8),
    )
    # In front of the repeat's surface, on it, hidden behind it, and out of view.
    candidates = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 2.0], [0.0, 0.0, 3.0], [5.0, 0.0, 2.0]])
    removed, added = repeat_conflicts(candidates, candidates, splat(surface), cameras, zbuffer_renderer, DiffSettings())
    assert removed.tolist() == [True, False, False, False]
    assert added.tolist() == [False, True, False, False]


def test_added_removed_unfilmed_and_floaters() -> None:
    floor = grid((-1, -1, 0), (1, 1, 0), 0.02)
    new_box = box_surface((0.3, 0.3, 0.02), (0.5, 0.5, 0.2), 0.02)  # only in the newer commit
    old_box = box_surface((-0.5, -0.5, 0.02), (-0.3, -0.3, 0.2), 0.02)  # only in the older commit
    wall = grid((-1, 1.4, 0), (1, 1.4, 0.6), 0.02)  # behind +y; only the older video looks there
    rng = np.random.default_rng(0)
    fuzz = rng.uniform([-0.4, -0.5, 0.4], [0.4, 0.0, 0.6], size=(300, 3))  # faint, in mid-air
    target = np.zeros(3)
    ring = [np.array([2.2 * np.cos(a), 2.2 * np.sin(a), 1.5]) for a in np.linspace(0, 2 * np.pi, 16, endpoint=False)]
    older_scene = scene(
        [*ring, np.array([0, 2.4, 0.4]), np.array([0.4, 2.4, 0.4])], target, np.concatenate([floor, old_box, wall])
    )
    newer_ring = [c for c in ring if c[1] < 0.5]  # the newer video stays on the -y side
    newer_scene = scene(newer_ring, np.array([0, -0.3, 0]), np.concatenate([floor, new_box]))

    older = splat(np.concatenate([floor, old_box, wall]))
    newer_pts = np.concatenate([floor, new_box, fuzz])
    newer = splat(newer_pts, np.concatenate([np.full(len(floor) + len(new_box), 0.9), np.full(len(fuzz), 0.3)]))
    s = DiffSettings(min_cluster=20)
    result = diff_commits(older, newer, older_scene, newer_scene, zbuffer_renderer, s)
    assert result.ok, result.reason
    c = result.counts
    # the part of each box's surface that both videos could see
    assert c["added"] >= 0.25 * len(new_box), c
    assert c["removed"] >= 0.2 * len(old_box), c
    assert c["unfilmed"] > 0.3 * len(wall), c
    labels = result.diff.extras["change"]
    pos = result.diff.positions
    added_pos, removed_pos = pos[labels == ADDED], pos[labels == REMOVED]
    assert (added_pos[:, 0] > 0.25).all() and (added_pos[:, 2] > 0.01).all()  # all on the new box
    assert (removed_pos[:, 0] < -0.25).all()  # all on the old box
    assert (pos[labels == UNFILMED][:, 1] > 1.3).mean() > 0.9  # the wall

    # floaters in front of at least 3 of their views are shown nowhere
    def in_air(p: np.ndarray) -> int:
        return int(((p[:, 2] > 0.35) & (p[:, 1] < 0.1)).sum())

    assert c["floaters_newer"] >= 0.8 * len(fuzz), c
    assert in_air(result.diff.positions) <= len(fuzz) - c["floaters_newer"]
    assert in_air(result.newer_aligned.positions) <= len(fuzz) - c["floaters_newer"]
    # removed parts are solid red, added ones green
    rgb = 0.5 + 0.28209479177387814 * result.diff.f_dc
    assert (rgb[labels == REMOVED][:, 0] > 0.8).all() and (rgb[labels == ADDED][:, 1] > 0.8).all()
    # same colours on both sides: no changed appearance
    assert c["appearance"] == 0 and c["region_counts"]["appearance"] == 0, c
    assert not (labels == APPEARANCE).any()


# --- colour evidence (T16) ------------------------------------------------------------------------


def _poster_pair(poster_rgb: tuple[float, float, float], gain: tuple[float, float, float]):
    """A grey floor filmed by both videos; in the newer commit a 0.4 x 0.4 patch of it (a poster)
    has `poster_rgb`, and every newer colour is scaled by `gain` (another exposure)."""
    floor = grid((-1, -1, 0), (1, 1, 0), 0.02)
    poster = (floor[:, 0] >= 0.2) & (floor[:, 0] <= 0.6) & (floor[:, 1] >= -0.7) & (floor[:, 1] <= -0.3)
    ring = [np.array([2.2 * np.cos(a), 2.2 * np.sin(a), 1.5]) for a in np.linspace(0, 2 * np.pi, 16, endpoint=False)]
    older_scene = scene(ring, np.zeros(3), floor)
    newer_scene = scene([c for c in ring if c[1] < 0.5], np.array([0, -0.3, 0]), floor)
    base = np.full((len(floor), 3), 0.6)
    new_rgb = base.copy()
    new_rgb[poster] = poster_rgb
    older = splat(floor, rgb=base)
    newer = splat(floor, rgb=np.clip(new_rgb * np.asarray(gain), 0, 1))
    return older, newer, older_scene, newer_scene, floor, poster


# The z-buffer's 5x5 squares put a grazing floor point up to ~2 % in front of its own rendered
# depth, so these floor-only scenes judge "real" at 5 % (the default 2 % suits gsplat renders).
POSTER = DiffSettings(min_cluster=20, real_margin=0.05)


def test_a_swapped_poster_is_changed_appearance_despite_an_exposure_change() -> None:
    older, newer, older_scene, newer_scene, floor, poster = _poster_pair((0.85, 0.15, 0.1), (0.85, 0.8, 0.72))
    result = diff_commits(older, newer, older_scene, newer_scene, zbuffer_renderer, POSTER)
    assert result.ok, result.reason
    c = result.counts
    assert c["added"] == 0 and c["removed"] == 0, c
    assert c["appearance"] >= 0.6 * poster.sum(), c
    assert c["region_counts"]["appearance"] == 1, c
    region = next(g for g in c["regions"] if g["kind"] == "appearance")
    assert np.allclose(region["centre"][:2], [0.4, -0.5], atol=0.08), region
    assert c["candidates"]["appearance"]["candidates"] > 0
    labels = result.diff.extras["change"]
    pos = result.diff.positions[labels == APPEARANCE]
    on_poster = (pos[:, 0] >= 0.19) & (pos[:, 0] <= 0.61) & (pos[:, 1] >= -0.71) & (pos[:, 1] <= -0.29)
    near = (pos[:, 0] > 0.09) & (pos[:, 0] < 0.71) & (pos[:, 1] > -0.81) & (pos[:, 1] < -0.19)
    assert on_poster.mean() > 0.7 and near.all()  # the blur and the 5x5 squares bleed a few points
    rgb = 0.5 + 0.28209479177387814 * result.diff.f_dc[labels == APPEARANCE]
    assert (rgb[:, 0] > 0.8).all() and (rgb[:, 2] < 0.3).all()  # amber
    assert len(result.diff.positions) == len(floor)  # every newer Gaussian shown once


def test_exposure_change_alone_is_not_changed_appearance() -> None:
    older, newer, older_scene, newer_scene, _, _ = _poster_pair((0.6, 0.6, 0.6), (0.7, 0.75, 0.8))
    result = diff_commits(older, newer, older_scene, newer_scene, zbuffer_renderer, POSTER)
    assert result.ok and result.counts["appearance"] == 0, result.counts


def test_colour_check_off_keeps_the_geometry_only_diff() -> None:
    older, newer, older_scene, newer_scene, _, _ = _poster_pair((0.85, 0.15, 0.1), (1.0, 1.0, 1.0))
    s = dataclasses.replace(POSTER, colour_check=False)
    result = diff_commits(older, newer, older_scene, newer_scene, zbuffer_renderer, s)
    assert result.counts["appearance"] == 0 and result.counts["region_counts"]["appearance"] == 0


@given(st.floats(0.3, 3.0), st.floats(0.3, 3.0), st.floats(0.3, 3.0), st.integers(0, 2**32 - 1))
def test_colour_distance_ignores_a_gain_per_channel(r: float, g: float, b: float, seed: int) -> None:
    rng = np.random.default_rng(seed)
    a = rng.uniform(0.05, 0.25, size=(200, 3))  # dark enough that no channel clips after the gain
    lin = ((a + 0.055) / 1.055) ** 2.4 * np.array([r, g, b])
    srgb = np.where(lin <= 0.0031308, 12.92 * lin, 1.055 * lin ** (1 / 2.4) - 0.055)
    assert colour_distance(a, srgb, 0.5).max() < 1.0
    assert colour_distance(a, 1 - a, 0.5).mean() > 20  # an actual change of colour


def test_no_diff_when_nothing_lines_up() -> None:
    floor = grid((-1, -1, 0), (1, 1, 0), 0.02)
    ring = [np.array([2.2 * np.cos(a), 2.2 * np.sin(a), 1.5]) for a in np.linspace(0, 2 * np.pi, 12, endpoint=False)]
    cams = scene(ring, np.zeros(3), floor)
    older = splat(floor)
    newer = splat(floor + np.array([0.0, 0.0, -0.5]))  # half a metre lower: everything looks gone
    result = diff_commits(older, newer, cams, cams, zbuffer_renderer, DiffSettings(min_cluster=20, icp_start=0.001))
    assert not result.ok and "lines up" in result.reason
    assert result.diff is None


def test_icp_recovers_a_small_move() -> None:
    rng = np.random.default_rng(3)
    target = rng.uniform(-1, 1, size=(20_000, 3)) * np.array([1.0, 1.0, 0.3])
    r = quat_to_rotation(np.array([[1.0, 0.01, -0.008, 0.012]]))[0]
    source = (target - np.array([0.01, -0.02, 0.005])) @ r  # target = R source + t
    fit = icp(source, target, 0.05, 0.002, DiffSettings())
    assert fit.after < fit.before
    assert np.abs(source @ fit.rotation.T + fit.shift - target).max() < 5e-3


def test_components_join_cells_within_reach() -> None:
    keys = np.array([[0, 0, 0], [3, 0, 0], [20, 0, 0], [20, 2, 2]])
    labels = _components(keys, 3)
    assert labels[0] == labels[1] and labels[2] != labels[0] and labels[3] != labels[2]
    assert _components(keys, 4)[3] == _components(keys, 4)[2]


@given(st.integers(0, 2**32 - 1))
def test_quaternion_helpers_agree_with_matrices(seed: int) -> None:
    rng = np.random.default_rng(seed)
    q = rng.normal(size=(2, 4))
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    r = quat_to_rotation(q)
    assert np.allclose(quat_to_rotation(rotation_to_quat(r[0])[None])[0], r[0], atol=1e-9)
    prod = quat_mul(q[0], q[1:2])
    assert np.allclose(quat_to_rotation(prod)[0], r[0] @ r[1], atol=1e-9)


@given(st.integers(0, 2**32 - 1))
def test_move_rigid_moves_positions_and_orientations(seed: int) -> None:
    rng = np.random.default_rng(seed)
    q = rng.normal(size=(1, 4))
    r = quat_to_rotation(q)[0]
    g = splat(rng.normal(size=(5, 3)))
    g.rotations[:] = rng.normal(size=(5, 4)).astype(np.float32)
    moved = move_rigid(g, r, np.array([1.0, 2.0, 3.0]))
    assert np.allclose(moved.positions, g.positions @ r.T + [1, 2, 3], atol=1e-5)
    assert np.allclose(quat_to_rotation(moved.rotations), r @ quat_to_rotation(g.rotations), atol=1e-5)


# --- the camera-clipped box (2026-12-01) ----------------------------------------------------------


def _box_scene(points: np.ndarray, centres: np.ndarray) -> TrainingScene:
    w2c = np.repeat(np.eye(4)[None], len(centres), axis=0)
    w2c[:, :3, 3] = -centres  # identity rotation: centre = -t
    return TrainingScene(
        names=tuple(f"{i:06d}.jpg" for i in range(len(centres))),
        image_paths=tuple(),
        sizes=np.full((len(centres), 2), 64),
        K=np.repeat(np.eye(3)[None], len(centres), axis=0),
        world_to_cam=w2c,
        points_xyz=points,
        points_rgb=np.zeros((len(points), 3), np.uint8),
    )


def test_camera_centres_invert_the_pose() -> None:
    from pipeline.diff import camera_centres

    sc = _box_scene(np.zeros((10, 3)), np.array([[1.0, 2.0, 3.0], [0.0, 0.0, 0.0]]))
    np.testing.assert_allclose(camera_centres(sc), [[1.0, 2.0, 3.0], [0.0, 0.0, 0.0]])


def test_far_points_seen_through_a_window_no_longer_stretch_the_box() -> None:
    from pipeline.diff import filmed_box

    rng = np.random.default_rng(1)
    room = rng.uniform(-2, 2, (900, 3))
    outside = rng.uniform(20, 40, (100, 3))  # 10 % of the points, a building across the street
    cams = rng.uniform(-0.5, 0.5, (30, 3))
    sc = _box_scene(np.concatenate([room, outside]), cams)
    lo, hi = filmed_box([sc], 0.02, 0.1)
    assert (hi - lo).max() > 30
    lo, hi = filmed_box([sc], 0.02, 0.1, camera_reach=2.0)
    assert (hi - lo).max() < 10 and np.all(lo <= -1.5) and np.all(hi >= 1.5)


# --- cluster size relative to the scene (T15) -----------------------------------------------------


def _two_objects() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """400 changed Gaussians filling a 0.3-unit cube (a bag) and 400 in a 0.02-unit speck, in a
    10-unit box (diagonal 17.3: the cube spans ~2.6 % of it, the speck ~0.2 %)."""
    rng = np.random.default_rng(5)
    bag = rng.uniform([1.0, 1.0, 0.0], [1.3, 1.3, 0.3], size=(400, 3))
    speck = rng.uniform([-2.0, -2.0, 0.0], [-1.98, -1.98, 0.02], size=(400, 3))
    xyz = np.concatenate([bag, speck])
    return xyz, np.ones(len(xyz), bool), np.full(3, -5.0), np.full(3, 5.0)


def test_default_cluster_size_is_unchanged() -> None:
    from pipeline.diff import keep_clusters

    xyz, changed, lo, hi = _two_objects()
    stats: dict = {}
    keep, groups = keep_clusters(xyz, changed, np.zeros(len(xyz), bool), lo, hi, DiffSettings(), stats)
    assert not keep.any() and groups == []  # both under min_cluster 1,000, the floor is off
    assert stats["largest_groups"] == [400, 400] and stats["floor_groups"] == 0
    big, small = max(stats["largest_group_extents"]), min(stats["largest_group_extents"])
    assert 0.015 < big < 0.04 and small < 0.003


def test_floor_keeps_a_bag_and_drops_a_speck() -> None:
    from pipeline.diff import keep_clusters

    xyz, changed, lo, hi = _two_objects()
    s = DiffSettings(min_cluster_floor=150, min_region_share=0.005)
    stats: dict = {}
    keep, groups = keep_clusters(xyz, changed, np.zeros(len(xyz), bool), lo, hi, s, stats)
    assert keep[:400].all() and not keep[400:].any()
    assert len(groups) == 1 and groups[0]["gaussians"] == 400 and stats["floor_groups"] == 1
    # under the floor's count, even a large group stays out
    keep, _ = keep_clusters(xyz, changed, np.zeros(len(xyz), bool), lo, hi, DiffSettings(min_cluster_floor=500))
    assert not keep.any()
    # min_cluster alone still keeps any shape
    keep, _ = keep_clusters(xyz, changed, np.zeros(len(xyz), bool), lo, hi, DiffSettings(min_cluster=300))
    assert keep.all()


def test_no_candidates_still_reports_stats() -> None:
    from pipeline.diff import keep_clusters

    xyz, _, lo, hi = _two_objects()
    stats: dict = {}
    none = np.zeros(len(xyz), bool)
    keep, groups = keep_clusters(xyz, none, none, lo, hi, DiffSettings(), stats)
    assert not keep.any() and groups == [] and stats["candidates"] == 0 and stats["largest_groups"] == []


# --- photo check: haze that does not look like its own video is not a change (2026-12-01) -------


def test_a_region_that_does_not_look_like_its_own_frames_is_dropped() -> None:
    from pipeline.diff import drop_mismatched, photo_mismatch

    w = h = 40
    k = np.array([[40.0, 0, 20], [0, 40.0, 20], [0, 0, 1]])
    views = [(np.eye(4), k, w, h) for _ in range(4)]
    render_rgb = np.zeros((h, w, 3))
    render_rgb[:, :20] = [0.8, 0.1, 0.1]  # left: red in the render and in the photo
    render_rgb[:, 20:] = [0.1, 0.1, 0.8]  # right: blue in the render ...
    photo = render_rgb.copy()
    photo[:, 20:] = [0.1, 0.8, 0.1]  # ... but green in the video frame (a smear)

    def render(w2c, kk, ww, hh):
        return render_rgb, np.full((h, w), 2.0), np.ones((h, w))

    ys, xs = np.mgrid[2:38:2, 2:38:2]
    left = np.stack([(xs[xs < 18] - 20) / 40 * 2, (ys[xs < 18] - 20) / 40 * 2, np.full((xs < 18).sum(), 2.0)], 1)
    right = np.stack([(xs[xs > 22] - 20) / 40 * 2, (ys[xs > 22] - 20) / 40 * 2, np.full((xs > 22).sum(), 2.0)], 1)
    xyz = np.concatenate([left, right])
    kept = np.ones(len(xyz), bool)

    def box(p: np.ndarray) -> dict:
        return {"box_min": (p.min(0) - 1e-6).tolist(), "box_max": (p.max(0) + 1e-6).tolist()}

    groups = [box(left), box(right)]
    s = DiffSettings(colour_blur=0, photo_min_points=5)
    photo_mismatch(groups, xyz, kept, views, [photo] * 4, render, s)
    assert groups[0]["photo_mismatch"] == 0.0 and groups[1]["photo_mismatch"] == 1.0
    assert groups[0]["photo_views"] == 4
    left_groups = drop_mismatched(groups, xyz, kept, s)
    assert left_groups == [groups[0]]
    assert kept[: len(left)].all() and not kept[len(left) :].any()
