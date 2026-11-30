"""Diff labels on a tiny synthetic scene, judged with a numpy z-buffer renderer (CPU): a floor
both commits filmed, a box only in the newer commit, a box only in the older one, a wall only
the older video filmed, and faint floaters in front of the newer cameras."""

from __future__ import annotations

import numpy as np
from hypothesis import given
from hypothesis import strategies as st

from pipeline.diff import (
    ADDED,
    REMOVED,
    UNFILMED,
    _components,
    diff_commits,
    icp,
    move_rigid,
    quat_mul,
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


def splat(points: np.ndarray, alpha: np.ndarray | float = 0.9) -> object:
    n = len(points)
    rot = np.tile([1.0, 0, 0, 0], (n, 1))
    a = np.broadcast_to(np.asarray(alpha, dtype=np.float64), (n,))
    return sh0(points, np.full((n, 3), 0.6), a, np.full((n, 3), np.log(0.01)), rot)


def zbuffer_renderer(g: object):
    """Centres of Gaussians with opacity >= 0.5 drawn as 5x5 pixel squares; nearest depth wins."""
    xyz = np.asarray(g.positions, dtype=np.float64)
    keep = 1.0 / (1.0 + np.exp(-np.asarray(g.opacity, dtype=np.float64))) >= 0.5
    xyz = xyz[keep]

    def render(w2c: np.ndarray, k: np.ndarray, w: int, h: int):
        depth = np.full((h, w), np.inf)
        p = xyz @ w2c[:3, :3].T + w2c[:3, 3]
        z = p[:, 2]
        ok = z > 1e-6
        u = np.floor(k[0, 0] * p[ok, 0] / z[ok] + k[0, 2]).astype(int)
        v = np.floor(k[1, 1] * p[ok, 1] / z[ok] + k[1, 2]).astype(int)
        zz = z[ok]
        for du in range(-2, 3):
            for dv in range(-2, 3):
                uu, vv = u + du, v + dv
                inside = (uu >= 0) & (uu < w) & (vv >= 0) & (vv < h)
                np.minimum.at(depth, (vv[inside], uu[inside]), zz[inside])
        alpha = np.isfinite(depth).astype(np.float64)
        return np.zeros((h, w, 3)), np.where(np.isfinite(depth), depth, 0.0), alpha

    return render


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
