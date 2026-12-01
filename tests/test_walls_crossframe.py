"""Cross-frame wall stages (pipeline/walls_crossframe.py) on a synthetic flat wall seen by a row of
cameras. CPU only; every number is synthetic."""

from __future__ import annotations

import numpy as np

from pipeline.priors import DepthPrior
from pipeline.settings import WallSettings
from pipeline.walls_crossframe import (
    DEPTH_PRIOR,
    FALLBACK,
    PASSED,
    Frame,
    correct_frame,
    cross_frame,
    despeckle_frame,
    flatten_frame,
    frame_choice,
    fuse_frame,
    neighbours,
    project_depth,
    projected_values,
    world_planes,
)

H, W, WALL = 48, 64, 4.0
K = np.array([[50.0, 0, 32], [0, 50, 24], [0, 0, 1]])
S = WallSettings(min_patch_pixels=200)


def _frame(n: int, depth: np.ndarray | None = None, points: int = 40) -> Frame:
    pose = np.eye(4)
    pose[0, 3] = -0.05 * n  # camera centre at x = 0.05 n, all looking at the wall z = WALL
    depth = np.full((H, W), WALL, dtype=np.float32) if depth is None else depth.astype(np.float32)
    normal = np.broadcast_to(np.array([0, 0, -1], dtype=np.float32), (H, W, 3)).copy()
    rng = np.random.default_rng(n)
    x, y = rng.integers(0, W, points), rng.integers(0, H, points)
    return Frame(DepthPrior(depth, normal), K, pose, n, (x, y, np.full(points, WALL)))


def _frames(count: int = 6) -> dict[int, Frame]:
    return {i: _frame(i) for i in range(count)}


def test_projection_moves_a_wall_into_another_camera() -> None:
    frames = _frames(2)
    moved = project_depth(np.full((H, W), WALL), frames[1], frames[0], (H, W))
    np.testing.assert_allclose(moved[np.isfinite(moved)], WALL)
    assert np.isnan(moved[:, 0]).all()  # the other camera, 0.05 to the right, never sees the left edge
    assert np.isfinite(moved).mean() > 0.9


def test_neighbours_are_trusted_and_nearest_first() -> None:
    frames = _frames(8)
    assert neighbours(3, frames, [0, 2, 4, 7], S) == [2, 4, 0, 7]
    assert neighbours(3, frames, [0, 2, 4, 7], WallSettings(neighbour_window=1)) == [2, 4]


def test_fuse_pulls_a_bump_onto_its_neighbours() -> None:
    frames = _frames(5)
    depths = {i: np.full((H, W), WALL) for i in frames}
    depths[2] = depths[2].copy()
    depths[2][20:30, 20:30] *= 1.06  # within fuse_tolerance, so fused
    fused = fuse_frame(depths[2], projected_values(2, depths, frames, [1, 3, 0, 4]), S)
    np.testing.assert_allclose(fused[22:28, 22:28], WALL)


def test_correction_fixes_and_fills_from_agreeing_neighbours() -> None:
    frames = _frames(5)
    depths = {i: np.full((H, W), WALL) for i in frames}
    untrusted = np.full((H, W), WALL * 1.08)
    untrusted[:10] = 0  # a hole in the depth prior
    projected = projected_values(2, depths, frames, [1, 3, 0, 4])
    corrected = correct_frame(untrusted, projected, S)
    np.testing.assert_allclose(corrected[2:10, 10:50], WALL)  # filled
    np.testing.assert_allclose(corrected[20:40, 10:50], WALL)  # 8 % off: corrected


def test_despeckle_removes_a_spike_and_leaves_the_rest_bit_for_bit() -> None:
    depth = np.full((H, W), WALL)
    depth[10, 10] = 6.0
    out = despeckle_frame(depth, S)
    assert out[10, 10] == WALL
    assert np.array_equal(np.delete(out.ravel(), 10 * W + 10), np.delete(depth.ravel(), 10 * W + 10))


def test_a_wall_seen_by_three_frames_becomes_one_world_plane_and_flattens_a_bumpy_frame() -> None:
    frames = _frames(4)
    depths = {i: np.full((H, W), WALL) for i in frames}
    planes = world_planes(depths, frames, [0, 1, 2], S)
    assert len(planes) == 1
    np.testing.assert_allclose(np.abs(planes[0].normal), [0, 0, 1], atol=1e-6)
    rng = np.random.default_rng(7)
    bumpy = WALL * (1 + rng.uniform(-0.01, 0.01, (H, W)))
    flat, normals, count = flatten_frame(bumpy, frames[3], planes, S)
    assert count == 1
    assert np.ptp(flat) < 1e-6 and abs(float(flat.mean()) - float(np.median(bumpy))) < 0.01
    assert normals is not None and np.isfinite(normals).all()


def test_a_plane_from_fewer_than_three_frames_is_not_kept() -> None:
    frames = _frames(2)
    assert world_planes({i: np.full((H, W), WALL) for i in frames}, frames, [0, 1], S) == []


def test_the_choice_keeps_the_depth_prior_when_off_the_camera_solve() -> None:
    assert frame_choice(True, 0.0, 0.0, 40, S) == (PASSED, None)
    assert frame_choice(False, 0.0, 0.05, 40, S) == (FALLBACK, None)
    assert frame_choice(False, 0.0, 0.2, 40, S) == (DEPTH_PRIOR, "sparse_error")
    assert frame_choice(True, 0.05, 0.05, 40, S) == (DEPTH_PRIOR, "point_offset")
    assert frame_choice(True, 0.05, 0.05, 5, S) == (PASSED, None)  # too few points to judge


def test_cross_frame_corrects_an_untrusted_frame_and_keeps_a_drifted_one() -> None:
    frames = _frames(6)
    off = np.full((H, W), WALL * 1.04)  # 4 % off: corrected onto the trusted wall
    frames[5] = _frame(5, off)
    solved = {i: f.prior.depth for i, f in frames.items()}
    drifted = np.full((H, W), WALL * 1.05)
    solved[0] = drifted  # a trusted frame whose own solve moved it 5 % off its points and neighbours
    frames[0] = Frame(frames[0].prior, K, frames[0].pose, 0, (np.array([0]), np.array([0]), np.array([WALL])))
    out, report = cross_frame(frames, solved, [0, 1, 2, 3], S)

    np.testing.assert_allclose(out[5].depth[10:40, 5:40], WALL, rtol=1e-6)
    assert report["outcomes"][FALLBACK] == 2  # frames 4 and 5
    assert report["world_planes"] == 1
    assert report["trusted_frames"] == 4
    # frame 0 is fused onto its neighbours, so its few points no longer see an offset
    np.testing.assert_allclose(out[0].depth[20:30, 30:40], WALL, rtol=1e-6)


def test_cross_frame_returns_the_depth_prior_unchanged_when_the_points_disagree() -> None:
    frames = _frames(4)
    far = np.full((H, W), WALL)
    for i in frames:  # every frame agrees on a wall 6 % farther than the camera-solve points say
        frames[i] = _frame(i, far * 1.06)
    solved = {i: f.prior.depth for i, f in frames.items()}
    out, report = cross_frame(frames, solved, [0, 1, 2, 3], S)
    assert report["depth_prior_reasons"] == {"point_offset": 4}
    assert all(out[i] is frames[i].prior for i in frames)
    assert report["changed_frames"] == 0
