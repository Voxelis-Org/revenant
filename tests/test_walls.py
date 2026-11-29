"""Wall refinement needs a planar patch and agreement in held-out views."""

import numpy as np

from pipeline.settings import WallSettings
from pipeline.walls import WallView, refine_view


def _plane() -> tuple[WallView, np.ndarray, list[WallView]]:
    rng = np.random.default_rng(1234)
    detail = rng.normal(0, 10, (64, 96)).astype(np.float32)
    depth = np.full(detail.shape, 4.32, dtype=np.float32)
    depth[:4, :] = 0  # missing geometry must retain its mask
    normal = np.broadcast_to([0.0, 0, -1], (*depth.shape, 3)).copy()
    k = np.array([[80.0, 0, 48], [0, 80, 32], [0, 0, 1]])
    target = WallView(depth, detail, k, np.eye(4))
    sources = []
    for shift in (12, -12, 16, -16):
        pose = np.eye(4)
        pose[0, 3] = shift * 4 / 80
        sources.append(WallView(np.full_like(depth, 4), np.roll(detail, shift, axis=1), k, pose))
    return target, normal, sources


def test_wall_refinement_flattens_supported_pixels_and_preserves_missing_pixels() -> None:
    view, normal, sources = _plane()
    depth, accepted = refine_view(view, normal, sources, WallSettings())
    assert accepted == 1
    np.testing.assert_allclose(depth[20:40, 10:-10], 4, atol=0.04)
    np.testing.assert_array_equal(depth > 0, view.depth > 0)


def test_wall_refinement_keeps_depth_without_independent_confirmation() -> None:
    view, normal, sources = _plane()
    for i in (1, 3):
        source = sources[i]
        sources[i] = WallView(source.depth, np.zeros_like(source.detail), source.k, source.pose)
    depth, accepted = refine_view(view, normal, sources, WallSettings())
    assert accepted == 0
    np.testing.assert_array_equal(depth, view.depth)
