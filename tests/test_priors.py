"""Calibrated depth stays in the capture and initializes bounded Gaussian seeds."""

from dataclasses import replace
from pathlib import Path

import numpy as np
from PIL import Image

from pipeline.priors import DepthPrior, fit_depth, observed_depths, prior_seeds, read_priors, write_priors
from pipeline.scene import scene_from_model
from pipeline.settings import DepthSettings
from tests.fakes import synthetic_model


def test_fit_uses_calibrated_inverse_depth_and_ignores_outliers() -> None:
    raw = np.linspace(1, 3, 144, dtype=np.float32).reshape(12, 12)
    valid = np.ones(raw.shape, dtype=bool)
    valid[0, 0] = False
    depth = 1 / (0.6 / raw.astype(float) + 0.1)
    y, x = np.nonzero(valid)
    observed = depth[y, x].copy()
    observed[::7] *= 4
    normal = np.broadcast_to([0, 0, -1], (*raw.shape, 3))
    prior = fit_depth(raw, valid, normal, (x, y, observed), DepthSettings())
    assert prior is not None
    assert prior.depth[0, 0] == 0
    np.testing.assert_allclose(prior.depth[valid], depth[valid], rtol=1e-6)
    assert fit_depth(raw, valid, normal, (x[:5], y[:5], observed[:5]), DepthSettings()) is None


def test_observations_and_initial_points_use_the_training_camera(tmp_path: Path) -> None:
    model = synthetic_model(["a.jpg", "b.jpg"], 64, 48, model_id=1)
    model.images.p2d_point3d[0] = np.iinfo(np.uint64).max
    scene = scene_from_model(tmp_path, model)
    x, y, z = observed_depths(model, scene, 0, scene.K[0], (48, 64))
    assert 10 <= len(x) <= 39
    assert len(x) == len(y) == len(z)
    np.testing.assert_array_equal(
        z, model.points3d.xyz[np.argmin(abs(z[:, None] - model.points3d.xyz[:, 2]), axis=1), 2]
    )

    scene = replace(scene, points_xyz=np.empty((0, 3)))
    scene.image_paths[0].parent.mkdir()
    Image.new("RGB", (64, 48), (32, 64, 128)).save(scene.image_paths[0])
    depth = np.full((12, 16), 4.0, dtype=np.float32)
    prior_file = tmp_path / "geom.npz"
    write_priors(prior_file, {0: DepthPrior(depth)})
    seeds, colors = prior_seeds(scene, read_priors(prior_file, 2), cap=10, extent=1)
    assert seeds.shape == colors.shape == (10, 3)
    np.testing.assert_allclose(seeds[:, 2], 4)
    np.testing.assert_allclose(colors, np.broadcast_to([32, 64, 128], colors.shape), atol=1)
