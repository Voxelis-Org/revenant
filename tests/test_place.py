"""Placing the newer commit in the older frame from the joint solve (synthetic models, CPU)."""

from __future__ import annotations

import numpy as np
from fakes import synthetic_model
from hypothesis import given
from hypothesis import strategies as st

from pipeline.colmap_io import validate_links
from pipeline.place import newer_part, strip_prefix, transform_model
from pipeline.register import NEWER, OLDER, Sim3
from pipeline.scene import quat_to_rotation


def random_sim3(rng: np.random.Generator) -> Sim3:
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    if np.linalg.det(q) < 0:
        q[:, 0] *= -1
    return Sim3(float(rng.uniform(0.2, 5.0)), q, rng.normal(size=3) * 3)


def _project(model, i: int, xyz: np.ndarray) -> np.ndarray:
    r = quat_to_rotation(model.images.qvec[i : i + 1])[0]
    c = xyz @ r.T + model.images.tvec[i]
    return c[:, :2] / c[:, 2:3]


@given(st.integers(0, 2**32 - 1))
def test_moving_the_world_keeps_every_projection(seed: int) -> None:
    rng = np.random.default_rng(seed)
    model = synthetic_model([f"{NEWER}/{i:06d}.jpg" for i in range(4)], 160, 120, n_points=12)
    model.images.qvec[:] = rng.normal(size=(4, 4))
    model.images.qvec[:] /= np.linalg.norm(model.images.qvec, axis=1, keepdims=True)
    model.frames.rig_from_world[:, :4] = model.images.qvec
    t = random_sim3(rng)
    moved = transform_model(model, t)
    for i in range(4):
        a = _project(model, i, model.points3d.xyz)
        b = _project(moved, i, moved.points3d.xyz)
        assert np.allclose(a, b, atol=1e-6)
    assert np.allclose(moved.frames.rig_from_world[:, :4], moved.images.qvec)
    assert np.allclose(moved.frames.rig_from_world[:, 4:], moved.images.tvec)


def test_newer_part_keeps_only_newer_images_without_their_prefix() -> None:
    names = [f"{OLDER}/{i:06d}.jpg" for i in range(3)] + [f"{NEWER}/{i:06d}.jpg" for i in range(5)]
    model = synthetic_model(names, 160, 120, n_points=40)
    part, counts = newer_part(model, tie=30)
    validate_links(part)
    assert counts["joint_newer_images"] == 5 and counts["kept"] == 5 and counts["dropped"] == []
    plain = strip_prefix(part, NEWER)
    assert plain.images.names == [f"{i:06d}.jpg" for i in range(5)]
