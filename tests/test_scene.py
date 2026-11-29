"""Unit tests for pipeline/scene.py (task 13.2; Requirements 10.4, 11.2)."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays

from pipeline import scene
from pipeline.colmap_io import write_model
from pipeline.errors import ColmapFormatError
from tests.fakes import synthetic_model

_quats = arrays(np.float64, (4,), elements=st.floats(-10, 10)).filter(lambda q: np.linalg.norm(q) > 1e-3)


@given(q=_quats)
def test_quat_to_rotation_is_a_rotation(q: np.ndarray) -> None:
    r = scene.quat_to_rotation(q)[0]
    np.testing.assert_allclose(r @ r.T, np.eye(3), atol=1e-9)
    assert np.linalg.det(r) == pytest.approx(1.0, abs=1e-9)
    np.testing.assert_allclose(scene.quat_to_rotation(-q)[0], r, atol=1e-12)


def test_quat_to_rotation_known_values() -> None:
    np.testing.assert_allclose(scene.quat_to_rotation(np.array([1.0, 0, 0, 0]))[0], np.eye(3))
    s = np.sqrt(0.5)
    rz90 = scene.quat_to_rotation(np.array([s, 0, 0, s]))[0]
    np.testing.assert_allclose(rz90, [[0, -1, 0], [1, 0, 0], [0, 0, 1]], atol=1e-12)
    assert np.isnan(scene.quat_to_rotation(np.zeros(4))).all()


@given(q=_quats, t=arrays(np.float64, (3,), elements=st.floats(-100, 100)))
def test_camera_centres_is_minus_rt_t(q: np.ndarray, t: np.ndarray) -> None:
    m = np.eye(4)
    m[:3, :3] = scene.quat_to_rotation(q)[0]
    m[:3, 3] = t
    c = scene.camera_centres(m[None])[0]
    np.testing.assert_allclose(c, -m[:3, :3].T @ t, atol=1e-9)
    # The centre maps to the camera origin.
    np.testing.assert_allclose(m[:3, :3] @ c + t, 0.0, atol=1e-7)


def test_read_scene_on_a_pinhole_scene(tmp_path: Path) -> None:
    names = ["000001.jpg", "000002.jpg", "000003.jpg"]
    model = synthetic_model(names, 64, 48, n_points=5, model_id=1)
    write_model(tmp_path / "sparse" / "0", model)
    sc = scene.read_scene(tmp_path)
    assert sc.names == tuple(names)
    assert sc.image_paths == tuple(tmp_path / "images" / n for n in names)
    fx, fy, cx, cy = model.cameras.params[0][:4]
    for k in sc.K:
        np.testing.assert_array_equal(k, [[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
    np.testing.assert_array_equal(sc.sizes, [[64, 48]] * 3)
    np.testing.assert_allclose(sc.world_to_cam[:, :3, :3], np.tile(np.eye(3), (3, 1, 1)))
    np.testing.assert_array_equal(sc.world_to_cam[:, :3, 3], model.images.tvec)
    np.testing.assert_array_equal(sc.world_to_cam[:, 3], np.tile([0, 0, 0, 1.0], (3, 1)))
    np.testing.assert_array_equal(sc.points_xyz, model.points3d.xyz)
    np.testing.assert_array_equal(sc.points_rgb, model.points3d.rgb)
    assert sc.points_rgb.dtype == np.uint8


def test_read_scene_refuses_opencv(tmp_path: Path) -> None:
    write_model(tmp_path / "sparse" / "0", synthetic_model(["a.jpg"], 32, 32, n_points=3, model_id=4))
    with pytest.raises(ColmapFormatError) as info:
        scene.read_scene(tmp_path)
    assert info.value.path.name == "cameras.bin"
    assert "OPENCV" in str(info.value) and "PINHOLE" in str(info.value)


def test_upward_coverage_tracks_camera_pitch_and_skips_inconsistent_up(tmp_path: Path) -> None:
    model = synthetic_model(["a.jpg", "b.jpg", "c.jpg", "d.jpg"], 64, 48, model_id=1)
    sc = scene.scene_from_model(tmp_path, model)
    level = scene.upward_coverage_degrees(sc, 0.8)
    assert level == pytest.approx(np.degrees(np.arctan(24 / 51.2)))

    half_pitch = np.radians(-20)
    sc.world_to_cam[0, :3, :3] = scene.quat_to_rotation([np.cos(half_pitch), np.sin(half_pitch), 0, 0])[0]
    tilted = scene.upward_coverage_degrees(sc, 0.8)
    assert tilted is not None and tilted > 40

    sc.world_to_cam[:2, :3, :3] = np.diag([-1, -1, 1])  # two frames upside down
    assert scene.upward_coverage_degrees(sc, 0.8) is None


def _w2c_at(centres: np.ndarray) -> np.ndarray:
    m = np.tile(np.eye(4), (len(centres), 1, 1))
    m[:, :3, 3] = -centres  # identity rotation: centre = -t
    return m


def test_scene_extent_ignores_far_cameras_and_adds_margin() -> None:
    centres = np.array([[0.0, 0, 0], [1, 0, 0], [-1, 0, 0], [0, 2, 0], [100, 0, 0]])
    # Median centre is (0, 0, 0); distances 0, 1, 1, 2, 100; median distance 1; cut at 5.
    assert scene.scene_extent(_w2c_at(centres), 5.0, 1.1) == pytest.approx(2.2)
    # Without the far camera the answer is the same.
    assert scene.scene_extent(_w2c_at(centres[:4]), 5.0, 1.1) == pytest.approx(2.2)
    # A camera at exactly 5x the median distance is kept.
    edge = np.array([[0.0, 0, 0], [1, 0, 0], [-1, 0, 0], [0, 5, 0], [0, -1, 0]])
    assert scene.scene_extent(_w2c_at(edge), 5.0, 1.1) == pytest.approx(5.5)


def test_scene_extent_without_cameras() -> None:
    assert scene.scene_extent(np.zeros((0, 4, 4)), 5.0, 1.1) == 0.0


def test_training_scene_is_frozen(tmp_path: Path) -> None:
    write_model(tmp_path / "sparse" / "0", synthetic_model(["a.jpg"], 32, 32, n_points=3, model_id=1))
    sc = scene.read_scene(tmp_path)
    with pytest.raises(dataclasses.FrozenInstanceError):
        sc.names = ()  # type: ignore[misc]
