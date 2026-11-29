"""Registration: the similarity fit and the "lines up well enough" gate (synthetic, CPU)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from fakes import synthetic_model
from hypothesis import given
from hypothesis import strategies as st

from pipeline.colmap_io import write_model
from pipeline.register import NEWER, OLDER, Sim3, _best_joint, pairs, solve_registration, umeyama
from pipeline.settings import RegisterSettings


def random_sim3(rng: np.random.Generator) -> Sim3:
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    if np.linalg.det(q) < 0:
        q[:, 0] *= -1
    return Sim3(float(rng.uniform(0.2, 5.0)), q, rng.normal(size=3) * 3)


@given(st.integers(0, 2**32 - 1), st.integers(3, 40))
def test_umeyama_recovers_a_similarity(seed: int, n: int) -> None:
    rng = np.random.default_rng(seed)
    t = random_sim3(rng)
    src = rng.normal(size=(n, 3))
    fit = umeyama(src, t.apply(src))
    assert np.allclose(fit.matrix(), t.matrix(), atol=1e-6)


@given(st.integers(0, 2**32 - 1))
def test_compose_and_inverse(seed: int) -> None:
    rng = np.random.default_rng(seed)
    a, b = random_sim3(rng), random_sim3(rng)
    x = rng.normal(size=(5, 3))
    assert np.allclose(a.compose(b).apply(x), a.apply(b.apply(x)))
    assert np.allclose(a.inverse().apply(a.apply(x)), x)
    assert np.allclose(Sim3.from_matrix(a.matrix()).matrix(), a.matrix())


def test_pairs_are_sequential_inside_and_a_grid_across() -> None:
    s = RegisterSettings(within_overlap=2, cross_per_side=3)
    older = [f"{i:06d}.jpg" for i in range(5)]
    newer = [f"{i:06d}.jpg" for i in range(4)]
    got = pairs(older, newer, s)
    inside = [p for p in got if p[0][0] == p[1][0]]
    across = [p for p in got if p[0][0] != p[1][0]]
    assert len(inside) == (4 + 3) + (3 + 2)
    assert len(across) == 9 and all(a.startswith(f"{OLDER}/") and b.startswith(f"{NEWER}/") for a, b in across)


def _paths(rng: np.random.Generator, n: int) -> dict[str, np.ndarray]:
    t = np.linspace(0, 2 * np.pi, n)
    pts = np.stack([np.cos(t) * 3, np.sin(t) * 3, 0.3 * np.sin(3 * t)], axis=1) + rng.normal(size=(n, 3)) * 0.01
    return {f"{i:06d}.jpg": p for i, p in enumerate(pts)}


def test_registration_recovers_newer_to_older() -> None:
    rng = np.random.default_rng(1)
    older_own, newer_world = _paths(rng, 40), _paths(rng, 30)
    joint_from_world = random_sim3(rng)
    newer_from_world = random_sim3(rng)
    older_own = {k: v for k, v in older_own.items()}  # the older frame is the world frame
    newer_own = {k: newer_from_world.apply(v[None])[0] for k, v in newer_world.items()}
    joint = {f"{OLDER}/{k}": joint_from_world.apply(v[None])[0] for k, v in older_own.items()}
    joint |= {f"{NEWER}/{k}": joint_from_world.apply(v[None])[0] for k, v in newer_world.items()}
    out = solve_registration(joint, older_own, newer_own, RegisterSettings())
    assert out["ok"], out["reason"]
    got = Sim3.from_matrix(np.array(out["matrix"]))
    assert np.allclose(got.matrix(), newer_from_world.inverse().matrix(), atol=1e-6)
    assert out["rms_older_share"] < 1e-6 and out["rms_newer_share"] < 1e-6


def test_registration_refuses_too_few_shared_images() -> None:
    rng = np.random.default_rng(2)
    older_own, newer_own = _paths(rng, 40), _paths(rng, 30)
    joint = {f"{OLDER}/{k}": v for k, v in older_own.items()}
    joint |= {f"{NEWER}/{k}": v for k, v in list(newer_own.items())[:5]}
    out = solve_registration(joint, older_own, newer_own, RegisterSettings())
    assert not out["ok"] and "at least 20" in out["reason"]


def test_registration_refuses_a_bad_fit() -> None:
    rng = np.random.default_rng(3)
    older_own, newer_own = _paths(rng, 40), _paths(rng, 30)
    joint = {f"{OLDER}/{k}": v for k, v in older_own.items()}
    joint |= {f"{NEWER}/{k}": v + rng.normal(size=3) for k, v in newer_own.items()}  # scrambled
    out = solve_registration(joint, older_own, newer_own, RegisterSettings())
    assert not out["ok"] and "error" in out["reason"]


def test_registration_ignores_a_misplaced_run_of_images() -> None:
    # A run of 8 newer images placed far off by the newer commit's own solve (as on test2-b).
    rng = np.random.default_rng(4)
    older_own, newer_world = _paths(rng, 40), _paths(rng, 30)
    newer_from_world = random_sim3(rng)
    newer_own = {k: newer_from_world.apply(v[None])[0] for k, v in newer_world.items()}
    for k in list(newer_own)[10:18]:
        newer_own[k] = newer_own[k] + np.array([12.0, 0.0, 0.0])
    joint = {f"{OLDER}/{k}": v for k, v in older_own.items()}
    joint |= {f"{NEWER}/{k}": v for k, v in newer_world.items()}
    out = solve_registration(joint, older_own, newer_own, RegisterSettings())
    assert out["ok"], out["reason"]
    assert sorted(out["newer_outliers"]) == sorted(list(newer_own)[10:18])
    got = Sim3.from_matrix(np.array(out["matrix"]))
    assert np.allclose(got.matrix(), newer_from_world.inverse().matrix(), atol=1e-6)


def test_umeyama_refuses_points_on_one_line() -> None:
    # Points on one line leave the turn about that line free: any rotation about it fits.
    line = np.stack([np.linspace(0, 3, 10), np.zeros(10), np.zeros(10)], axis=1)
    with pytest.raises(ValueError, match="one line"):
        umeyama(line, line * 2.0 + 1.0)


def test_registration_refuses_camera_paths_along_one_line() -> None:
    # A straight walk: the joint -> own fits cannot tell the turn about the walking direction,
    # so an arbitrary newer -> older similarity used to pass the gate with zero residuals.
    rng = np.random.default_rng(5)
    walk = np.stack([np.linspace(0, 3, 40), np.zeros(40), np.zeros(40)], axis=1)
    older_own = {f"{i:06d}.jpg": p for i, p in enumerate(walk)}
    newer_world = {f"{i:06d}.jpg": p for i, p in enumerate(walk[:30])}
    newer_from_world = random_sim3(rng)
    newer_own = {k: newer_from_world.apply(v[None])[0] for k, v in newer_world.items()}
    joint = {f"{OLDER}/{k}": v for k, v in older_own.items()}
    joint |= {f"{NEWER}/{k}": v for k, v in newer_world.items()}
    out = solve_registration(joint, older_own, newer_own, RegisterSettings())
    assert not out["ok"] and "one line" in out["reason"]


def test_registration_survives_a_trimmed_subset_on_one_line() -> None:
    # Most cameras on a line, every fourth one off it with a little solve noise: the best-half
    # trimming rounds pick only cameras on the line, whose fit leaves the turn free. That subset
    # must end the trimming, not decide the registration.
    rng = np.random.default_rng(6)
    n = 40
    path = np.stack([np.linspace(0, 3, n), np.zeros(n), np.zeros(n)], axis=1)
    off = np.arange(n) % 4 == 0
    path[off] += np.array([0.0, 0.5, 0.3]) * rng.uniform(0.5, 1.0, size=(off.sum(), 1))
    older_own = {f"{i:06d}.jpg": p for i, p in enumerate(path)}
    newer_from_world = random_sim3(rng)
    noisy = path + off[:, None] * rng.normal(size=(n, 3)) * 1e-4
    newer_own = {f"{i:06d}.jpg": newer_from_world.apply(p[None])[0] for i, p in enumerate(noisy)}
    joint = {f"{OLDER}/{k}": v for k, v in older_own.items()}
    joint |= {f"{NEWER}/{k}": v for k, v in older_own.items()}
    out = solve_registration(joint, older_own, newer_own, RegisterSettings())
    assert out["ok"], out["reason"]
    got = Sim3.from_matrix(np.array(out["matrix"]))
    assert np.allclose(got.matrix(), newer_from_world.inverse().matrix(), atol=1e-2)


def test_best_joint_skips_an_unreadable_model(tmp_path: Path) -> None:
    # model_counts counts an unreadable model folder as empty; picking the best joint model
    # must skip it too instead of failing the whole registration.
    names = [f"{OLDER}/{i:06d}.jpg" for i in range(3)] + [f"{NEWER}/{i:06d}.jpg" for i in range(4)]
    write_model(tmp_path / "0", synthetic_model(names, 160, 120, n_points=12))
    (tmp_path / "1").mkdir()
    (tmp_path / "1" / "cameras.bin").write_bytes(b"\x00" * 8)  # a mapper that stopped mid-write
    assert _best_joint(tmp_path) == (0, 3)
