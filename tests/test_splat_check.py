"""Splat_Checker tests (Requirements 14.2-14.9)."""

from __future__ import annotations

import hashlib
import tempfile
from pathlib import Path

import numpy as np
import pytest
from hypothesis import assume, given
from hypothesis import strategies as st
from hypothesis.extra import numpy as hnp

from pipeline.colmap_io import write_model
from pipeline.settings import CheckSettings
from pipeline.splat_check import CheckResult, check_splat
from pipeline.splat_ply import GaussianArrays, parse_header, standard_names, write_splat
from pipeline.tools import scipy_kdtree
from tests.fakes import synthetic_model
from tests.strategies import gaussian_sets


def write_without(path: Path, g: GaussianArrays, omit: str) -> None:
    """Raw test writer: `g` as a binary little-endian PLY with the property `omit` left out."""
    full = path.with_name("full.ply")
    write_splat(full, g)
    header = parse_header(full)
    names = [name for _, name in header.properties]
    rows = np.frombuffer(full.read_bytes()[header.body_offset :], dtype="<f4").reshape(len(g.positions), len(names))
    keep = [i for i, name in enumerate(names) if name != omit]
    lines = ["ply", "format binary_little_endian 1.0", f"element vertex {len(rows)}"]
    lines += [f"property float {names[i]}" for i in keep]
    lines.append("end_header")
    path.write_bytes(("\n".join(lines) + "\n").encode("ascii") + np.ascontiguousarray(rows[:, keep]).tobytes())
    full.unlink()


@st.composite
def splat_and_omitted(draw: st.DrawFn) -> tuple[GaussianArrays, str]:
    g = draw(gaussian_sets(min_n=1, max_n=16))
    return g, draw(st.sampled_from(standard_names(g.sh_degree, normals=False)))


# Feature: commit-pipeline, Property 33: A missing required property is named exactly
@given(case=splat_and_omitted())
def test_missing_required_property_is_named_exactly(case: tuple[GaussianArrays, str]) -> None:
    g, omit = case
    with tempfile.TemporaryDirectory() as tmp:
        clean, scene = Path(tmp) / "clean.ply", Path(tmp) / "sparse0"
        write_model(scene, synthetic_model(["a.jpg", "b.jpg"], 64, 48, n_points=8))
        write_without(clean, g, omit)
        result = check_splat(clean, scene, CheckSettings(chunk=5), scipy_kdtree)
    assert not result.ok
    assert result.missing == (omit,)
    assert any(omit in reason for reason in result.reasons)


# --- Shared helpers ---------------------------------------------------------------------------

FAR_SCENE = synthetic_model(["a.jpg", "b.jpg"], 64, 48, n_points=8)  # points near z = 5, far from results


def valid_splat(n: int, sh_degree: int = 0, normals: bool = False, seed: int = 0) -> GaussianArrays:
    """A result that passes the check with min_gaussians <= n: finite values, rotations of
    norm about 1, positions away from every point of FAR_SCENE."""
    rng = np.random.default_rng(seed)
    k = (sh_degree + 1) ** 2 - 1
    rot = rng.normal(size=(n, 4)).astype(np.float32)
    rot /= np.linalg.norm(rot, axis=1, keepdims=True)
    return GaussianArrays(
        sh_degree=sh_degree,
        positions=(rng.uniform(-1, 1, (n, 3)) + [0, 0, -20]).astype(np.float32),
        normals=rng.normal(size=(n, 3)).astype(np.float32) if normals else None,
        f_dc=rng.normal(size=(n, 3)).astype(np.float32),
        f_rest=rng.normal(size=(n, 3, k)).astype(np.float32),
        opacity=rng.normal(size=n).astype(np.float32),
        scales=rng.normal(-3, 1, (n, 3)).astype(np.float32),
        rotations=rot,
        extras={},
    )


def _check(clean: Path, scene: Path, **settings: int) -> CheckResult:
    s = CheckSettings(**{"min_gaussians": 1, "chunk": 4, **settings})
    return check_splat(clean, scene, s, scipy_kdtree)


def test_a_valid_result_passes(tmp_path: Path) -> None:
    clean, scene = tmp_path / "clean.ply", tmp_path / "sparse0"
    write_model(scene, FAR_SCENE)
    write_splat(clean, valid_splat(10, sh_degree=1, normals=True))
    result = _check(clean, scene)
    assert result.ok and result.reasons == () and result.gaussians == 10 and result.sh_degree == 1


# --- Property 34 (task 16.3) ------------------------------------------------------------------


@st.composite
def bad_value_cases(draw: st.DrawFn) -> tuple[GaussianArrays, set[int]]:
    n = draw(st.integers(1, 30))
    d = draw(st.integers(0, 3))
    g = valid_splat(n, sh_degree=d, normals=draw(st.booleans()), seed=draw(st.integers(0, 1000)))
    bad = set(draw(st.lists(st.integers(0, n - 1), min_size=1, max_size=n, unique=True)))
    required = standard_names(d, normals=False)
    for row in bad:
        if draw(st.booleans()):
            g.rotations[row] = np.float32(draw(st.sampled_from([0.0, 1e-9, -3e-9]))) * np.array(
                [1, 0, 0, 0], dtype=np.float32
            )
            continue
        name = draw(st.sampled_from(required))
        value = draw(st.sampled_from([np.nan, np.inf, -np.inf]))
        if name in ("x", "y", "z"):
            g.positions[row, "xyz".index(name)] = value
        elif name.startswith("f_dc_"):
            g.f_dc[row, int(name[5:])] = value
        elif name.startswith("f_rest_"):
            j = int(name[7:])
            g.f_rest[row].reshape(-1)[j] = value  # file column c*K + j' is f_rest[:, c, j']
        elif name == "opacity":
            g.opacity[row] = value
        elif name.startswith("scale_"):
            g.scales[row, int(name[6:])] = value
        else:
            g.rotations[row, int(name[4:])] = value
    return g, bad


# Feature: commit-pipeline, Property 34: Bad values are counted and located
@given(case=bad_value_cases(), chunk=st.integers(1, 40))
def test_bad_values_are_counted_and_located(case: tuple[GaussianArrays, set[int]], chunk: int) -> None:
    g, bad = case
    with tempfile.TemporaryDirectory() as tmp:
        clean, scene = Path(tmp) / "clean.ply", Path(tmp) / "sparse0"
        write_model(scene, FAR_SCENE)
        write_splat(clean, g)
        result = _check(clean, scene, chunk=chunk)
    assert not result.ok
    expected = (
        f"{len(bad)} Gaussians have a NaN or infinite required property or a rotation with norm "
        f"below 1e-08; the first is index {min(bad)}"
    )
    assert expected in result.reasons, result.reasons


def test_normals_and_extras_are_not_value_checked(tmp_path: Path) -> None:
    clean, scene = tmp_path / "clean.ply", tmp_path / "sparse0"
    write_model(scene, FAR_SCENE)
    g = valid_splat(5, normals=True)
    g.normals[2, 1] = np.nan
    g.extras["seg"] = np.full(5, np.inf, dtype=np.float32)
    write_splat(clean, g)
    assert _check(clean, scene).ok


# --- Property 35 (task 16.4) ------------------------------------------------------------------


@st.composite
def untrained_cases(draw: st.DrawFn) -> tuple[np.ndarray, np.ndarray]:
    xyz = draw(hnp.arrays(np.float64, st.tuples(st.integers(1, 12), st.just(3)), elements=st.floats(-1e3, 1e3)))
    picks = draw(st.lists(st.integers(0, len(xyz) - 1), min_size=1, max_size=20))
    return xyz, xyz[picks].astype(np.float32)


def _matches_any(p: np.ndarray, xyz: np.ndarray) -> bool:
    q = xyz.astype(np.float32).astype(np.float64)
    t = 1e-6 * np.maximum(1.0, np.abs(p.astype(np.float64)))
    return bool((np.abs(q - p.astype(np.float64)) <= t).all(axis=1).any())


# Feature: commit-pipeline, Property 35: Untrained point clouds are recognised
@given(case=untrained_cases(), data=st.data())
def test_untrained_point_clouds_are_recognised(case: tuple[np.ndarray, np.ndarray], data: st.DataObject) -> None:
    xyz, positions = case
    n = len(positions)
    scene_model = synthetic_model(["a.jpg"], 64, 48, n_points=len(xyz))
    scene_model.points3d.xyz[:] = xyz
    g = valid_splat(n)
    g.positions = positions.copy()
    untrained = "untrained point cloud: every position matches a 3D point of the scene"
    with tempfile.TemporaryDirectory() as tmp:
        clean, scene = Path(tmp) / "clean.ply", Path(tmp) / "sparse0"
        write_model(scene, scene_model)
        write_splat(clean, g)
        chunk = data.draw(st.integers(1, 25), label="chunk")
        result = _check(clean, scene, chunk=chunk)
        assert not result.ok and untrained in result.reasons

        row = data.draw(st.integers(0, n - 1), label="row")
        axis = data.draw(st.integers(0, 2), label="axis")
        factor = data.draw(st.floats(3.0, 1e6), label="factor")
        p = g.positions[row].astype(np.float64)
        p[axis] += factor * 1e-6 * max(1.0, abs(p[axis]))
        moved = p.astype(np.float32)
        assume(not _matches_any(moved, xyz))
        g.positions[row] = moved
        write_splat(clean, g)
        result = _check(clean, scene, chunk=chunk)
        assert untrained not in result.reasons


# --- Check failures (task 16.5) ---------------------------------------------------------------


@pytest.mark.parametrize(("n", "ok"), [(4, False), (5, True)])
def test_minimum_gaussian_count(tmp_path: Path, n: int, ok: bool) -> None:
    # The same boundary as 49,999 and 50,000, with min_gaussians set to 5 for speed.
    clean, scene = tmp_path / "clean.ply", tmp_path / "sparse0"
    write_model(scene, FAR_SCENE)
    write_splat(clean, valid_splat(n))
    result = _check(clean, scene, min_gaussians=5)
    assert result.ok is ok
    if not ok:
        assert result.reasons == ("the result has 4 Gaussians; the minimum is 5",)


def test_default_minimum_is_50000() -> None:
    assert CheckSettings().min_gaussians == 50_000


def _header(fmt: str = "binary_little_endian", n: int = 3) -> bytes:
    lines = ["ply", f"format {fmt} 1.0", f"element vertex {n}"]
    lines += [f"property float {name}" for name in standard_names(0, False)] + ["end_header"]
    return ("\n".join(lines) + "\n").encode("ascii")


@pytest.mark.parametrize(
    ("content", "reason"),
    [
        (None, "clean.ply is missing"),
        (b"", "clean.ply is 0 bytes"),
        (_header("ascii"), "clean.ply is not binary little-endian"),
        (_header("binary_big_endian"), "clean.ply is not binary little-endian"),
        (_header() + bytes(3 * 14 * 4 - 1), "clean.ply holds 167 bytes of vertex data; the header declares 3 x 56"),
        (_header() + bytes(3 * 14 * 4 + 2), "clean.ply holds 170 bytes of vertex data; the header declares 3 x 56"),
    ],
)
def test_file_faults(tmp_path: Path, content: bytes | None, reason: str) -> None:
    clean, scene = tmp_path / "clean.ply", tmp_path / "sparse0"
    write_model(scene, FAR_SCENE)
    if content is not None:
        clean.write_bytes(content)
    result = _check(clean, scene)
    assert not result.ok
    assert any(r.startswith(reason) for r in result.reasons), result.reasons
    data = content or b""
    assert result.size_bytes == len(data)
    if content is not None:
        assert result.sha256 == hashlib.sha256(data).hexdigest()


def test_unreadable_scene(tmp_path: Path) -> None:
    clean = tmp_path / "clean.ply"
    write_splat(clean, valid_splat(6))
    result = _check(clean, tmp_path / "no-scene" / "sparse" / "0")
    assert not result.ok
    assert len(result.reasons) == 1
    assert result.reasons[0].startswith("the untrained-point-cloud check could not run: ColmapFormatError")


@pytest.mark.parametrize("n", [1, 9, 40])
def test_sha256_and_size_are_those_of_the_file_bytes(tmp_path: Path, n: int) -> None:
    clean, scene = tmp_path / "clean.ply", tmp_path / "sparse0"
    write_model(scene, FAR_SCENE)
    write_splat(clean, valid_splat(n, sh_degree=2))
    data = clean.read_bytes()
    result = _check(clean, scene, chunk=7)
    assert result.ok
    assert result.size_bytes == len(data)
    assert result.sha256 == hashlib.sha256(data).hexdigest()
