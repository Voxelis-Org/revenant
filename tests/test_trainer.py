"""CPU tests of the Trainer's pure parts (infra/modal/trainer.py); torch and gsplat never load."""

from __future__ import annotations

import math
from pathlib import Path

import hypothesis.extra.numpy as hnp
import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from infra.modal.trainer import (
    STOP_BUDGET,
    STOP_LENGTH,
    densification_end,
    drive_steps,
    finalize_gaussians,
    limit_growth,
    make_plan,
    reset_schedule,
)
from pipeline.scene import TrainingScene
from pipeline.settings import TrainSettings, settings_dict


# Feature: commit-pipeline, Property 22: Opacity resets happen exactly at the planned steps
@given(length=st.integers(min_value=1, max_value=100_000))
def test_reset_schedule_matches_definition(length: int) -> None:
    """Validates: Requirements 11.3"""
    got = reset_schedule(length, 3000, densification_end(length))
    end = min(15_000, math.floor(0.9 * length))
    expected = tuple(s for s in range(1, length) if s % 3000 == 0 and s < end)
    assert got == expected
    assert list(got) == sorted(got)


def test_reset_schedule_default_length() -> None:
    assert densification_end(15_000) == 13_500
    assert reset_schedule(15_000, 3000, densification_end(15_000)) == (3000, 6000, 9000, 12000)


# Feature: commit-pipeline, Property 23: Training stops on the time budget
@given(
    steps=st.integers(min_value=1, max_value=200),
    budget=st.floats(min_value=0, max_value=5000),
    increments=st.lists(st.floats(min_value=0, max_value=100), min_size=201, max_size=201),
)
def test_drive_steps_stops_on_budget(steps: int, budget: float, increments: list[float]) -> None:
    """Validates: Requirements 11.4"""
    readings = [0.0]
    for inc in increments:
        readings.append(readings[-1] + inc)  # non-decreasing clock
    calls: list[int] = []
    it = iter(readings)

    reached, reason = drive_steps(steps, budget, lambda: next(it), calls.append)

    # reading 0 is taken before step 0; reading s + 1 right after step s
    first = next((s for s in range(steps) if readings[s + 1] - readings[0] >= budget), None)
    if first is not None and first + 1 < steps:
        assert (reached, reason) == (first + 1, STOP_BUDGET)
    else:
        assert (reached, reason) == (steps, STOP_LENGTH)
    assert calls == list(range(reached))


@st.composite
def growth_cases(draw: st.DrawFn) -> tuple[np.ndarray, np.ndarray, int]:
    n = draw(st.integers(min_value=0, max_value=60))
    values = st.sampled_from([-1.0, 0.0, 0.5, 1.0, 2.0]) | st.floats(-1e6, 1e6)  # many ties
    score = draw(hnp.arrays(np.float64, n, elements=values))
    cand = draw(hnp.arrays(np.bool_, n))
    allowed = draw(st.integers(min_value=0, max_value=n + 5))
    return score, cand, allowed


# Feature: commit-pipeline, Property 25: Growth never passes the Gaussian cap
@given(case=growth_cases(), cap_slack=st.integers(min_value=0, max_value=10))
def test_limit_growth_keeps_the_best_candidates(case: tuple[np.ndarray, np.ndarray, int], cap_slack: int) -> None:
    """Validates: Requirements 11.11"""
    score, cand, allowed = case
    keep = limit_growth(score, cand, allowed)

    assert keep.dtype == np.bool_ and keep.shape == cand.shape
    assert not np.any(keep & ~cand)  # a subset of the candidates
    assert int(keep.sum()) == min(allowed, int(cand.sum()))
    chosen = np.flatnonzero(keep)
    unchosen = np.flatnonzero(cand & ~keep)
    for i in chosen:
        for j in unchosen:
            assert score[i] > score[j] or (score[i] == score[j] and i < j)

    # growing by the chosen ones from any n <= cap with allowed = cap - n stays within the cap
    cap = allowed + cap_slack
    n_now = cap - allowed
    assert n_now + int(keep.sum()) <= cap


# --- Property 24 (task 25.6) ------------------------------------------------------------------

_F32 = st.floats(width=32, allow_nan=True, allow_infinity=True)
_F32_FINITE = st.floats(-1e6, 1e6, width=32)


@st.composite
def raw_gaussians(draw: st.DrawFn) -> tuple[dict[str, np.ndarray], int]:
    """gsplat-like float32 parameters: mostly finite, some NaN, infinities and zero quaternions."""
    d = draw(st.integers(0, 3))
    n = draw(st.integers(0, 12))
    k = (d + 1) ** 2 - 1

    def arr(shape: tuple[int, ...]) -> np.ndarray:
        a = draw(hnp.arrays(np.float32, shape, elements=_F32_FINITE))
        for _ in range(draw(st.integers(0, 3))):
            if a.size:
                a.reshape(-1)[draw(st.integers(0, a.size - 1))] = draw(_F32)
        return a

    quats = arr((n, 4))
    for row in draw(st.lists(st.integers(0, max(n - 1, 0)), max_size=3)) if n else []:
        quats[row] = 0.0
    opacities = arr((n,))
    if draw(st.booleans()):
        opacities = opacities.reshape(n, 1)  # gsplat may keep a trailing axis
    raw = {
        "means": arr((n, 3)),
        "scales": arr((n, 3)),
        "quats": quats,
        "opacities": opacities,
        "sh0": arr((n, 1, 3)),
        "shN": arr((n, k, 3)),
    }
    return raw, d


def _expected_rows(raw: dict[str, np.ndarray]) -> np.ndarray:
    n = raw["means"].shape[0]
    ok = np.ones(n, dtype=bool)
    for a in raw.values():
        ok &= np.isfinite(a.astype(np.float64)).reshape(n, -1).all(axis=1) if a.size else True
    norm = np.linalg.norm(raw["quats"].astype(np.float64), axis=1)
    return ok & (norm > 0)


# Feature: commit-pipeline, Property 24: Written Gaussians are finite and have unit rotations
@given(case=raw_gaussians())
def test_finalized_gaussians_are_finite_with_unit_rotations(case: tuple[dict[str, np.ndarray], int]) -> None:
    raw, d = case
    keep = _expected_rows(raw)
    n = len(keep)
    if not keep.any():
        with pytest.raises(ValueError, match="no Gaussian with all-finite properties remains"):
            finalize_gaussians(raw, d)
        return
    g, dropped = finalize_gaussians(raw, d)
    kept = int(keep.sum())
    assert dropped == n - kept
    assert len(g.positions) == kept
    for name in ("positions", "normals", "f_dc", "f_rest", "opacity", "scales", "rotations"):
        value = getattr(g, name)
        assert value.dtype == np.float32 and np.isfinite(value).all(), name
    norms = np.linalg.norm(g.rotations.astype(np.float64), axis=1)
    assert np.all(np.abs(norms - 1.0) <= 1e-5)
    assert np.array_equal(g.positions, raw["means"][keep])
    assert np.array_equal(g.opacity, raw["opacities"].reshape(n)[keep])
    assert np.array_equal(g.f_dc, raw["sh0"][keep, 0, :])
    k = (d + 1) ** 2 - 1
    assert g.f_rest.shape == (kept, 3, k)
    assert np.array_equal(g.f_rest, raw["shN"][keep].transpose(0, 2, 1))
    assert np.array_equal(g.normals, np.zeros((kept, 3), dtype=np.float32))
    if d == 3:
        assert 3 * k == 45


def test_finalize_refuses_wrong_shapes() -> None:
    raw = {
        "means": np.zeros((2, 3), np.float32),
        "scales": np.zeros((2, 3), np.float32),
        "quats": np.ones((2, 4), np.float32),
        "opacities": np.zeros(2, np.float32),
        "sh0": np.zeros((2, 1, 3), np.float32),
        "shN": np.zeros((2, 3, 3), np.float32),  # degree 1 needs (2, 3, 3); degree 3 needs (2, 15, 3)
    }
    finalize_gaussians(raw, 1)
    with pytest.raises(ValueError, match="shN has shape"):
        finalize_gaussians(raw, 3)


# --- make_plan (task 25.7) --------------------------------------------------------------------


def tiny_scene(centres: np.ndarray, n_points: int = 4) -> TrainingScene:
    n = len(centres)
    w2c = np.tile(np.eye(4), (n, 1, 1))
    w2c[:, :3, 3] = -centres  # identity rotations: centre = -t
    return TrainingScene(
        names=tuple(f"{i:06d}.jpg" for i in range(n)),
        image_paths=tuple(Path(f"/scene/images/{i:06d}.jpg") for i in range(n)),
        K=np.tile(np.array([[50.0, 0, 16], [0, 50.0, 12], [0, 0, 1]]), (n, 1, 1)),
        world_to_cam=w2c,
        sizes=np.tile([32, 24], (n, 1)),
        points_xyz=np.zeros((n_points, 3)),
        points_rgb=np.zeros((n_points, 3), dtype=np.uint8),
    )


CENTRES = np.array([[0.0, 0, 0], [1, 0, 0], [-1, 0, 0], [0, 2, 0], [100, 0, 0]])


def test_make_plan_defaults() -> None:
    plan = make_plan(settings_dict(TrainSettings()), tiny_scene(CENTRES))
    assert (plan.l1_weight, plan.ssim_weight) == (0.8, 0.2)
    assert plan.steps == 15_000
    assert plan.densify_end == 13_500
    assert plan.reset_steps == (3000, 6000, 9000, 12000)
    assert plan.gaussian_cap == 3_000_000
    assert plan.time_budget_s == 3300.0
    assert plan.sh_degree == 3 and plan.sh_interval == 1000
    assert plan.reset_opacity == 0.01
    # Median centre (0, 0, 0); the camera at 100 is beyond 5x the median distance 1.
    assert plan.extent == pytest.approx(2.2)
    assert plan.lrs["means"] == 1.6e-4 and plan.lrs["means_final_share"] == 0.01


@pytest.mark.parametrize(
    ("steps", "end", "resets"),
    [(1, 0, ()), (3001, 2700, ()), (7000, 6300, (3000, 6000)), (30_000, 15_000, (3000, 6000, 9000, 12000))],
)
def test_make_plan_densification_end_and_resets(steps: int, end: int, resets: tuple[int, ...]) -> None:
    plan = make_plan({"steps": steps}, tiny_scene(CENTRES))
    assert plan.densify_end == end
    assert plan.reset_steps == resets


def test_make_plan_takes_the_given_settings() -> None:
    plan = make_plan({"steps": 500, "gaussian_cap": 1234, "l1_weight": 0.7, "seed": 9}, tiny_scene(CENTRES))
    assert (plan.steps, plan.gaussian_cap, plan.l1_weight, plan.seed) == (500, 1234, 0.7, 9)


@pytest.mark.parametrize(
    ("settings", "scene", "message"),
    [
        ({"nonsense": 1}, tiny_scene(CENTRES), "unknown train settings: nonsense"),
        ({"steps": 0}, tiny_scene(CENTRES), "at least 1 step"),
        ({}, tiny_scene(np.zeros((0, 3))), "no images"),
        ({}, tiny_scene(CENTRES, n_points=0), "no 3D points"),
        ({}, tiny_scene(np.zeros((3, 3))), "the scene extent is 0.0"),
    ],
)
def test_make_plan_refusals(settings: dict, scene: TrainingScene, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        make_plan(settings, scene)


# --- exposure, erank and held-out scoring (ported from omnisplat gsplat_trainer) ---------------

from infra.modal.trainer import (  # noqa: E402
    SH_C0,
    bake_color_transform,
    color_fit,
    effective_rank,
    holdout_views,
    psnr,
)
from pipeline.settings import parse_train_options  # noqa: E402


def test_holdout_views_take_every_nth_image() -> None:
    assert holdout_views(20, 8) == [7, 15]
    assert holdout_views(20, 0) == [] and holdout_views(20, 1) == []


def test_psnr_and_colour_fit() -> None:
    rng = np.random.default_rng(0)
    target = rng.random((8, 8, 3))
    assert psnr(target, target) == math.inf
    assert psnr(np.zeros((2, 2, 3)), np.full((2, 2, 3), 0.1)) == pytest.approx(20.0)
    darker = 0.5 * target + 0.1  # an exposure change only
    assert psnr(color_fit(darker, target), target) > 60


@given(
    m=hnp.arrays(np.float64, (3, 3), elements=st.floats(-2, 2)),
    b=hnp.arrays(np.float64, (3,), elements=st.floats(-1, 1)),
    c0=hnp.arrays(np.float64, (3,), elements=st.floats(-2, 2)),
)
def test_baking_a_colour_transform_matches_applying_it_to_the_render(m, b, c0) -> None:
    # Degree 0 render: rgb = SH_C0 c0 + 0.5. Baked colours must render to M rgb + b.
    transform = np.concatenate([m, b[:, None]], axis=1)
    sh0, shn = bake_color_transform(c0.reshape(1, 1, 3), np.zeros((1, 3, 3)), transform)
    rgb = SH_C0 * c0 + 0.5
    np.testing.assert_allclose(SH_C0 * sh0[0, 0] + 0.5, m @ rgb + b, atol=1e-9)
    assert shn.shape == (1, 3, 3)


def test_effective_rank_of_needle_disc_and_ball() -> None:
    logs = np.log(np.array([[1.0, 1e-4, 1e-4], [1.0, 1.0, 1e-4], [1.0, 1.0, 1.0]]))
    np.testing.assert_allclose(effective_rank(logs), [1.0, 2.0, 3.0], atol=1e-3)


def test_plan_carries_exposure_erank_and_holdout() -> None:
    plan = make_plan({"steps": 3000, "holdout_every": 8}, tiny_scene(CENTRES))
    assert plan.exposure_lr == 0.001 and plan.erank_lambda == 0.01
    assert plan.erank_start == 700 and plan.holdout_every == 8
    with pytest.raises(ValueError):
        make_plan({"holdout_every": 1}, tiny_scene(CENTRES))
    with pytest.raises(ValueError):
        make_plan({"exposure_lr": -1.0}, tiny_scene(CENTRES))


def test_train_options_are_typed_and_checked() -> None:
    assert parse_train_options(["exposure_lr=0", "holdout_every=8", "strategy=default"]) == {
        "exposure_lr": 0.0,
        "holdout_every": 8,
        "strategy": "default",
    }
    for bad in (["nope=1"], ["prior_mode=depth"], ["steps"], ["steps=1.5"], ["steps=1", "steps=2"]):
        with pytest.raises(ValueError):
            parse_train_options(bad)


# --- normal losses and fused SSIM (T10; Voxelis config.toml, omnisplat gsplat_trainer) -----------

from infra.modal.trainer import depth_normal_weight_at, normal_weight_at  # noqa: E402
from pipeline.priors import camera_facing_normals  # noqa: E402


def test_normal_losses_are_off_by_default_and_scheduled_when_on() -> None:
    off = make_plan({"steps": 30_000}, tiny_scene(CENTRES))
    assert off.normal_lambda == 0 and off.depth_normal_lambda == 0 and not off.fused_ssim
    assert normal_weight_at(5000, off) == 0 and depth_normal_weight_at(20_000, off) == 0
    on = make_plan(
        {"steps": 30_000, "normal_lambda": 0.05, "depth_normal_lambda": 0.05, "fused_ssim": True},
        tiny_scene(CENTRES),
    )
    assert on.depth_normal_start == 7_000 and on.normal_start == 3000 and on.fused_ssim
    assert [normal_weight_at(s, on) for s in (2999, 3000, 3001, 3004, 3008)] == [0, 0.05, 0, 0.05, 0.05]
    assert depth_normal_weight_at(6999, on) == 0 and depth_normal_weight_at(7000, on) == 0.05
    for bad in ({"normal_lambda": -1.0}, {"normal_every": 0}, {"depth_normal_lambda": -0.1}):
        with pytest.raises(ValueError):
            make_plan(bad, tiny_scene(CENTRES))


def test_bool_train_options_are_spelled_out() -> None:
    assert parse_train_options(["fused_ssim=true"]) == {"fused_ssim": True}
    assert parse_train_options(["fused_ssim=0"]) == {"fused_ssim": False}
    with pytest.raises(ValueError, match="true or false"):
        parse_train_options(["fused_ssim=yes"])


def test_prior_normals_are_turned_to_face_the_camera() -> None:
    k = np.array([[10.0, 0, 2], [0, 10.0, 2], [0, 0, 1]])
    normal = np.zeros((4, 4, 3))
    normal[..., 2] = 2.0  # pointing away from the camera, not unit
    normal[0, 0] = 0.0  # missing
    out = camera_facing_normals(normal, k)
    np.testing.assert_allclose(out[1:, :, 2], -1.0)
    assert (out[0, 0] == 0).all()
    np.testing.assert_allclose(np.linalg.norm(out[1:], axis=-1), 1.0, atol=1e-6)
    np.testing.assert_allclose(camera_facing_normals(-normal, k), out)  # either sign in, same out


def test_torch_normal_helpers_on_a_plane() -> None:
    """Runs where torch is installed (the GPU images, a CUDA workstation); skipped on the Mac."""
    torch = pytest.importorskip("torch")
    from infra.modal.trainer import _depth_normal_loss, _depth_to_normals, _gaussian_normals, _normal_loss

    k = torch.tensor([[20.0, 0, 8], [0, 20.0, 8], [0, 0, 1]])
    depth = torch.full((16, 16), 3.0)  # a wall facing the camera
    normals, valid = _depth_to_normals(depth, k)
    assert valid[1:-1, 1:-1].all() and not valid[0].any()
    assert torch.allclose(normals[valid], torch.tensor([0.0, 0.0, -1.0]).expand_as(normals[valid]), atol=1e-5)
    prior = torch.zeros(16, 16, 3)
    prior[..., 2] = -1.0
    alpha = torch.ones(1, 1, 16, 16)
    assert float(_depth_normal_loss(depth[None, None], alpha, depth, prior, k)) < 1e-6
    tilted = torch.nn.functional.normalize(torch.tensor([1.0, 0.0, -1.0]), dim=0).expand(16, 16, 3)
    assert float(_depth_normal_loss(depth[None, None], alpha, depth, tilted, k)) == pytest.approx(1 - 2**-0.5, abs=1e-4)
    # a flat disc in the z = 3 plane, shortest axis z: its normal faces the camera at the origin
    quats = torch.tensor([[1.0, 0, 0, 0]])
    scales = torch.log(torch.tensor([[0.1, 0.1, 0.001]]))
    n = _gaussian_normals(quats, scales, torch.tensor([[0.0, 0.0, 3.0]]), torch.eye(4))
    assert torch.allclose(n, torch.tensor([[0.0, 0.0, -1.0]]))
    rendered = 0.5 * torch.tensor([0.0, 0.0, -1.0]).view(1, 3, 1, 1).expand(1, 3, 32, 32)  # half-covered colour
    assert float(_normal_loss(rendered, 0.6 * torch.ones(1, 1, 32, 32), prior)) < 1e-6
