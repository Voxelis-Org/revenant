"""The Trainer: gsplat training of one Scene_Folder (Requirements 11.2-11.5, 11.7, 11.10, 11.11).

Only numpy and `pipeline` modules load at import time. torch and gsplat are imported inside
`train_scene` and `capped_default_strategy`, so the pure parts below have CPU tests
(tests/test_trainer.py) and this module imports on a Mac without either package.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass

import numpy as np

from pipeline.scene import TrainingScene, scene_extent
from pipeline.settings import PRIOR_MODES, TrainSettings
from pipeline.splat_ply import GaussianArrays

STOP_LENGTH = "training length"
STOP_BUDGET = "time budget"
ROT_TOLERANCE = 1e-5  # Requirement 11.5


@dataclass(frozen=True)
class TrainPlan:
    steps: int
    time_budget_s: float
    sh_degree: int
    sh_interval: int
    l1_weight: float
    ssim_weight: float
    densify_start: int
    densify_every: int
    densify_end: int
    reset_every: int
    reset_opacity: float
    reset_steps: tuple[int, ...]
    gaussian_cap: int
    extent: float
    lrs: dict[str, float]  # means (before the extent), means_final_share, scales, quats, opacities, sh0, shN
    seed: int
    strategy: str = "default"  # "mcmc" or "default"
    mcmc_cap: int = 1_000_000
    mcmc_refine_stop: int = 13_500
    opacity_reg: float = 0.0
    scale_reg: float = 0.0
    init_opacity: float = 0.1
    init_scale_factor: float = 1.0
    near_plane: float = 0.01  # absolute, scene units
    prior_mode: str = "none"
    prior_weight: float = 0.08
    prior_seed_cap: int = 4096
    exposure_lr: float = 0.0
    erank_lambda: float = 0.0
    erank_start: int = 0
    holdout_every: int = 0
    normal_lambda: float = 0.0
    normal_start: int = 3000
    normal_every: int = 4
    depth_normal_lambda: float = 0.0
    depth_normal_start: int = 0
    fused_ssim: bool = False


def normal_weight_at(step: int, plan: TrainPlan) -> float:
    """The rendered-normal loss weight at `step`: normal_lambda from normal_start on, every
    normal_every steps (the steps that pay for a second render pass), else 0. Pure."""
    on = plan.normal_lambda > 0 and step >= plan.normal_start and (step - plan.normal_start) % plan.normal_every == 0
    return plan.normal_lambda if on else 0.0


def depth_normal_weight_at(step: int, plan: TrainPlan) -> float:
    """The depth-normal loss weight at `step`: depth_normal_lambda from depth_normal_start on. Pure."""
    return plan.depth_normal_lambda if plan.depth_normal_lambda > 0 and step >= plan.depth_normal_start else 0.0


def densification_end(steps: int, max_end: int = 15_000, share: float = 0.9) -> int:
    """min(15,000, floor(0.9 x steps)) (Requirement 11.3, values reported by earlier work)."""
    return min(int(max_end), math.floor(share * steps))


def reset_schedule(steps: int, every: int, densify_end: int) -> tuple[int, ...]:
    """The steps s > 0 with s a multiple of `every`, s < steps and s < densify_end (11.3)."""
    if every <= 0:
        raise ValueError(f"the opacity reset interval must be positive, got {every}")
    return tuple(s for s in range(every, steps, every) if s < densify_end)


def sh_degree_at(step: int, interval: int, max_degree: int) -> int:
    """The SH degree used at `step`: one more degree every `interval` steps, up to `max_degree`."""
    return min(step // interval, max_degree)


def position_lr(step: int, steps: int, base: float, extent: float, final_share: float) -> float:
    """The means learning rate at `step`: base x extent, decaying exponentially to
    `final_share` of that at `steps` (gsplat simple_trainer's ExponentialLR, gamma = share^(1/steps))."""
    return base * extent * final_share ** (step / steps)


def should_stop(elapsed_s: float, budget_s: float) -> bool:
    """True once the training time has reached the budget (11.4)."""
    return elapsed_s >= budget_s


def drive_steps(
    steps: int,
    budget_s: float,
    clock: Callable[[], float],
    step_fn: Callable[[int], None],
    t0: float | None = None,
) -> tuple[int, str]:
    """Run `step_fn(0..steps-1)`, stopping after the first step at which `clock() - t0` reaches
    the budget, unless that step is the last one. Returns (reached step count, stop reason).
    `t0` defaults to one clock reading taken just before step 0 (Requirement 11.4)."""
    start = clock() if t0 is None else t0
    for s in range(steps):
        step_fn(s)
        if should_stop(clock() - start, budget_s) and s + 1 < steps:
            return s + 1, STOP_BUDGET
    return steps, STOP_LENGTH


def limit_growth(score: np.ndarray, candidates: np.ndarray, allowed: int) -> np.ndarray:
    """A boolean mask holding the `allowed` highest-scoring candidates (all of them when there
    are no more than `allowed`); ties go to the lower index, NaN scores rank last (11.11)."""
    cand = np.asarray(candidates, dtype=bool).reshape(-1)
    score = np.asarray(score, dtype=np.float64).reshape(-1)
    if score.shape != cand.shape:
        raise ValueError(f"score has {score.size} entries but candidates has {cand.size}")
    if allowed < 0:
        raise ValueError(f"allowed must be >= 0, got {allowed}")
    idx = np.flatnonzero(cand)
    keep = np.zeros(cand.shape, dtype=bool)
    if len(idx) <= allowed:
        keep[idx] = True
        return keep
    s = score[idx]
    neg = np.where(np.isnan(s), np.inf, -s)  # ascending: highest score first, NaN last
    order = np.lexsort((idx, neg))  # primary key last: -score, then index
    keep[idx[order[:allowed]]] = True
    return keep


def finalize_gaussians(raw: Mapping[str, np.ndarray], sh_degree: int) -> tuple[GaussianArrays, int]:
    """gsplat parameters as numpy (`means` (N,3), `scales` (N,3) log, `quats` (N,4) wxyz,
    `opacities` (N,) logit, `sh0` (N,1,3), `shN` (N,K,3)) -> float32 GaussianArrays with zero
    normals, plus the count of rows dropped. Quaternions are normalised in float64 (a zero one
    becomes NaN); every row with a non-finite value is dropped (Requirements 11.5, 11.10).
    Raises ValueError when no row remains."""
    k = (sh_degree + 1) ** 2 - 1
    means = np.asarray(raw["means"], dtype=np.float64)
    n = means.shape[0] if means.ndim == 2 else -1
    shapes = {
        "means": (n, 3),
        "scales": (n, 3),
        "quats": (n, 4),
        "opacities": (n,),
        "sh0": (n, 1, 3),
        "shN": (n, k, 3),
    }
    arrays = {}
    for name, shape in shapes.items():
        arr = np.asarray(raw[name])
        if name == "opacities" and arr.ndim == 2 and arr.shape[1:] == (1,):
            arr = arr[:, 0]
        if arr.shape != shape:
            raise ValueError(f"{name} has shape {arr.shape}; expected {shape}")
        arrays[name] = arr

    q = arrays["quats"].astype(np.float64)
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        q = q / np.linalg.norm(q, axis=1, keepdims=True)
        rotations = q.astype(np.float32)
        positions = arrays["means"].astype(np.float32)
        scales = arrays["scales"].astype(np.float32)
        opacity = arrays["opacities"].astype(np.float32)
        f_dc = arrays["sh0"][:, 0, :].astype(np.float32)
        f_rest = np.ascontiguousarray(arrays["shN"].transpose(0, 2, 1)).astype(np.float32)  # (N, 3, K)

    finite = (
        np.isfinite(positions).all(axis=1)
        & np.isfinite(scales).all(axis=1)
        & np.isfinite(rotations).all(axis=1)
        & np.isfinite(opacity)
        & np.isfinite(f_dc).all(axis=1)
        & np.isfinite(f_rest.reshape(max(n, 0), 3 * k)).all(axis=1)  # explicit width: -1 fails for n = 0
    )
    kept = int(finite.sum())
    if kept == 0:
        raise ValueError(f"no Gaussian with all-finite properties remains (of {n}); no splat was written")
    rotations = rotations[finite]
    norms = np.linalg.norm(rotations.astype(np.float64), axis=1)
    if not np.all(np.abs(norms - 1.0) <= ROT_TOLERANCE):
        raise ValueError("a rotation is not unit length after normalisation")
    g = GaussianArrays(
        sh_degree=sh_degree,
        positions=positions[finite],
        normals=np.zeros((kept, 3), dtype=np.float32),
        f_dc=f_dc[finite],
        f_rest=f_rest[finite],
        opacity=opacity[finite],
        scales=scales[finite],
        rotations=rotations,
        extras={},
    )
    return g, n - kept


def holdout_views(count: int, every: int) -> list[int]:
    """Indices of the held-out images: every n-th, starting at n - 1; none when every <= 1
    (omnisplat gsplat_trainer.holdout_views)."""
    return list(range(every - 1, count, every)) if every > 1 else []


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((np.asarray(a, np.float64) - np.asarray(b, np.float64)) ** 2))
    return float("inf") if mse <= 0 else -10.0 * math.log10(mse)


def color_fit(render: np.ndarray, target: np.ndarray) -> np.ndarray:
    """The render through the least-squares 3x4 colour transform onto the target ([H, W, 3] in
    0..1), so a held-out score compares geometry and detail, not exposure (omnisplat)."""
    x = np.concatenate([render.reshape(-1, 3), np.ones((render.size // 3, 1))], axis=1)
    coef, *_ = np.linalg.lstsq(x, target.reshape(-1, 3), rcond=None)
    return np.clip(x @ coef, 0.0, 1.0).reshape(render.shape)


def bake_color_transform(sh0: np.ndarray, shn: np.ndarray, transform: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Apply a 3x4 colour transform (rgb' = M rgb + b) to the splat's own colours, exact before
    clamping: c_k -> M c_k for k > 0, and c_0 -> M c_0 + (M 0.5 + b - 0.5) / SH_C0. sh0 (N, 1, 3),
    shn (N, K, 3), transform (3, 4). From omnisplat gsplat_trainer.bake_color_transform."""
    m, b = np.asarray(transform[:, :3], np.float64), np.asarray(transform[:, 3], np.float64)
    offset = (m @ np.full(3, 0.5) + b - 0.5) / SH_C0
    return (sh0 @ m.T + offset).astype(sh0.dtype), (shn @ m.T).astype(shn.dtype)


def effective_rank(log_scales: np.ndarray) -> np.ndarray:
    """exp(entropy of the normalised squared scales): 1 = a needle, 2 = a disc, 3 = a ball."""
    s2 = np.exp(2.0 * np.asarray(log_scales, dtype=np.float64))
    q = s2 / np.maximum(s2.sum(axis=1, keepdims=True), 1e-300)
    return np.exp(-(q * np.log(np.maximum(q, 1e-300))).sum(axis=1))


def mcmc_noise_lr(means_lr: float, extent: float) -> float:
    """The lr handed to MCMCStrategy, whose position noise is covariance x lr x noise_lr.
    gsplat's own trainer normalises scenes to about 1 unit; COLMAP units keep covariances
    extent^2 and the means lr extent times larger, so dividing by extent^2 gives the noise gsplat
    intends (earlier work: without it 96 % of a 32-unit room's splats ended invisible)."""
    return means_lr / max(extent, 1e-12) ** 2


def median_scene_depth(scene: TrainingScene, max_points: int = 20_000) -> float:
    """Median depth of the SfM points in front of the cameras (an evenly spaced subset of at
    most `max_points` points); 0.0 when no point is in front of any camera. Pure."""
    xyz = np.asarray(scene.points_xyz, dtype=np.float64)
    if len(xyz) == 0 or len(scene.names) == 0:
        return 0.0
    if len(xyz) > max_points:
        xyz = xyz[np.linspace(0, len(xyz) - 1, max_points).astype(np.int64)]
    w2c = np.asarray(scene.world_to_cam, dtype=np.float64)
    z = np.einsum("ij,pj->pi", w2c[:, 2, :3], xyz) + w2c[:, 2, 3][None, :]  # (P, I)
    z = z[z > 0]
    return float(np.median(z)) if len(z) else 0.0


def make_plan(settings: Mapping, scene: TrainingScene) -> TrainPlan:
    """The TrainPlan for `scene` from a TrainSettings dict (settings_dict(TrainSettings())).
    Unknown keys are refused; missing keys take the TrainSettings defaults."""
    names = {f.name for f in dataclasses.fields(TrainSettings)}
    unknown = sorted(set(settings) - names)
    if unknown:
        raise ValueError(f"unknown train settings: {', '.join(unknown)}")
    t = TrainSettings(**dict(settings))
    if t.steps < 1:
        raise ValueError(f"the training length must be at least 1 step, got {t.steps}")
    if t.prior_mode not in PRIOR_MODES or not 0 <= t.prior_weight <= 1 or t.prior_seed_cap < 0:
        raise ValueError("invalid depth prior mode, loss weight, or seed cap")
    if len(scene.names) == 0:
        raise ValueError("the scene has no images")
    if len(scene.points_xyz) == 0:
        raise ValueError("the scene has no 3D points to start the Gaussians from")
    extent = scene_extent(scene.world_to_cam, t.extent_outlier_factor, t.extent_margin)
    if not math.isfinite(extent) or extent <= 0.0:
        # scene_extent returns 0.0 when every camera sits at one spot; the means learning rate
        # would be 0 and the size thresholds meaningless.
        raise ValueError(f"the scene extent is {extent}: the cameras do not move apart, so nothing can be trained")
    densify_end = densification_end(t.steps, t.densify_end_max, t.densify_end_share)
    if t.exposure_lr < 0 or t.erank_lambda < 0 or t.holdout_every < 0 or t.holdout_every == 1:
        raise ValueError("exposure_lr and erank_lambda must be >= 0 and holdout_every 0 or at least 2")
    if t.normal_lambda < 0 or t.depth_normal_lambda < 0 or t.normal_every < 1 or t.normal_start_step < 0:
        raise ValueError(
            "normal_lambda and depth_normal_lambda must be >= 0, normal_every >= 1, normal_start_step >= 0"
        )
    if t.strategy not in ("mcmc", "default"):
        raise ValueError(f"the training strategy must be 'mcmc' or 'default', got {t.strategy!r}")
    mcmc = t.strategy == "mcmc"
    depth = median_scene_depth(scene)
    near = t.near_plane_share * depth if t.near_plane_share > 0 and depth > 0 else 0.01
    return TrainPlan(
        strategy=t.strategy,
        mcmc_cap=min(t.mcmc_cap, t.gaussian_cap),
        mcmc_refine_stop=min(t.mcmc_refine_stop_max, (9 * t.steps) // 10),
        opacity_reg=t.opacity_reg if mcmc else 0.0,
        scale_reg=t.scale_reg if mcmc else 0.0,
        init_opacity=t.mcmc_init_opacity if mcmc else INIT_OPACITY,
        init_scale_factor=t.mcmc_init_scale if mcmc else 1.0,
        near_plane=float(near),
        prior_mode=t.prior_mode,
        prior_weight=t.prior_weight,
        prior_seed_cap=t.prior_seed_cap,
        exposure_lr=t.exposure_lr,
        erank_lambda=t.erank_lambda,
        erank_start=(7 * t.steps) // 30,
        holdout_every=t.holdout_every,
        normal_lambda=t.normal_lambda,
        normal_start=t.normal_start_step,
        normal_every=t.normal_every,
        depth_normal_lambda=t.depth_normal_lambda,
        depth_normal_start=(7 * t.steps) // 30,
        fused_ssim=t.fused_ssim,
        steps=t.steps,
        time_budget_s=float(t.time_budget_s),
        sh_degree=t.sh_degree,
        sh_interval=t.sh_interval,
        l1_weight=t.l1_weight,
        ssim_weight=t.ssim_weight,
        densify_start=t.densify_start,
        densify_every=t.densify_every,
        densify_end=densify_end,
        reset_every=t.reset_every,
        reset_opacity=t.reset_opacity,
        reset_steps=reset_schedule(t.steps, t.reset_every, densify_end),
        gaussian_cap=t.gaussian_cap,
        extent=extent,
        lrs={
            "means": t.lr_means,
            "means_final_share": t.lr_means_final_share,
            "scales": t.lr_scales,
            "quats": t.lr_quats,
            "opacities": t.lr_opacities,
            "sh0": t.lr_sh0,
            "shN": t.lr_shn,
        },
        seed=t.seed,
    )


# --- the CUDA path (runs only in the Modal container; never on the Mac) ----------------------

GSPLAT_REQUIRED = "1.5.3"  # pins.GSPLAT_VERSION; the reset and _grow_gs notes below hold for it
PRUNE_OPACITY = 0.005  # gsplat DefaultStrategy prune_opa default, = CleanSettings.opacity_cut
INIT_OPACITY = 0.1  # gsplat simple_trainer init_opacity default, unmeasured here
SH_C0 = 0.28209479177387814  # degree-0 SH basis constant (gsplat examples/utils.rgb_to_sh)
LOG_EVERY = 500  # steps between progress lines


def capped_default_strategy(**kwargs):
    """A gsplat DefaultStrategy whose growth stops at `gaussian_cap` Gaussians (11.11).

    `cap_reached_step` is the first refinement step at which the count reached the cap, or None.
    torch and gsplat are imported here, so calling this needs both.
    """
    import torch
    from gsplat.strategy import DefaultStrategy
    from gsplat.strategy.ops import duplicate, split

    @dataclass
    class CappedDefaultStrategy(DefaultStrategy):
        gaussian_cap: int = TrainSettings.gaussian_cap
        cap_reached_step: int | None = None

        @torch.no_grad()
        def _grow_gs(self, params, optimizers, state, step):
            # Adapted from gsplat v1.5.3, gsplat/strategy/default.py, DefaultStrategy._grow_gs.
            # Copyright 2024 the gsplat authors (nerfstudio-project/gsplat), licensed under the
            # Apache License, Version 2.0: http://www.apache.org/licenses/LICENSE-2.0
            # Changed here: the duplicate and split candidates are limited to the `allowed`
            # highest image-plane gradients so the count never passes `gaussian_cap`.
            count = state["count"]
            grads = state["grad2d"] / count.clamp_min(1)
            device = grads.device

            is_grad_high = grads > self.grow_grad2d
            is_small = torch.exp(params["scales"]).max(dim=-1).values <= self.grow_scale3d * state["scene_scale"]
            is_dupli = is_grad_high & is_small
            is_large = ~is_small
            is_split = is_grad_high & is_large
            if step < self.refine_scale2d_stop_iter:
                is_split |= state["radii"] > self.grow_scale2d

            n = len(params["means"])
            allowed = self.gaussian_cap - n
            if allowed <= 0:
                if self.cap_reached_step is None:
                    self.cap_reached_step = int(step)
                return 0, 0
            cand = is_dupli | is_split
            if int(cand.sum().item()) > allowed:
                keep = limit_growth(grads.detach().cpu().numpy(), cand.detach().cpu().numpy(), allowed)
                keep_t = torch.from_numpy(keep).to(device)
                is_dupli &= keep_t
                is_split &= keep_t
            n_dupli = int(is_dupli.sum().item())
            n_split = int(is_split.sum().item())

            # first duplicate (each adds one Gaussian)
            if n_dupli > 0:
                duplicate(params=params, optimizers=optimizers, state=state, mask=is_dupli)

            # new GSs added by duplication will not be split
            is_split = torch.cat([is_split, torch.zeros(n_dupli, dtype=torch.bool, device=device)])

            # then split (each replaces one Gaussian by two)
            if n_split > 0:
                split(
                    params=params,
                    optimizers=optimizers,
                    state=state,
                    mask=is_split,
                    revised_opacity=self.revised_opacity,
                )
            if len(params["means"]) >= self.gaussian_cap and self.cap_reached_step is None:
                self.cap_reached_step = int(step)
            return n_dupli, n_split

    return CappedDefaultStrategy(**kwargs)


def _ssim(x, y, window: int = 11, sigma: float = 1.5):
    """Mean SSIM of two (B, C, H, W) images in [0, 1], Gaussian window, valid padding
    (the formula of Wang et al. 2004 with C1 = 0.01^2, C2 = 0.03^2). Unmeasured: Risk 9."""
    import torch
    import torch.nn.functional as F

    c = x.shape[1]
    coords = torch.arange(window, dtype=x.dtype, device=x.device) - window // 2
    g = torch.exp(-(coords**2) / (2 * sigma**2))
    g = g / g.sum()
    w = (g[:, None] * g[None, :]).expand(c, 1, window, window).contiguous()
    mu_x = F.conv2d(x, w, groups=c)
    mu_y = F.conv2d(y, w, groups=c)
    sxx = F.conv2d(x * x, w, groups=c) - mu_x**2
    syy = F.conv2d(y * y, w, groups=c) - mu_y**2
    sxy = F.conv2d(x * y, w, groups=c) - mu_x * mu_y
    c1, c2 = 0.01**2, 0.03**2
    m = ((2 * mu_x * mu_y + c1) * (2 * sxy + c2)) / ((mu_x**2 + mu_y**2 + c1) * (sxx + syy + c2))
    return m.mean()


def _mean_neighbour_distance(points, k: int = 3, fallback: float = 0.01):
    """RMS distance of each point to its k nearest other points (gsplat simple_trainer's init
    scale), on the GPU in row chunks of about 2^28 distances. `fallback` for a single point."""
    import torch

    n = len(points)
    kk = min(k + 1, n)
    if kk <= 1:
        return torch.full((n,), fallback, device=points.device)
    rows = max(1, (1 << 28) // n)
    out = torch.empty(n, device=points.device)
    for start in range(0, n, rows):
        d = torch.cdist(points[start : start + rows], points)
        near = torch.topk(d, kk, dim=1, largest=False).values[:, 1:]
        out[start : start + rows] = torch.sqrt((near**2).mean(dim=1))
    return out.clamp_min(1e-7)  # duplicate points would give log(0)


def _erank_loss(log_scales):
    """mean max(-log(erank - 1 + eps), 0): large for needles, zero once a splat is at least a
    disc (the erank paper's term, as in omnisplat and Voxelis)."""
    import torch

    s2 = torch.exp(2.0 * log_scales)
    q = s2 / s2.sum(dim=-1, keepdim=True).clamp_min(1e-30)
    erank = torch.exp(-(q * torch.log(q.clamp_min(1e-30))).sum(dim=-1))
    return torch.clamp(-torch.log(erank - 1.0 + 1e-5), min=0.0).mean()


def _at_prior_size(depth, alpha, size):
    """(depth, coverage) of a (1, 1, H, W) depth and alpha render, area-averaged to the prior
    map's (h, w): depth weighted by coverage, so half-covered pixels do not pull it to 0."""
    import torch.nn.functional as F

    weight = F.interpolate(alpha, size=size, mode="area")[0, 0]
    predicted = F.interpolate(depth * alpha, size=size, mode="area")[0, 0] / weight.clamp_min(1e-6)
    return predicted, weight


def _depth_loss(depth, alpha, prior):
    """Robust log-depth loss on calibrated prior pixels with an opaque-enough render."""
    import torch.nn.functional as F

    predicted, weight = _at_prior_size(depth, alpha, prior.shape)
    valid = (weight.detach() >= 0.3) & (prior > 0)
    error = F.smooth_l1_loss(predicted.clamp_min(1e-6).log(), prior.clamp_min(1e-6).log(), beta=0.1, reduction="none")
    return (error * valid).sum() / valid.sum().clamp_min(1)


def _gaussian_normals(quats, log_scales, means, w2c):
    """(N, 3) camera-space unit normal of each Gaussian: its shortest axis, turned to face the
    camera (DN-Splatter; omnisplat gsplat_trainer.gaussian_normals). quats are (w, x, y, z)."""
    import torch
    import torch.nn.functional as F

    w, x, y, z = F.normalize(quats, dim=-1).unbind(-1)
    rotation = torch.stack(
        [
            1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
            2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
            2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y),
        ],
        dim=-1,
    ).reshape(-1, 3, 3)  # fmt: skip
    shortest = log_scales.argmin(dim=-1)
    world = rotation[torch.arange(len(rotation), device=rotation.device), :, shortest]
    r, t = w2c[:3, :3], w2c[:3, 3]
    normals = world @ r.T
    toward_camera = ((means @ r.T + t) * normals).sum(dim=-1, keepdim=True) < 0
    return torch.where(toward_camera, normals, -normals)


def _depth_to_normals(depth, k):
    """(H, W, 3) camera-space unit normals of an (H, W) z-depth map from central differences of
    the back-projected pixel centres, turned to face the camera, and (H, W) validity (depth here
    and at the four neighbours). omnisplat gsplat_trainer.depth_to_normals."""
    import torch
    import torch.nn.functional as F

    height, width = depth.shape
    v, u = torch.meshgrid(
        torch.arange(height, device=depth.device, dtype=depth.dtype) + 0.5,
        torch.arange(width, device=depth.device, dtype=depth.dtype) + 0.5,
        indexing="ij",
    )
    points = torch.stack([(u - k[0, 2]) / k[0, 0] * depth, (v - k[1, 2]) / k[1, 1] * depth, depth], dim=-1)
    du, dv = torch.zeros_like(points), torch.zeros_like(points)
    du[:, 1:-1] = points[:, 2:] - points[:, :-2]
    dv[1:-1, :] = points[2:, :] - points[:-2, :]
    normals = F.normalize(torch.cross(du, dv, dim=-1), dim=-1)
    normals = torch.where((normals * points).sum(-1, keepdim=True) > 0, -normals, normals)
    ok = depth > 0
    valid = torch.zeros_like(ok)
    valid[1:-1, 1:-1] = ok[1:-1, 1:-1] & ok[1:-1, 2:] & ok[1:-1, :-2] & ok[2:, 1:-1] & ok[:-2, 1:-1]
    return normals, valid


def _cosine_loss(normals, prior_normal, valid):
    """Mean (1 - cos) between unit (h, w, 3) maps over `valid` pixels (0 when none)."""
    cosine = (normals * prior_normal).sum(dim=-1)
    return ((1.0 - cosine) * valid).sum() / valid.sum().clamp_min(1)


def _depth_normal_loss(depth, alpha, prior_depth, prior_normal, k_prior):
    """The rendered depth's normals against the prior's (camera-facing unit) normals, at the prior
    map's size; `k_prior` is that map's PINHOLE matrix (Voxelis depth_normal_weight)."""
    predicted, weight = _at_prior_size(depth, alpha, prior_depth.shape)
    normals, ok = _depth_to_normals(predicted, k_prior)
    has_normal = prior_normal.norm(dim=-1) > 0.5
    return _cosine_loss(normals, prior_normal, ok & (weight.detach() >= 0.3) & (prior_depth > 0) & has_normal)


def _normal_loss(rendered, alpha, prior_normal):
    """(1, 3, H, W) rendered Gaussian normals (accumulated, so not unit) against the prior's
    normals at its size, where the render covers at least half the pixel (DN-Splatter)."""
    import torch.nn.functional as F

    size = prior_normal.shape[:2]
    weight = F.interpolate(alpha, size=size, mode="area")[0, 0]
    normals = F.normalize(F.interpolate(rendered, size=size, mode="area")[0].permute(1, 2, 0), dim=-1)
    return _cosine_loss(normals, prior_normal, (weight.detach() >= 0.5) & (prior_normal.norm(dim=-1) > 0.5))


def _ssim_function(use_fused: bool, log: Callable[[str], None]):
    """(ssim(x, y) of two (1, 3, H, W) images, its name for the report). fused-ssim when asked
    for and installed (valid padding, like _ssim); else the conv2d SSIM, and the log says why."""
    if use_fused:
        try:
            from fused_ssim import fused_ssim
        except ImportError as exc:
            log(f"ssim: fused-ssim is not installed ({exc}); using the conv2d SSIM")
            return _ssim, "conv2d (fused-ssim not installed)"
        return (lambda x, y: fused_ssim(x.contiguous(), y.contiguous(), padding="valid")), "fused-ssim"
    return _ssim, "conv2d"


def train_scene(
    scene_dir, out_ply, plan: TrainPlan, log: Callable[[str], None], *, prior_info: dict | None = None
) -> dict:
    """Train `scene_dir` with gsplat on the GPU, write `out_ply` (a Splat_PLY, SH degree
    plan.sh_degree) and return the train report of Requirement 11.7. Raises ValueError and
    writes nothing when no finite Gaussian remains (11.10)."""
    import time
    from pathlib import Path

    import gsplat
    import torch
    import torch.nn.functional as F
    from gsplat import rasterization
    from gsplat.strategy.ops import reset_opa
    from PIL import Image

    from pipeline.priors import camera_facing_normals, prior_seeds, read_priors, resized_intrinsics
    from pipeline.scene import read_scene
    from pipeline.splat_ply import write_splat

    # DefaultStrategy's own opacity reset is dead code in 1.5.3 (`step % every == 0 & step > 0`)
    # and _grow_gs is adapted from 1.5.3; another version must be re-checked first.
    assert gsplat.__version__ == GSPLAT_REQUIRED, f"gsplat {gsplat.__version__}, expected {GSPLAT_REQUIRED}"
    if not torch.cuda.is_available():
        raise RuntimeError("no CUDA device: the Trainer runs only on the Modal GPU")
    device = torch.device("cuda")
    torch.manual_seed(plan.seed)
    rng = np.random.default_rng(plan.seed)
    load_start = time.monotonic()

    scene_dir = Path(scene_dir)
    scene = read_scene(scene_dir)
    geometry = dict(prior_info or {"requested": plan.prior_mode, "used": "none"})
    used = geometry["used"]
    priors = {}
    if used in ("depth", "walls"):
        wants_normals = plan.normal_lambda > 0 or plan.depth_normal_lambda > 0
        path = scene_dir.parent / "geometry" / f"{used}.npz"
        priors = read_priors(path, len(scene.names), with_normals=wants_normals)
        if not priors:
            raise ValueError("the prior stage returned no usable frames for training")
    targets = {i: torch.from_numpy(p.depth).to(device, dtype=torch.float32) for i, p in priors.items()}
    prior_normals, prior_ks = {}, {}  # camera-facing unit normals and the PINHOLE matrix of each prior map
    for i, p in priors.items():
        if p.normal is None:
            continue
        k_prior = resized_intrinsics(np.asarray(scene.K[i], dtype=np.float64), tuple(scene.sizes[i]), p.depth.shape)
        prior_normals[i] = torch.from_numpy(camera_facing_normals(p.normal, k_prior)).to(device)
        prior_ks[i] = torch.from_numpy(k_prior.astype(np.float32)).to(device)
    ssim_of, ssim_name = _ssim_function(plan.fused_ssim, log)
    images = []
    for path, (w, h) in zip(scene.image_paths, scene.sizes.tolist(), strict=True):
        with Image.open(path) as im:
            rgb = np.asarray(im.convert("RGB"))
        if rgb.shape[:2] != (h, w):
            raise ValueError(f"{path.name} is {rgb.shape[1]}x{rgb.shape[0]}; its camera says {w}x{h}")
        images.append(torch.from_numpy(rgb.copy()).to(device))  # uint8 (H, W, 3)
    viewmats = torch.from_numpy(scene.world_to_cam.astype(np.float32)).to(device)  # (I, 4, 4)
    ks = torch.from_numpy(scene.K.astype(np.float32)).to(device)  # (I, 3, 3)

    # SfM init: preserve original points and use remaining capacity for calibrated depth seeds.
    xyz, rgb8 = scene.points_xyz, scene.points_rgb
    sfm_points = len(xyz)
    mcmc = plan.strategy == "mcmc"
    start_cap = plan.mcmc_cap if mcmc else plan.gaussian_cap
    if sfm_points > start_cap:
        sel = np.sort(rng.choice(sfm_points, size=start_cap, replace=False))
        xyz, rgb8 = xyz[sel], rgb8[sel]
    points, colors = prior_seeds(scene, priors, min(plan.prior_seed_cap, start_cap - len(xyz)), plan.extent)
    if len(points):
        xyz = np.concatenate((xyz, points))
        rgb8 = np.concatenate((rgb8, colors))
    means = torch.from_numpy(xyz.astype(np.float32)).to(device)
    n0 = len(means)
    dist = _mean_neighbour_distance(means, fallback=0.01 * plan.extent) * plan.init_scale_factor
    k = (plan.sh_degree + 1) ** 2 - 1
    colours = torch.from_numpy(rgb8.astype(np.float32) / 255.0).to(device)
    shn = torch.zeros((n0, k, 3), device=device)
    params = torch.nn.ParameterDict(
        {
            "means": torch.nn.Parameter(means),
            "scales": torch.nn.Parameter(torch.log(dist).unsqueeze(-1).repeat(1, 3)),
            "quats": torch.nn.Parameter(torch.rand((n0, 4)).to(device)),
            "opacities": torch.nn.Parameter(torch.logit(torch.full((n0,), plan.init_opacity, device=device))),
            "sh0": torch.nn.Parameter(((colours - 0.5) / SH_C0).unsqueeze(1)),
            "shN": torch.nn.Parameter(shn),
        }
    )
    lr0 = {name: plan.lrs[name] for name in ("scales", "quats", "opacities", "sh0", "shN")}
    lr0["means"] = position_lr(0, plan.steps, plan.lrs["means"], plan.extent, plan.lrs["means_final_share"])
    optimizers = {
        name: torch.optim.Adam([{"params": params[name], "lr": lr, "name": name}], eps=1e-15, betas=(0.9, 0.999))
        for name, lr in lr0.items()
    }
    # Per-image exposure: render' = A[:, :3] @ rgb + A[:, 3], identity at the start (omnisplat).
    exposure = torch.nn.Parameter(torch.eye(3, 4, device=device).repeat(len(images), 1, 1))
    exposure_optimizer = torch.optim.Adam([exposure], lr=plan.exposure_lr) if plan.exposure_lr > 0 else None
    held_out = set(holdout_views(len(images), plan.holdout_every))
    training = [i for i in range(len(images)) if i not in held_out]
    if mcmc:
        from gsplat.strategy import MCMCStrategy

        strategy = MCMCStrategy(
            cap_max=max(plan.mcmc_cap, n0),
            refine_start_iter=plan.densify_start,
            refine_stop_iter=plan.mcmc_refine_stop,
            refine_every=plan.densify_every,
            min_opacity=PRUNE_OPACITY,
        )
        strategy.check_sanity(params, optimizers)
        state = strategy.initialize_state()
    else:
        strategy = capped_default_strategy(
            prune_opa=PRUNE_OPACITY,
            refine_start_iter=plan.densify_start,
            refine_every=plan.densify_every,
            refine_stop_iter=plan.densify_end,
            reset_every=plan.reset_every,  # kept at 3000: _prune_gs drops oversized ones only after it
            absgrad=False,
            gaussian_cap=plan.gaussian_cap,
        )
        strategy.check_sanity(params, optimizers)
        state = strategy.initialize_state(scene_scale=plan.extent)
    load_seconds = time.monotonic() - load_start
    log(
        f"train: {len(images)} images, {sfm_points} SfM points, {n0} Gaussians, extent {plan.extent:.4g}, "
        f"strategy {plan.strategy}, near plane {plan.near_plane:.4g}"
    )

    reset_set = set() if mcmc else set(plan.reset_steps)
    applied: list[int] = []
    loss_log: list[list[float]] = []
    order: list[int] = []
    supervised_steps = 0
    normal_steps = {"normal": 0, "depth_normal": 0}
    prior_end = max(1, int(0.85 * plan.steps))

    def step_fn(s: int) -> None:
        nonlocal supervised_steps
        if not order:
            order.extend(np.asarray(training)[rng.permutation(len(training))].tolist())
        i = order.pop()
        prior = targets.get(i) if s < prior_end and plan.prior_weight > 0 else None
        pixels = images[i].float().unsqueeze(0) / 255.0  # (1, H, W, 3)
        h, w = pixels.shape[1:3]
        for group in optimizers["means"].param_groups:
            group["lr"] = position_lr(s, plan.steps, plan.lrs["means"], plan.extent, plan.lrs["means_final_share"])
        renders, alphas, info = rasterization(
            means=params["means"],
            quats=params["quats"],
            scales=torch.exp(params["scales"]),
            opacities=torch.sigmoid(params["opacities"]),
            colors=torch.cat([params["sh0"], params["shN"]], 1),  # (N, K+1, 3)
            viewmats=viewmats[i : i + 1],
            Ks=ks[i : i + 1],
            width=int(w),
            height=int(h),
            sh_degree=sh_degree_at(s, plan.sh_interval, plan.sh_degree),
            near_plane=plan.near_plane,
            render_mode="RGB+ED" if prior is not None else "RGB",
            packed=False,
            absgrad=False,
        )
        if not mcmc:
            strategy.step_pre_backward(params, optimizers, state, s, info)
        if prior is not None:
            renders, depth = renders[..., :3], renders[..., 3:]
        if exposure_optimizer is not None:
            renders = renders @ exposure[i, :, :3].T + exposure[i, :, 3]
        l1 = F.l1_loss(renders, pixels)
        ssim = ssim_of(renders.permute(0, 3, 1, 2), pixels.permute(0, 3, 1, 2))
        loss = plan.l1_weight * l1 + plan.ssim_weight * (1.0 - ssim)
        if prior is not None:
            weight = plan.prior_weight * (1 - s / prior_end)
            loss = loss + weight * _depth_loss(depth.permute(0, 3, 1, 2), alphas.permute(0, 3, 1, 2), prior)
            supervised_steps += 1
            normal = prior_normals.get(i)
            if normal is not None and (dn_weight := depth_normal_weight_at(s, plan)) > 0:
                term = _depth_normal_loss(
                    depth.permute(0, 3, 1, 2), alphas.permute(0, 3, 1, 2), prior, normal, prior_ks[i]
                )
                loss = loss + dn_weight * term
                normal_steps["depth_normal"] += 1
            if normal is not None and (n_weight := normal_weight_at(s, plan)) > 0:
                splat_normals = _gaussian_normals(params["quats"], params["scales"], params["means"], viewmats[i])
                rendered_normals, normal_alphas, _ = rasterization(  # a second pass, colours = normals
                    means=params["means"],
                    quats=params["quats"],
                    scales=torch.exp(params["scales"]),
                    opacities=torch.sigmoid(params["opacities"]),
                    colors=splat_normals,
                    viewmats=viewmats[i : i + 1],
                    Ks=ks[i : i + 1],
                    width=int(w),
                    height=int(h),
                    sh_degree=None,
                    near_plane=plan.near_plane,
                    packed=False,
                )
                term = _normal_loss(rendered_normals.permute(0, 3, 1, 2), normal_alphas.permute(0, 3, 1, 2), normal)
                loss = loss + n_weight * term
                normal_steps["normal"] += 1
        if mcmc:  # gsplat's mcmc preset regularisers: fewer, smaller, more decided splats
            loss = loss + plan.opacity_reg * torch.sigmoid(params["opacities"]).mean()
            loss = loss + plan.scale_reg * torch.exp(params["scales"]).mean()
        if plan.erank_lambda > 0 and s >= plan.erank_start:
            loss = loss + plan.erank_lambda * _erank_loss(params["scales"])
        loss.backward()
        for opt in (*optimizers.values(), *((exposure_optimizer,) if exposure_optimizer is not None else ())):
            opt.step()
            opt.zero_grad(set_to_none=True)
        if mcmc:
            means_lr = optimizers["means"].param_groups[0]["lr"]
            strategy.step_post_backward(params, optimizers, state, s, info, lr=mcmc_noise_lr(means_lr, plan.extent))
        else:
            strategy.step_post_backward(params, optimizers, state, s, info, packed=False)
        if s in reset_set:  # our own reset (11.3); gsplat's is dead code in 1.5.3
            reset_opa(params=params, optimizers=optimizers, state=state, value=plan.reset_opacity)
            applied.append(s)
        if s % LOG_EVERY == 0 or s == plan.steps - 1:
            value = float(loss.item())
            loss_log.append([s, value])
            log(f"step {s}: loss {value:.4f}, {len(params['means'])} Gaussians")

    torch.cuda.synchronize()
    t0 = time.monotonic()  # just before step 0; loading is outside the budget (11.4)
    reached, reason = drive_steps(plan.steps, plan.time_budget_s, time.monotonic, step_fn, t0=t0)
    torch.cuda.synchronize()
    log(f"train: stopped after {reached} steps ({reason})")

    average = exposure.detach()[training].mean(dim=0) if exposure_optimizer is not None else None
    holdout = _score_holdout(params, images, viewmats, ks, sorted(held_out), plan, average) if held_out else None
    if holdout:
        log(
            f"holdout: PSNR {holdout['psnr']:.2f} dB ({holdout['psnr_color_fit']:.2f} after colour fit), "
            f"SSIM {holdout['ssim']:.4f} over {holdout['views']} views"
        )

    write_start = time.monotonic()
    raw = {
        name: params[name].detach().cpu().numpy() for name in ("means", "scales", "quats", "opacities", "sh0", "shN")
    }
    if average is not None:  # saved in the colours of an average training frame (omnisplat)
        raw["sh0"], raw["shN"] = bake_color_transform(raw["sh0"], raw["shN"], average.cpu().numpy())
    g, dropped = finalize_gaussians(raw, plan.sh_degree)
    del raw
    write_splat(Path(out_ply), g)
    written = time.monotonic()
    return {
        "versions": {"gsplat": gsplat.__version__, "torch": torch.__version__, "cuda": torch.version.cuda},
        "gpu": torch.cuda.get_device_name(device),
        "steps": plan.steps,
        "reached_steps": reached,
        "stop_reason": reason,
        "time_budget_s": plan.time_budget_s,
        "densify_end": plan.densify_end,
        "reset_steps": applied,
        "planned_reset_steps": list(plan.reset_steps),
        "gaussians": len(g.positions),
        "dropped_nonfinite": dropped,
        "gaussian_cap": plan.gaussian_cap,
        "cap_reached_step": getattr(strategy, "cap_reached_step", None),
        "strategy": plan.strategy,
        "mcmc_cap": plan.mcmc_cap if mcmc else None,
        "near_plane": plan.near_plane,
        "sfm_points": sfm_points,
        "geometry": {
            **geometry,
            "prior_frames": len(targets),
            "seeds": len(points),
            "supervised_steps": supervised_steps,
        },
        "exposure_lr": plan.exposure_lr,
        "erank_lambda": plan.erank_lambda,
        "normals": {
            "normal_lambda": plan.normal_lambda,
            "depth_normal_lambda": plan.depth_normal_lambda,
            "prior_frames_with_normals": len(prior_normals),
            "normal_steps": normal_steps["normal"],
            "depth_normal_steps": normal_steps["depth_normal"],
        },
        "ssim": ssim_name,
        "holdout": holdout,
        "initial_gaussians": n0,
        "images": len(images),
        "sh_degree": plan.sh_degree,
        "extent": plan.extent,
        "loss_log": loss_log,
        "load_seconds": load_seconds,
        "write_seconds": written - write_start,
        "seconds": written - t0,  # from the start of the first step until the PLY is written
    }


def _score_holdout(params, images, viewmats, ks, held_out: list[int], plan: TrainPlan, average) -> dict:
    """Render each held-out image (through the average training exposure, as the saved splat
    looks) and score it: mean PSNR raw and after a least-squares colour fit, and mean SSIM."""
    import torch
    from gsplat import rasterization

    raw, fitted, ssims = [], [], []
    with torch.no_grad():
        for i in held_out:
            h, w = images[i].shape[:2]
            render, _, _ = rasterization(
                means=params["means"],
                quats=params["quats"],
                scales=torch.exp(params["scales"]),
                opacities=torch.sigmoid(params["opacities"]),
                colors=torch.cat([params["sh0"], params["shN"]], 1),
                viewmats=viewmats[i : i + 1],
                Ks=ks[i : i + 1],
                width=int(w),
                height=int(h),
                sh_degree=plan.sh_degree,
                near_plane=plan.near_plane,
                packed=False,
            )
            rgb = render[0, ..., :3]
            if average is not None:
                rgb = rgb @ average[:, :3].T + average[:, 3]
            rgb = rgb.clamp(0, 1)
            target = images[i].float() / 255.0
            ssims.append(float(_ssim(rgb.permute(2, 0, 1)[None], target.permute(2, 0, 1)[None])))
            a, b = rgb.cpu().numpy(), target.cpu().numpy()
            raw.append(psnr(a, b))
            fitted.append(psnr(color_fit(a, b), b))
    return {
        "views": len(held_out),
        "every": plan.holdout_every,
        "psnr": round(float(np.mean(raw)), 3),
        "psnr_color_fit": round(float(np.mean(fitted)), 3),
        "ssim": round(float(np.mean(ssims)), 4),
    }
