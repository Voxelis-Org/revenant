"""Settings of every step, as frozen dataclasses. Each field names where its value came from.

Requirements 4.10, 5.2, 11.1, 13.8 and the requirements' Default values table.
"earlier work" means values reported by earlier work, recorded in docs/reconstruction-notes.md.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass

GAUSSIAN_CAP = 3_000_000  # proposed, unmeasured; ~0.75 GB at SH 3 so an 8 GB Mac can clean it
PRIOR_MODES = ("none", "depth", "walls")


@dataclass(frozen=True)
class ProbeSettings:
    max_duration_s: float = 60.0  # reported by earlier work
    tool_timeout_s: float = 1200.0  # reported by earlier work
    # proposed (T20): shorter clips get capture advice (not a failure). The SceneDiff clips of 5-12 s
    # gave blurry, one-sided splats (2026-12-01); the clips that solved well ran 50-60 s.
    short_clip_s: float = 15.0


@dataclass(frozen=True)
class FrameSettings:
    frame_cap: int = 150  # reported by earlier work ("default"; 120 fast, 200 quality)
    # 15 (was 4, earlier work): a 9 s clip gave 37 frames and 21 solved (furnished room, measured
    # 2026-12-01); omnisplat spreads its frame budget over the clip (pipeline.plan_fps). Clips
    # over 10 s still hit frame_cap, so long captures are unchanged.
    windows_per_second: int = 15
    scoring_width: int = 320  # reported by earlier work
    max_saved_edge: int = 1600  # reported by earlier work
    min_selected: int = 20  # reported by earlier work (fewest placed frames)
    jpeg_quality: int = 95  # reported by earlier work (its frame JPEGs)
    tool_timeout_s: float = 1200.0  # reported by earlier work


@dataclass(frozen=True)
class CameraSettings:
    colmap_version: str = "4.2.1"  # tech.md
    camera_model: str = "OPENCV"  # reported by earlier work
    sequential_overlap: int = 25  # omnisplat "quality" (was 15): denser frames need a wider window
    tool_timeout_s: float = 1200.0  # reported by earlier work
    tie_points: int = 30  # reported by earlier work
    min_kept: int = 20  # reported by earlier work
    min_kept_share: float = 0.5  # user request
    min_good_frames: int = 60  # proposed: fewer solved frames add capture advice (not a failure)
    retry_kept_share: float = 0.8  # proposed: under this share kept, the incremental mapper is tried too
    pose_tolerance: float = 1e-6  # Requirement 8.4
    min_up_agreement: float = 0.8  # proposed confidence cutoff for estimating up from camera poses
    min_upward_degrees: float = 40.0  # capture advice threshold from Voxelis-Kiroween


@dataclass(frozen=True)
class TrainSettings:
    steps: int = 15_000  # reported by earlier work ("default" preset)
    gpu: str = "H100"  # reported by earlier work (6.6 min vs 18.7 min on A10)
    time_budget_s: float = 3300.0  # proposed, unmeasured (earlier work used 3300 / 3550)
    function_timeout_s: int = 3600  # proposed, unmeasured
    sh_degree: int = 3  # Requirement 11.5
    sh_interval: int = 1000  # reported by earlier work
    l1_weight: float = 0.8  # reported by earlier work (L1 + 0.2 SSIM)
    ssim_weight: float = 0.2  # reported by earlier work
    densify_start: int = 500  # reported by earlier work
    densify_every: int = 100  # reported by earlier work
    densify_end_max: int = 15_000  # reported by earlier work
    densify_end_share: float = 0.9  # reported by earlier work
    reset_every: int = 3000  # reported by earlier work
    reset_opacity: float = 0.01  # proposed, unmeasured (2 x prune opacity 0.005)
    gaussian_cap: int = GAUSSIAN_CAP  # proposed, unmeasured (see GAUSSIAN_CAP)
    lr_means: float = 1.6e-4  # reported by earlier work, times the scene extent
    lr_means_final_share: float = 0.01  # reported by earlier work
    lr_scales: float = 5e-3  # gsplat simple_trainer default, unmeasured here
    lr_quats: float = 1e-3  # gsplat simple_trainer default, unmeasured here
    lr_opacities: float = 5e-2  # gsplat simple_trainer default, unmeasured here
    lr_sh0: float = 2.5e-3  # gsplat simple_trainer default, unmeasured here
    lr_shn: float = 2.5e-3 / 20  # gsplat simple_trainer default, unmeasured here
    extent_outlier_factor: float = 5.0  # reported by earlier work
    extent_margin: float = 1.1  # reported by earlier work
    seed: int = 0  # proposed
    # "mcmc" (gsplat MCMCStrategy) or "default" (DefaultStrategy with opacity resets). The
    # default strategy left test2 with ~500k blurry Gaussians and long needle floaters
    # (measured 2026-11-20); the earlier work's site default is MCMC with these values, and
    # its test2 splats had no such floaters (omnisplat visits_test2, 2026-11-19).
    strategy: str = "mcmc"
    mcmc_cap: int = 1_000_000  # earlier work: 1M at 15k steps (same held-out score as 2M)
    opacity_reg: float = 0.01  # gsplat mcmc preset, used by earlier work
    scale_reg: float = 0.01  # gsplat mcmc preset, used by earlier work
    mcmc_init_opacity: float = 0.5  # gsplat mcmc preset (init_opa)
    mcmc_init_scale: float = 0.1  # gsplat mcmc preset (init_scale), times the neighbour distance
    mcmc_refine_stop_max: int = 25_000  # gsplat default; earlier work: min(25k, 0.9 x steps)
    # Near plane as a share of the median SfM point depth (earlier work's site default 0.03;
    # gsplat's fixed 0.01 lets splats sit right in front of a camera).
    near_plane_share: float = 0.03
    prior_mode: str = "none"  # learned priors are opt-in until validated on Revenant room captures
    prior_weight: float = 0.08  # proposed log-depth loss weight; fades before the final training phase
    # Starting points backprojected from calibrated depth (was 4096). Voxelis-Kiroween backprojects up
    # to 500k (a third of its splat budget); a third of the 1M MCMC cap here. SfM alone gave 3-5k
    # points on short clips (2026-12-01).
    prior_seed_cap: int = 300_000
    # Per-image exposure (a 3x4 colour transform per training image, identity at the start), as
    # omnisplat's SITE_TRAIN_OPTIONS and Voxelis-Kiroween [train] (both 0.001). Phone auto-exposure
    # otherwise turns into haze and colour blotches. The average transform is baked into the PLY.
    exposure_lr: float = 0.001
    # erank anti-needle term (omnisplat and Voxelis 0.01), from 7/30 of the run on.
    erank_lambda: float = 0.01
    # Every n-th image is kept out of training and scored at the end (PSNR raw and after a colour
    # fit, SSIM); 0 = off. For comparing settings only: a held-out image does not train the splat.
    holdout_every: int = 0
    # Normal losses on frames with depth priors (T10; Voxelis-Kiroween config.toml [train] values,
    # omnisplat gsplat_trainer.py code). Built 2026-12-01 and never run on a GPU, so off by
    # default: turn them on for the T10 A/B with --train-option normal_lambda=0.05 and
    # depth_normal_lambda=0.05, and make those the defaults once a run shows they help.
    # normal_lambda: the splats' rendered normals (each splat's shortest axis) against the prior's
    # normals, from normal_start_step on every normal_every steps (a second render pass).
    normal_lambda: float = 0.0
    normal_start_step: int = 3000
    normal_every: int = 4
    # depth_normal_lambda: the normals of the rendered depth against the prior's normals, from
    # 7/30 of the run on (Voxelis depth_normal_start_fraction), on every step with a prior.
    depth_normal_lambda: float = 0.0
    # fused-ssim's CUDA SSIM in the training loss (Voxelis, omnisplat). The training image does not
    # install fused-ssim yet: until it does, a run that asks for it logs that and uses the conv2d SSIM.
    fused_ssim: bool = False


@dataclass(frozen=True)
class DepthSettings:
    max_edge: int = 512  # Voxelis depth-prior resolution
    model_detail: int = 5  # proposed MoGe-2 token budget on the optional Modal stage
    min_points: int = 10  # Voxelis minimum SfM correspondences per frame
    max_fit_error: float = 0.15  # Voxelis median relative depth error cutoff
    budget_s: float = 420.0  # proposed limit for frame inference


@dataclass(frozen=True)
class WallSettings:
    min_patch_pixels: int = 900  # proposed minimum connected planar area at prior resolution
    normal_agreement: float = 0.97  # proposed neighbour and plane normal cosine threshold
    depth_edge: float = 0.05  # proposed relative depth jump that bounds a patch
    plane_residual: float = 0.05  # proposed 90th percentile maximum relative planar fit error
    scales: tuple[float, ...] = (0.92, 0.96, 1.0, 1.04, 1.08)  # proposed depth search around the plane
    max_change: float = 0.12  # proposed bound on the depth change of any updated pixel
    max_sources: int = 8  # proposed near views evaluated for each patch
    max_frame_gap: int = 24  # Voxelis temporal neighbourhood
    min_view_gap: int = 2  # Voxelis avoids adjacent picks for independent evidence
    min_samples: int = 64  # proposed paired samples required per source and candidate
    max_samples: int = 2048  # proposed cap on scored pixels per patch
    min_texture: float = 0.5  # proposed minimum high-pass standard deviation in luma levels
    min_score_gain: float = 0.02  # proposed NCC gain required in both source groups
    max_reprojection_error: float = 0.15  # Voxelis depth consistency for source views
    budget_s: float = 180.0  # proposed bounded CPU wall pass before training
    # Cross-frame stages, Voxelis-Kiroween walls as merged on 2026-12-01 (PR #22, `[walls]`)
    cross_frame: bool = True  # run pipeline/walls_crossframe.py after the patch search
    neighbour_window: int = 24  # Voxelis neighbour_window (picks)
    neighbour_frames: int = 12  # Voxelis neighbour_frames
    fuse_tolerance: float = 0.10  # Voxelis fuse_tolerance
    fuse_min_values: int = 3  # Voxelis fuse_min_values, the own depth included
    agree_tolerance: float = 0.03  # Voxelis agree_tolerance
    agree_min_frames: int = 2  # Voxelis agree_min_frames
    correction_tolerance: float = 0.03  # Voxelis correction_tolerance (|ln z|)
    despeckle_window: int = 5  # Voxelis despeckle_window
    despeckle_min_valid: int = 9  # Voxelis despeckle_min_valid
    despeckle_tolerance: float = 0.03  # Voxelis despeckle_tolerance
    tukey_constant: float = 4.685  # Voxelis tukey_constant
    tukey_iterations: int = 10  # Voxelis tukey_iterations
    plane_merge_degrees: float = 3.0  # Voxelis plane_merge_degrees
    plane_merge_offset: float = 0.015  # Voxelis plane_merge_offset (share of facet distance)
    plane_min_frames: int = 3  # Voxelis plane_min_frames
    plane_min_share: float = 0.01  # Voxelis plane_min_share
    plane_sample: int = 4096  # proposed cap on points per facet in the world-plane fits
    flatten_degrees: float = 10.0  # Voxelis flatten_degrees
    flatten_tolerance: float = 0.03  # Voxelis flatten_tolerance
    flatten_min_share: float = 0.90  # Voxelis flatten_min_share
    scale_min_points: int = 10  # Voxelis scale_min_points
    fallback_max_sparse_error: float = 0.10  # Voxelis fallback_max_sparse_error
    point_min_points: int = 10  # Voxelis point_min_points
    point_max_offset: float = 0.03  # Voxelis point_max_offset (signed median ln)


@dataclass(frozen=True)
class CleanSettings:
    opacity_cut: float = 0.005  # reported by earlier work (0.05 thinned a room)
    neighbours: int = 8  # reported by earlier work
    isolation_factor: float = 8.0  # reported by earlier work
    guard_min_count: int = 8  # reported by earlier work
    guard_share: float = 0.10  # reported by earlier work
    cell_edge_factor: float = 2.0  # proposed, unmeasured
    max_removed_share: float = 0.70  # reported by earlier work
    gaussian_cap: int = GAUSSIAN_CAP  # proposed, unmeasured (see GAUSSIAN_CAP)
    chunk: int = 262_144  # proposed, unmeasured
    memory_budget_bytes: int = 1_500_000_000  # proposed, unmeasured
    min_camera_views: int = 2  # frustum coverage threshold from Voxelis-Kiroween


@dataclass(frozen=True)
class CheckSettings:
    min_gaussians: int = 50_000  # proposed, unmeasured; reset after the first desk run
    rot_zero_norm: float = 1e-8  # proposed, unmeasured
    position_rel_tol: float = 1e-6  # Requirement 14.5
    gaussian_cap: int = GAUSSIAN_CAP  # proposed, unmeasured (see GAUSSIAN_CAP)
    chunk: int = 262_144  # proposed, unmeasured
    memory_budget_bytes: int = 1_500_000_000  # proposed, unmeasured


@dataclass(frozen=True)
class RegisterSettings:
    """Placing a newer commit in the older one's frame (build order step 2)."""

    within_overlap: int = 10  # proposed, unmeasured: pairs inside one commit (pipeline uses 15)
    cross_per_side: int = 50  # proposed, unmeasured: images per commit in the cross pairs (50 x 50)
    min_images_each: int = 20  # same floor as CameraSettings.min_kept
    min_newer_share: float = 0.3  # proposed, unmeasured: share of the newer commit's images placed
    min_inlier_share: float = 0.6  # proposed, unmeasured: cameras that must agree with the joint solve
    outlier_share: float = 0.05  # proposed, unmeasured: a camera further off than this share is an outlier
    max_rms_share: float = 0.02  # proposed, unmeasured: camera-centre RMS over the older extent
    tool_timeout_s: float = 1800.0  # proposed, unmeasured
    # global_mapper bent the joint test2-a + test2-b solve (camera-path fit error 112 % of the
    # scene, measured 2026-11-20 on Modal); the incremental mapper is tried first for the joint solve.
    joint_mapper: str = "mapper"


@dataclass(frozen=True)
class DiffSettings:
    """Change detection between two commits in one frame (build order step 3). Values are the
    earlier work's (omnisplat view_changes.ViewSettings, 2026-11-18, judged on its desk pair and
    on test2), not tuned here, unless a comment says otherwise."""

    max_views: int = 150  # cameras used per commit, spread over the video
    max_edge: int = 640  # longest edge of the depth renders, pixels
    min_alpha: float = 0.6  # pixels the render barely covers give no evidence
    min_opacity: float = 0.15  # fainter Gaussians are not judged and stay out of the clean renders
    real_margin: float = 0.02  # within this relative depth of its own render: on its surface
    min_real_views: int = 2  # ... in this many of its own views: a real part, not a floater
    # 0.03 (earlier work, whose training had monocular depth priors for plain surfaces) marked the
    # white face-wash box and the roll-ons on test2 as changed; our splats have no depth priors
    # (measured 2026-11-21, run 20261121-083315-a0a434 vs the placed test2-b).
    gone_margin: float = 0.05  # the other render lies this much (relative) beyond it: seen past
    loose_margin: float = 0.03  # the weaker test that brings a kept group's neighbours along (earlier work: 0.01)
    min_gone_views: int = 3
    gone_share: float = 0.7  # of the other views that judged it
    min_other_views: int = 2  # fewer judging views: the other video never filmed it
    cluster_voxels: int = 400  # grouping grid: cells along the box's longest side
    join_cells: int = 2  # changed cells this many cells apart (either way) are one group
    min_cluster: int = 1000  # gone Gaussians in a group for it to count (a desk bottle: ~1,600)
    # T15 (2026-12-01; proposed, unmeasured): a group under min_cluster still counts when it holds
    # at least min_cluster_floor changed Gaussians AND its 2-98 % box's diagonal is at least
    # min_region_share of the diff box's diagonal, so a bag or a backpack counts and a dense
    # speck does not. 0 = off (only min_cluster, the behaviour before). Tune from diff.json
    # `candidates` (largest_groups with largest_group_extents); the plan proposes 150 and 0.005.
    min_cluster_floor: int = 0
    min_region_share: float = 0.005
    join_share: float = 0.02  # a group of min_cluster / 4 this close (share of the box) joins a kept one
    max_thinness: float = 0.15  # second extent under this share of the longest: a sliver, dropped
    box_quantile: float = 0.02  # the box: 2-98 % of both commits' SfM points ...
    box_pad: float = 0.1  # proposed: ... grown by this share of its longest side (earlier work: 5 %)
    # proposed: ... and clipped to the cameras' box grown by this many median point-to-camera
    # distances (0 = off), so far points seen through windows do not stretch it (2026-12-01).
    box_camera_reach: float = 2.0
    # Floaters left out of what is shown (proposed, unmeasured): not on its own surface and in
    # front of its own floater-free surface by this margin, in this many and this share of views.
    floater_margin: float = 0.08
    floater_min_views: int = 3
    floater_share: float = 0.7
    # Fine alignment: trimmed ICP of solid Gaussian centres, radius from 1.5 % to 0.1 % of the box.
    icp_start: float = 0.015
    icp_end: float = 0.001
    icp_iterations: int = 30
    icp_keep: float = 0.7
    icp_min_opacity: float = 0.7
    icp_max_points: int = 150_000
    min_same_share: float = 0.5  # proposed: judged older surface that must look the same for a diff
    # proposed: a fine alignment that moves the newer splat further than this share of the box, or
    # turns it more, marks the diff alignment_uncertain (furnished room 2026-12-01: 0.72 units in a
    # 6-unit room, 3.0 degrees, and no change found).
    max_fine_shift: float = 0.03
    max_fine_turn_deg: float = 2.0
    tint: float = 0.7  # share of the tint colour in added (green), removed (red) and appearance (amber) parts
    # Colour evidence (T16, 2026-12-01; proposed, unmeasured). A newer Gaussian the depth test
    # calls the same is "changed appearance" when the two commits' floater-free renders, from the
    # same camera (both videos' cameras), differ in colour where it lies on both surfaces: a
    # curtain or poster swapped. Each view's colours are first matched by a per-channel gain
    # (exposure and white balance), then compared as a CIE76 Lab distance with lightness weighted
    # by colour_luma_weight, after a box blur of colour_blur pixels (small misalignments of texture).
    colour_check: bool = True  # proposed: False skips the extra renders (geometry-only diff, as before)
    colour_margin: float = 20.0  # proposed: Lab distance over which a view calls the colour different
    colour_luma_weight: float = 0.5  # proposed: lightness counts half (shading differs between trainings)
    colour_depth_margin: float = 0.03  # proposed: relative depth to both rendered surfaces for a view to compare
    min_colour_views: int = 3  # proposed: views that call it different, at least ...
    colour_share: float = 0.7  # proposed: ... and this share of the views that compared it (like gone_share)
    colour_blur: int = 2  # proposed: box blur radius, pixels of the max_edge renders
    colour_min_pixels: int = 50  # proposed: fewer compared pixels in a view: no gain match, the view is skipped
    # Photo check (proposed, 2026-12-01): a removed or added region whose own splat does not look
    # like its own video frames (Lab distance over photo_margin, gain matched per frame) in more
    # than photo_max_mismatch of at least photo_min_views views is haze or a smear, not a change.
    # Off: measured 2026-12-01, 0 % mismatch for every region, haze included (a splat matches its
    # own training views).
    photo_check: bool = False
    photo_margin: float = 20.0
    photo_max_mismatch: float = 0.5
    photo_min_views: int = 3
    photo_min_points: int = 20


@dataclass(frozen=True)
class Settings:
    probe: ProbeSettings = ProbeSettings()
    frames: FrameSettings = FrameSettings()
    cameras: CameraSettings = CameraSettings()
    train: TrainSettings = TrainSettings()
    clean: CleanSettings = CleanSettings()
    check: CheckSettings = CheckSettings()
    register: RegisterSettings = RegisterSettings()
    diff: DiffSettings = DiffSettings()


def settings_dict(obj: object) -> dict:
    """A settings dataclass as a plain dict, for reports."""
    if not dataclasses.is_dataclass(obj) or isinstance(obj, type):
        raise TypeError(f"expected a settings dataclass instance, got {type(obj).__name__}")
    return dataclasses.asdict(obj)


# `revenant commit --preset` (T11, 2026-12-01; proposed, unmeasured until the T12 runs). Frame cap
# 120 / 150 / 200 (earlier work's frame presets), training steps 7k / 15k / 30k (omnisplat and
# Voxelis presets) and the MCMC splat cap 1M / 1M / 2M (earlier work: 1M at 15k steps scored as 2M).
# "default" is exactly the dataclass defaults. Explicit --train-option values win over a preset.
PRESETS: dict[str, dict[str, dict]] = {
    "fast": {"frames": {"frame_cap": 120}, "train": {"steps": 7_000, "mcmc_cap": 1_000_000}},
    "default": {"frames": {"frame_cap": 150}, "train": {"steps": 15_000, "mcmc_cap": 1_000_000}},
    "quality": {"frames": {"frame_cap": 200}, "train": {"steps": 30_000, "mcmc_cap": 2_000_000}},
}
DEFAULT_PRESET = "default"


def preset_settings(
    preset: str = DEFAULT_PRESET, *, prior_mode: str = "none", train_options: dict | None = None
) -> Settings:
    """The Settings of a commit: the preset's frame and training values, then `prior_mode` and the
    explicit `train_options` (parse_train_options) on top. Unknown presets raise ValueError."""
    if preset not in PRESETS:
        raise ValueError(f"unknown preset {preset!r}; expected one of {', '.join(PRESETS)}")
    values = PRESETS[preset]
    train = {**values["train"], **(train_options or {}), "prior_mode": prior_mode}
    return Settings(frames=FrameSettings(**values["frames"]), train=TrainSettings(**train))


def parse_train_options(pairs: list[str] | tuple[str, ...]) -> dict:
    """`KEY=VALUE` strings -> TrainSettings overrides, each value converted to the field's type.
    For comparing training settings (`revenant commit --train-option exposure_lr=0`). Unknown keys,
    `prior_mode` (use --priors), repeats and unconvertible values raise ValueError."""
    fields = {f.name: f for f in dataclasses.fields(TrainSettings)}
    out: dict = {}
    for pair in pairs:
        key, sep, text = pair.partition("=")
        key = key.strip()
        if not sep or key not in fields or key == "prior_mode":
            raise ValueError(f"unknown train option {pair!r}; expected KEY=VALUE with a TrainSettings field")
        if key in out:
            raise ValueError(f"train option {key!r} is given twice")
        default = getattr(TrainSettings, key)
        if isinstance(default, bool):  # bool("false") is True: spell the values out
            word = text.strip().lower()
            if word not in ("true", "false", "1", "0"):
                raise ValueError(f"train option {key}: {text!r} is not true or false")
            out[key] = word in ("true", "1")
            continue
        try:
            out[key] = type(default)(text.strip())
        except ValueError as exc:
            raise ValueError(f"train option {key}: {text!r} is not a {type(default).__name__}") from exc
    return out
