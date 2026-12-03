# Reconstruction notes

This guide describes the current pipeline and preserves observations from the earlier work
that informed it. `pipeline/settings.py` is the source for defaults. The development log names
the runs used for measured results. [Settings](../pipeline/settings.py) · [Development log](devlog.md)

The December 1 quality plan changed frame sampling, camera matching and training. The Modal
runs below record camera coverage and held-out scores. The wider preset matrix still needs
quality comparisons. [Quality plan](tasks.md)

## Versions that worked together

| Part | Version | Note |
|---|---|---|
| COLMAP | 4.2.1, CPU build | Built from source in the Modal cameras image (pinned tag and commit, no `-march=native`, checked at build time; the conda-forge build failed its version check on some workers, 2026-12-01); install the same version for local mode |
| gsplat | 1.5.3, built from the hash-checked PyPI sdist | the prebuilt wheel compiles CUDA at first import |
| torch | 2.6.0 + cu124 on `nvidia/cuda:12.4.1-devel` | CUDA archs 8.0, 8.6, 8.9, 9.0 |
| numpy / Pillow / scipy | 2.2.6 / 12.3.0 / 1.15.3 | CPU processing and checks |

Modal's added Python is built with clang; set `CC=gcc CXX=g++` (and `LDSHARED`) for CUDA
extension builds, and install `wheel` explicitly for `--no-build-isolation` builds.

The default `revenant commit` runs frame selection, camera solving, training, cleanup, and
validation on Modal. The local CLI checks the spend gate before cloud work and downloads the
scene, reports, and splats to `outputs/<commit>/`. `--until cameras` stops after the scene is
ready. Run the same video and name again to reuse that scene and continue to training.
In an initialized project, or with `--local`, every step runs on the workstation: FFmpeg and
COLMAP 4.2.1 on the CPU, and training, depth priors, and diff renders on a CUDA GPU with the same
settings as Modal. [Local GPU mode](local.md)

## Presets (2026-12-01, tested on CPU, not yet measured)

`revenant commit --preset fast|default|quality` sets three values together. Explicit
`--train-option KEY=VALUE` values win, and `report.json` records `preset` and `train_options`.
The continue command printed before paid training keeps both.

| Preset | Frame cap | Training steps | MCMC splat cap |
|---|---|---|---|
| `fast` | 120 | 7,000 | 1M |
| `default` | 150 | 15,000 | 1M |
| `quality` | 200 | 30,000 | 2M |

If a commit name already holds frames and cameras chosen with another frame cap, they are reused
and the CLI says so; use a new `--name` to select frames again.

## Frames

- The CLI uses a cap of 150 selected frames (the preset's), at most 15 selection windows per
  second (was 4: a 9 s clip gave 37 frames, now about 135; clips over 10 s still reach the cap),
  a saved long edge of 1600 px, and clips up to 60 s. Clips under 15 s get capture advice in the
  report and the CLI (T20, proposed: the 5-12 s SceneDiff clips gave blurry, one-sided splats).
- Score each upright greyscale frame at 320 px using Laplacian variance. Pick the sharpest
  frame in each window, with ties going to the earlier frame. The second decode saves the picks.
- Match on histogram-equalised grey copies; train on the original colours.

Earlier experiments used motion-based spacing, still-end trimming, and masks for camera-fixed
overlays. The current frame picker uses fixed windows. [Frame selection](../pipeline/frame_select.py)

## Cameras (COLMAP)

- `feature_extractor` uses one shared `OPENCV` camera and CPU SIFT.
- Match adjacent frames first, then run a quadratic matching pass with overlap 10 to connect
  frames farther apart. Both passes share the same match database.
- Calibrate a copy of that database before running `global_mapper`. On a viable OPENCV solve,
  seed a fresh copy with the first model's bundle-adjusted focal lengths and solve again. The
  second model must place enough frames and retain at least as many connected frames as the first.
  `cameras.json` records the seed, connected counts and decision under `focal_second_pass`.
- Fall back to the incremental `mapper` when calibration or global mapping fails. A global
  solve that fails the solve check or would keep under 80% of the frames also tries `mapper`.
  The preferred solve and both connected counts are recorded under `retry`.

The new matching and focal-length passes follow [Voxelis-Kiroween's camera update](https://github.com/Voxelis-Org/Voxelis-Kiroween/commit/c9ad8d80f74fb4c2b8efb862aa640dfa3c11ba5f).
Revenant has exercised the integration on synthetic CPU fixtures. Use a new commit name to
evaluate it on footage, since completed camera solves are reused when resuming a commit.
- COLMAP can split a capture into several models: keep the one with the most images.
- Fail with capture advice when fewer than 20 frames, or under 50 %, are placed. Under 60
  solved frames the commit goes on with capture advice (film longer or slower).
- `image_undistorter --output_type COLMAP` writes `sparse/*.bin`; move them to `sparse/0/`.
- Per-tool timeout about 20 min; a 450-frame room took about 5 min to map, matching dominates.
- The camera report estimates up from the solved cameras' picture-up axes. If they agree and
  the highest sampled ray is below 40° above that inferred horizon, the CLI and commit page
  suggest filming an overlapping pass with the phone angled up. This estimate uses camera poses
  alone and cannot establish whether a particular surface is visible.

## Solve check (loose stretches)

The global mapper places stretches that share almost no points with the rest (fast turns
between them). Trained together, the splat gets a second, floating copy of what that stretch
filmed. Revenant connects images sharing at least 30 points, keeps the largest connected group,
and filters the model and point tracks before undistortion. The group must hold at least 20
images and half the selected frames. COLMAP results can differ between runs.

## Scene scale and strays

A few cameras can land thousands of units away. Compute the scene extent from cameras within
5x the median distance of the median centre, plus 10 %. It scales learning rates and
densification thresholds.

## Training (gsplat)

- The default trainer starts from Structure from Motion (SfM) points and uses gsplat's MCMC
  strategy with up to 1 million Gaussians and 15,000 steps. RGB supervision combines `0.8 × L1`
  and `0.2 × (1 − SSIM)`. Adam updates the parameters and the position learning rate decays
  to 1% of its initial value.
- Voxelis-style per-image exposure correction uses a 3x4 colour transform before clamping the
  training render, learns at 0.001 and bakes the average into the PLY. The effective-rank penalty
  for needle-shaped Gaussians uses log-space weights and starts at 7/30 of the run with weight 0.01.
- `holdout_every N` (`--train-option holdout_every=8`) keeps every N-th image out of training
  and scores it at the end: PSNR raw and after a colour fit, and SSIM, in `train.json`. Off by
  default, since a held-out image does not train the splat.
  To compare two runs' scores, check first that both used the same capture, camera solve and
  held-out images with `scripts/benchmark.py` ([benchmark notes](benchmark.md)).
- Normal losses on frames with depth priors are **off by default** pending a quality comparison.
  They compare the splats' rendered
  normals (each splat's shortest axis, a second render pass) against the prior normals,
  `normal_lambda` 0.05 from step 3000 every 4 steps; and the rendered depth's normals against the
  prior normals, `depth_normal_lambda` 0.05 from 7/30 of the run. Prior normals are turned to face
  the camera before comparing. Turn them on with `--train-option normal_lambda=0.05
  --train-option depth_normal_lambda=0.05`; the train report's `normals` records the steps used.
  `fused_ssim=true` asks for fused-ssim's CUDA SSIM, which the training image does not install
  yet (the run logs that and keeps the conv2d SSIM; `ssim` in the train report).
- In the earlier Modal `normal-smoke/20261201-060015-94d75d` branch experiment on Bedroom A before, an H100 finished
  80 steps, including 15 rendered-normal steps and 47 depth-normal steps. This run started
  the rendered-normal loss at step zero to exercise it early. Fused SSIM fell back to conv2d.
  Cleanup and the splat checker passed. The integrated implementation has CPU test coverage.
  [Run notes](devlog.md)
- The alternate `DefaultStrategy` path applies its own opacity resets due to an upstream
  gsplat 1.5.3 bug. The options are in `TrainSettings`.
- The trainer writes its result when the step count or its time budget is reached. The
  report includes the stop reason and the number of completed steps.
- Drop non-finite Gaussians when writing; normalise quaternions.

## Optional geometry priors

Use `revenant commit … --priors depth` to estimate depth with MoGe-2 ViT-B Normal, on Modal or
on the local GPU after the [optional install](local.md#optional-depth-and-wall-priors).
When the priors cannot load or fit, training uses SfM points and the train report records a warning.
Each frame is calibrated to the COLMAP points that frame observed. The fit compares inverse
depths robustly and keeps only frames with enough agreeing points. Missing pixels stay missing.
The model source and weights are pinned, and the image verifies the checkpoint hash at build time.
[MoGe API and model](https://github.com/microsoft/MoGe/blob/74fbce054ebed49800de42d0ad0e83495065719a/README.md)

`--priors walls` adds a CPU pass for walls and other broad, flat surfaces. It finds connected
planar patches without crossing depth or normal discontinuities, fits inverse depth along the
camera rays, then tests nearby plane depths by projecting them into other frames. It compares the
same visible pixels at the old and proposed depth. The proposal needs to improve agreement on
high-pass image detail in two independent groups of views. Accepted patches preserve their
original pixel coverage and move within a bounded depth range. This opt-in mode then runs the
cross-frame stages from Voxelis's earlier walls branch (`pipeline/walls_crossframe.py`). The frames with an accepted patch
count as trusted. Each trusted frame is fused with its trusted neighbours (median of ln z within
10 %). Planes seen in at least three frames become world planes. Every frame is corrected toward the
depth its trusted neighbours agree on, which also fills holes. Planar regions that lie within 3 % of
a world plane are flattened onto it, and lone spikes are despeckled. A frame whose result sits more
than 3 % nearer or farther than its own camera-solve points keeps its plain depth prior. If the wall
pass changes no frame, training uses the fitted depth. If no fitted depth is available, a commit uses SfM.

Training seeds up to 300,000 coloured Gaussians (was 4,096) from the accepted depth and fades out a
robust rendered-depth loss during training. The train report shows the requested and applied
method, fitted frames, accepted wall patches, seed Gaussians and supervised steps. Standard mode
uses the original SfM path. For a diff, the newer capture is trained in the older coordinate frame
using the geometry mode that the older commit actually used. If it cannot reach that mode, the diff
reports the reason and keeps both commits available. [Registration and diff](registration-and-diff.md)

The design draws on Voxelis-Kiroween's depth priors, back-projected seeds and multi-view walls
branch. Revenant uses its own COLMAP scenes, a local planar search with held-out view checks,
and geometry provenance for comparisons. The latest Voxelis wall changes use facet-only corrections
and limit the warp to the score windows. Revenant likewise works on patches and bounds the sampled
pixels and source views. [Voxelis depth priors](https://github.com/Voxelis-Org/Voxelis-Kiroween/commit/f8872f1c669e5c222d4b34e2864535a5b82b9e56) · [Voxelis walls branch](https://github.com/Voxelis-Org/Voxelis-Kiroween/commit/fd1cd07064c93b6466d792dc940297dee3ce21f2)

The paid November 29 smoke run `walls-validation/20261129-140926-a0fa11` fitted all 133 frames
from the saved desk solve. It accepted 91 planar patches across 53 frames and used depth in 68 of
80 training steps. This exercised the training integration on one existing solve.
[Run evidence](kiroween-submission.md#desk-run-results) · [Development log](devlog.md)

## December 1 held-out measurements

The T5 baselines ran on H100 with 15,000 steps, a 1M Gaussian cap, SfM initialization, exposure
and erank disabled, and every eighth solved image held out. Each score covers 18 views.

| Capture | Run ID (UTC) | Raw PSNR | Colour-fitted PSNR | SSIM |
|---|---|---:|---:|---:|
| Bedroom A before | `20261130-211304-733bad` | 32.333 dB | 32.497 dB | 0.9445 |
| Bedroom A after | `20261201-060015-3328f3` | 33.693 dB | 34.122 dB | 0.9576 |
| ReScan lounge before | `20261201-060015-acb03f` | 25.722 dB | 26.380 dB | 0.8576 |
| ReScan lounge after | `20261201-060015-e79615` | 26.624 dB | 27.104 dB | 0.8705 |

The T12 reruns reused the Bedroom A before baseline's exact camera model and held-out frames.
The first comparison used independently solved cameras, which also changed the held-out frames.

| Bedroom A before recipe | Run ID (UTC) | Raw PSNR | Colour-fitted PSNR | SSIM |
|---|---|---:|---:|---:|
| Baseline | `20261130-211304-733bad` | 32.333 dB | 32.497 dB | 0.9445 |
| Exposure only | `20261201-061117-158fc8` | 28.921 dB | 32.228 dB | 0.9410 |
| Erank only | `20261201-061117-8a4590` | 32.044 dB | 32.186 dB | 0.9439 |
| Exposure and erank | `20261201-060334-08b584` | 28.343 dB | 31.773 dB | 0.9385 |
| Exposure, erank and depth | `20261201-060334-b7eeb1` | 28.060 dB | 32.328 dB | 0.9411 |

All four variants missed the 2 dB improvement target. Exposure alone accounted for the larger
raw PSNR drop. The held-out sheet for frame `000097` shows visible blotches on the curtains and
wall with exposure and erank enabled. Adding fitted depth made the curtain closer to the video
frame and recovered 0.555 dB of colour-fitted PSNR relative to exposure and erank alone. MoGe-2
contributed 279,732 seeds to that arm. The 12 baseline check sheets are under
`outputs/modal-validation-20261201/baseline-views/`. [Run notes](devlog.md)

## Other Voxelis improvements reviewed

| Voxelis change | What it would change in Revenant |
| --- | --- |
| Shared `RADIAL` camera model and deadline-aware COLMAP | Useful candidates for a paired solve benchmark. Changing the lens model can move the camera solution and affect comparison quality. |
| Fused SSIM and capped training resolution | Candidate speed and memory improvements for full training jobs. They require timing the build and training and checking the rendered geometry using the same footage. |
| Skip the faint-opacity cutoff | Voxelis documented a faint white wall lost in run `20261125-182019-fb2b4a`. Revenant has a cell-based opacity guard and needs its own test before changing the cut. |
| SOG compression and a recorded-camera tour | Relevant to larger web previews and rechecking evidence from known camera angles. The bundled demo uses its reviewed `.splat` export. |

Sources are the Voxelis camera model, lens settings, cleanup fix and viewer branches. [Camera solve](https://github.com/Voxelis-Org/Voxelis-Kiroween/commit/23b6e13c942fefbfa009be8f799a4bfcd3ce3d0f) · [Training configuration](https://github.com/Voxelis-Org/Voxelis-Kiroween/blob/64b097070e705437599b8c6ca01462c8eba90882/config.toml) · [Faint wall fix](https://github.com/Voxelis-Org/Voxelis-Kiroween/commit/5303849f56ffd83ce57c53e600b14e48a03b78f8) · [Camera tour](https://github.com/Voxelis-Org/Voxelis-Kiroween/commit/6281296e446092b698bfcf91ac314d112d402ae8)

## PLY layout

Binary little-endian float32: `x y z nx ny nz f_dc_0..2 f_rest_0..44 opacity scale_0..2 rot_0..3`.
Opacity is a logit, scales are logs, `rot` is (w, x, y, z). `f_rest` is channel-major (15 red,
then green, then blue). Extra columns go after `rot_3`; viewers ignore them.

## Cleanup

Opacity cut 0.005 (0.05 visibly thinned a room: many faint splats make up its surfaces).
Keep faint splats where at least 8 stack in a cell and would take > 10 % of what it paints.
Isolation: mean distance to 8 neighbours over 8x the median of theirs. Refuse a cleanup that
removes over 70 %. Never crop by a global distance: it deletes real distant background.

After those rules, keep only centres in at least two training cameras' image bounds. Check
each camera's own PINHOLE intrinsics and pose in batches. Each splat uses its own training scene,
including a splat trained after joint registration. The clean report records removals under
`outside_capture`. The diff still uses rendered depth to distinguish actual scene changes from
unfilmed areas.

Voxelis-Kiroween's two-camera cleanup and upward capture feedback inspired these additions.
Revenant implements them through its existing cameras and reports. [Two-camera cleanup](https://github.com/Voxelis-Org/Voxelis-Kiroween/commit/abc65cbdaca87814e0389475fca508ed62c80bc4) · [Upward capture feedback](https://github.com/Voxelis-Org/Voxelis-Kiroween/commit/a757d8990b0009e0bd236b91216a9bbdeb5321e5)

## Observations that informed registration and diff

The settings below describe earlier experiments. See the current thresholds and comparison
steps in the [registration and diff guide](registration-and-diff.md).

- Register a new commit by one joint COLMAP run (base images + new frames, one camera per
  folder), then a similarity onto the base: RANSAC over three-camera Umeyama fits, inliers
  within 3 % of the camera spread, refit. A plain least-squares fit was dragged by a block
  of base cameras placed differently by the two solves.
- Levels: good (error <= 1 %, angle <= 2°, >= 90 % agree), fair (3 %, 5°, 80 %), else poor.
  Fail when under half the new frames, or under 8 (and 30 %) base images, are placed.
- Voxel comparison of two splat surfaces gave many false alarms on shiny and plain surfaces.
  Per-Gaussian judging from rendered views worked better: ICP fine alignment, drop floaters
  (on the own surface in < 2 views), "gone" when the other capture's render lies > 3 % beyond
  it in >= 3 views and 70 % of judging views, group in 3D, ignore groups under 1000. The
  current diff keeps that group size and adds an optional physical floor and colour evidence
  (registration-and-diff.md).
- Small things (2 cm on a page) sat inside the depth noise and were missed.
- SIFT matches poorly across big lighting changes (day vs night).
