# Reconstruction notes: settings and failure cases to design for

Input for the pipeline spec. These come from an earlier, separate attempt at the same
problem. **None of the numbers below were measured in this repo**; treat them as starting
values to confirm on our own runs, and say "reported by earlier work" if you quote them.

## Versions that worked together

| Part | Version | Note |
|---|---|---|
| COLMAP | 4.2.1, CPU build (GUI, OpenGL, ONNX, CGAL off) | 3.9.1's incremental mapper timed out on a drone clip; 4.2.1's global mapper did not |
| gsplat | 1.5.3, built from the hash-checked PyPI sdist | the prebuilt wheel compiles CUDA at first import |
| torch | 2.6.0 + cu124 on `nvidia/cuda:12.4.1-devel` | CUDA archs 8.0, 8.6, 8.9, 9.0 |
| numpy / Pillow / scipy | 2.2.6 / 12.x / 1.15.3 | |

Modal's added Python is built with clang; set `CC=gcc CXX=g++` (and `LDSHARED`) for CUDA
extension builds, and install `wheel` explicitly for `--no-build-isolation` builds.

## Frames

- Cap the frame budget: 120 (fast), 150 (default), 200 (quality); long edge 1600 px; at most
  4 frames per second of video; clips up to 60 s.
- Score at 320 px wide. Trim still stretches of 2 s or more at both ends (mean change
  under 1.0 on 0-255). Drop frames under 0.6x the median sharpness of their 1 s neighbourhood.
- Pick by equal amounts of image change, the sharpest frame of each stretch, so pans get
  more frames than pauses.
- Mask pixels whose variation stays under 0.2x the median while the scene moves, only if
  connected to the frame border and covering 0.2 % to 25 % of the frame (drone nose,
  propeller, overlays). COLMAP masks are black = ignore, named `<image>.png`.
- Match on histogram-equalised grey copies; train on the original colours.

## Cameras (COLMAP)

- `feature_extractor` with one shared camera (`ImageReader.single_camera 1`), model OPENCV
  (OPENCV_FISHEYE for fisheye), `FeatureExtraction.use_gpu 0` (4.x option names).
- `sequential_matcher`, overlap 15 (25 for quality). Exhaustive matching of 200 frames did
  not finish in 20 min on 8 CPUs.
- `view_graph_calibrator` before `global_mapper`: without EXIF focal priors the global mapper
  stops with "empty pose graph". If it fails for a reason other than a timeout, retry with
  the incremental `mapper`.
- COLMAP can split a capture into several models: keep the one with the most images.
- Fail with capture advice when fewer than 20 frames, or under 50 %, are placed.
- `image_undistorter --output_type COLMAP` writes `sparse/*.bin`; move them to `sparse/0/`.
- Per-tool timeout about 20 min; a 450-frame room took about 5 min to map, matching dominates.
- The camera report estimates up from the solved cameras' picture-up axes. If they agree and
  the highest sampled ray is below 40° above that inferred horizon, the CLI and commit page
  suggest filming an overlapping pass with the phone angled up. This estimate uses camera poses
  alone and cannot establish whether a particular surface is visible.

## Solve check (loose stretches)

The global mapper places stretches that share almost no points with the rest (fast turns
between them). Trained together, the splat gets a second, floating copy of what that stretch
filmed. Fix: tie images sharing at least 30 points, keep the largest group plus side groups
that share at least 20 % of their points with it, delete the rest from `images.bin`, the
tracks in `points3D.bin`, and the image and mask files. COLMAP results differ run to run.

## Scene scale and strays

A few cameras can land thousands of units away. Compute the scene extent from cameras within
5x the median distance of the median centre, plus 10 %. It scales learning rates and
densification thresholds.

## Training (gsplat)

- SfM point init, L1 + 0.2 SSIM, Adam, position LR 1.6e-4 x extent decaying to 1 %, SH degree
  up by one every 1000 steps to 3. Densify from step 500 to min(15k, 90 % of the run), every 100.
- gsplat 1.5.3's `DefaultStrategy` never runs its opacity reset (`step % n == 0 & step > 0`
  is a chained comparison that is always false): apply the reset yourself every 3000 steps,
  or use the MCMC strategy with a fixed splat budget (1M up to 15k steps).
- Per-image exposure correction (3x4 colour transform, LR 1e-3) helps phone auto-exposure;
  save the splat with uncorrected colours.
- Stop and save before the function timeout; a 30k run once hit the limit and saved nothing.
- Drop non-finite Gaussians when writing; normalise quaternions.

## Optional geometry priors

Use `revenant commit … --priors depth` to estimate depth on Modal with MoGe-2 ViT-B Normal.
Each frame is calibrated to the COLMAP points that frame observed. The fit compares inverse
depths robustly and keeps only frames with enough agreeing points. Missing pixels stay missing.
The model source and weights are pinned, and the image verifies the checkpoint hash at build time.
[MoGe API and model](https://github.com/microsoft/MoGe/blob/74fbce054ebed49800de42d0ad0e83495065719a/README.md)

`--priors walls` adds a CPU pass for walls and other broad, flat surfaces. It finds connected
planar patches without crossing depth or normal discontinuities, fits inverse depth along the
camera rays, then tests nearby plane depths by projecting them into other frames. It compares the
same visible pixels at the old and proposed depth. The proposal needs to improve agreement on
high-pass image detail in two independent groups of views. Accepted patches preserve their
original pixel coverage and move within a bounded depth range. If the wall pass finds no reliable
correction, training uses the fitted depth. If no fitted depth is available, a commit uses SfM.

Training seeds a limited number of coloured Gaussians from the accepted depth and fades out a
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

## Other Voxelis improvements reviewed

| Voxelis change | What it would change in Revenant |
| --- | --- |
| Shared `RADIAL` camera model and deadline-aware COLMAP | Useful candidates for a paired solve benchmark. Changing the lens model can move the camera solution and affect comparison quality. |
| Fused SSIM and capped training resolution | Candidate speed and memory improvements for full training jobs. They require timing the build and training and checking the rendered geometry using the same footage. |
| Skip the faint-opacity cutoff | Voxelis documented a faint white wall lost in run `20261125-182019-fb2b4a`. Revenant has a cell-based opacity guard and needs its own test before changing the cut. |
| SOG compression and a recorded-camera tour | Relevant to larger web previews and rechecking evidence from known camera angles. The current public demo uses its reviewed `.splat` export. |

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

## Later: registration and diff

- Register a new commit by one joint COLMAP run (base images + new frames, one camera per
  folder), then a similarity onto the base: RANSAC over three-camera Umeyama fits, inliers
  within 3 % of the camera spread, refit. A plain least-squares fit was dragged by a block
  of base cameras placed differently by the two solves.
- Levels: good (error <= 1 %, angle <= 2°, >= 90 % agree), fair (3 %, 5°, 80 %), else poor.
  Fail when under half the new frames, or under 8 (and 30 %) base images, are placed.
- Voxel comparison of two splat surfaces gave many false alarms on shiny and plain surfaces.
  Per-Gaussian judging from rendered views worked better: ICP fine alignment, drop floaters
  (on the own surface in < 2 views), "gone" when the other capture's render lies > 3 % beyond
  it in >= 3 views and 70 % of judging views, group in 3D, ignore groups under 1000.
- Small things (2 cm on a page) sat inside the depth noise and were missed.
- SIFT matches poorly across big lighting changes (day vs night).
