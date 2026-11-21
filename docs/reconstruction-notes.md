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

## PLY layout

Binary little-endian float32: `x y z nx ny nz f_dc_0..2 f_rest_0..44 opacity scale_0..2 rot_0..3`.
Opacity is a logit, scales are logs, `rot` is (w, x, y, z). `f_rest` is channel-major (15 red,
then green, then blue). Extra columns go after `rot_3`; viewers ignore them.

## Cleanup

Opacity cut 0.005 (0.05 visibly thinned a room: many faint splats make up its surfaces).
Keep faint splats where at least 8 stack in a cell and would take > 10 % of what it paints.
Isolation: mean distance to 8 neighbours over 8x the median of theirs. Refuse a cleanup that
removes over 70 %. Never crop by a global distance: it deletes real distant background.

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
