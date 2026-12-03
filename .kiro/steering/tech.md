# Tech

## Stack

- **Python 3.11**, managed with **uv** (`uv sync`, `uv run ...`). Lockfile committed.
- **ffmpeg** to probe and decode video (pipe raw frames; never trust the container's fps blindly).
- **COLMAP 4.2.1, CPU only** for cameras: `feature_extractor`, `sequential_matcher`,
  `view_graph_calibrator`, `global_mapper` (fall back to `mapper` if it gives up),
  `image_undistorter`. The same version runs on this Mac (Homebrew) and in Modal.
- **gsplat 1.5.3** (Apache-2.0) with torch 2.6.0 + CUDA 12.4. The Modal app `revenant-recon`
  builds and hash-checks kernels in its image. Local GPU mode compiles on first use
  (`revenant doctor`). See `docs/local.md`.
- **numpy** for CPU geometry, with scipy for neighbourhood queries and optional wall refinement.
- **pytest + Hypothesis** for tests; **ruff** for lint and format.

## Pipeline steps (CPU unless marked)

1. probe: duration, size, fps, rotation; refuse clips over the length limit.
2. frame_select: score every frame at 320 px using Laplacian sharpness, then keep the sharpest
   frame per window and write colour frames plus equalised grey copies.
3. colmap: SIFT on equalised grey copies, adjacent and quadratic matching, global mapper,
   retry with its fitted focal lengths and compare connected frame counts, undistort to pinhole
   `scene/sparse/0` + `scene/images`.
4. solve_check: drop images not tied to the main group (pairs sharing < 30 points). Report
   limited upward coverage after undistortion when the poses agree on the estimated up axis.
5. train (**GPU**): gsplat, SfM init, 0.8 L1 + 0.2 (1 − SSIM), writes a standard 3DGS PLY. Optional
   depth on GPU and wall refinement on CPU provide extra seeds and depth supervision.
6. cleanup: drop non-finite, faint (opacity < 0.005, with a surface guard) and isolated splats,
   then those whose centres land inside fewer than two training frames. Refuse to remove more than 70 %.
7. check: validate the cleaned PLY and record its hash and Gaussian count in the commit report.

Details, defaults and known failure cases: `docs/reconstruction-notes.md`.

## Rules for code

- Pure functions on arrays; tools (ffmpeg, COLMAP, GPU render) are injected so tests run
  on CPU with fakes. torch and gsplat are imported inside functions only.
- Files written atomically (temp file, then `os.replace`).
- Every step writes a small JSON report: inputs, settings, counts, seconds, versions.
- Failures users can hit raise an error with a stage name and plain capture advice.
- Thresholds live in frozen dataclasses with a comment saying where the value came from.
- Pin every version (apt, pip, git SHAs) in `infra/modal/`.

## Cost and safety

- Modal runs spend money: nothing runs without `REVENANT_APPROVED_SPEND=1`, checked
  on the local side before any image builds.
- Secrets come from the environment or Modal Secrets, never from code or logs.
- `scripts/check.sh` (ruff + pytest) must pass before a commit.
