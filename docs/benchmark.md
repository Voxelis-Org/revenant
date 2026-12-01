# Benchmark manifests and comparisons

`scripts/benchmark.py` (code in `pipeline/benchmark.py`) checks whether two training runs can
be compared and lays their held-out scores side by side. It works offline: it reads what each
finished run already wrote and never trains, renders, decodes video or calls Modal. It runs on
any laptop. [Code](../pipeline/benchmark.py) · [Tests](../tests/test_benchmark.py)

The scores are copied from each run's `reports/train.json`. They are "measured" only if the run
that wrote them was a real run on real footage (AGENTS.md rule 4). The tool does not run
experiments. The T5, T12 and T20 runs and their conclusions belong to the GPU validation work.

## What it reads

| Source | Used for |
|---|---|
| `report.json` | commit, status, `simulated`, `run_id` and `run_ids`, video hash, `preset`, `train_options`, cleaned splat hash |
| `reports/frames.json` | probe (size, fps, rotation) and frame settings |
| `reports/cameras.json` | COLMAP version, camera model, overlap, mapper used, scene image count |
| `reports/train.json` | training settings, steps reached, geometry used, versions, `counts.holdout` scores, training run id |
| `scene/sparse/0/cameras.bin`, `images.bin` | intrinsics fingerprint; solve fingerprint (intrinsics + image order + poses); held-out image names |

The trainer holds out the images at indices `every-1, 2*every-1, ...` in `images.bin` order
(`holdout_views` in `infra/modal/trainer.py`), so the held-out names can be rebuilt from the
scene folder. `train.json` does not record a scene hash, so the scene folder is read as it is
on disk. If its image count differs from the count the trainer used, the tool reports that the
scene changed and does not trust it.

## Commands

```bash
# Build a manifest (labels default to the folder name; LABEL=PATH renames a run).
uv run python scripts/benchmark.py manifest \
  baseline=outputs/quality-20261201/bb-old candidate=outputs/quality-20261201/bb-new \
  --out outputs/benchmarks/bedroom.json

# Summarise a manifest or run folders and list missing evidence.
uv run python scripts/benchmark.py inspect outputs/benchmarks/bedroom.json

# Compare two labels from a manifest (or pass two run folders without --manifest).
uv run python scripts/benchmark.py compare baseline candidate \
  --manifest outputs/benchmarks/bedroom.json \
  --json outputs/benchmarks/bedroom-compare.json --markdown outputs/benchmarks/bedroom-compare.md
```

`compare` prints Markdown unless `--markdown` is given. With `--strict` it exits 2 unless the
evidence is `comparable` (1 is a usage or file error). Write outputs under `outputs/`, which git
ignores.

## Manifest format (`revenant.benchmark_manifest`, version 1)

Each entry in `runs` has `label`, `path`, `commit_name`, `status`, `train_status` and `simulated`,
plus:

- `run`: `run_id`, `run_ids`, `train_run_id`, `started_at`, `finished_at`.
- `capture`: `video_name`, `video_sha256`, duration, probe size, fps and rotation, frame counts and
  `frame_settings`.
- `camera`: `camera_model`, `colmap_version`, `sequential_overlap`, `mapper_used`, image counts,
  `scene_intrinsics`, `intrinsics_sha256`, `solve_sha256`.
- `training`: `preset`, `train_options`, the full `settings` and their `settings_sha256`,
  strategy, steps, stop reason, geometry used, GPU and versions.
- `holdout`: `state` (`scored`, `off`, `not_recorded` for reports older than held-out scoring,
  or `unknown`), `every`, `views`, `names`, `names_sha256` and `scores` (`psnr`,
  `psnr_color_fit`, `ssim`).
- `missing`: one `{field, reason}` for each value the tool could not establish. Those values are
  `null`.

A reader refuses manifests with another schema or version.

## How to read a comparison

The verdict comes from these checks. Each one is `match`, `mismatch` or `unknown`:

| Check | Evidence |
|---|---|
| `finished` | both reports `completed` and training `success` |
| `real_runs` | neither report is `simulated` |
| `same_capture` | same video SHA-256 |
| `same_intrinsics` | same scene camera model, size and parameters |
| `same_camera` | same intrinsics, image order and poses (exact values) |
| `same_holdout` | both scored with the same `every` and number of views, and the same held-out image names |

- **comparable**: every check matches. Score differences and the T12 criterion are reported.
- **incomparable**: at least one check is a mismatch, for example a separate camera solve of the
  same video. The recorded scores remain visible. Differences are not computed and T12 is not
  applied. A `same_holdout` mismatch lists how many held-out images the runs share.
- **insufficient evidence**: nothing mismatches, but something is unknown, such as scoring was off,
  an older report or a missing scene folder. The `missing` lists give the reason.

To make two trainings comparable, train both on the same camera solve with the same
`holdout_every`. Reuse one commit's frames and cameras for both runs instead of solving
each commit again: COLMAP results differ between runs.

Raw PSNR, colour-fitted PSNR and SSIM are separate rows and are never merged. The T12 criterion
(held-out PSNR at least 2 dB above the baseline, `BenchmarkSettings.t12_min_psnr_gain_db`) is
evaluated separately for raw and colour-fitted PSNR, because the plan does not say which one
applies. T12 also requires the absence of colour blotches on walls and an owner side-by-side
check in SuperSplat. This tool cannot assess either, so "met" means only that the PSNR part was
met.

Each comparison also lists the training settings and options that differ between the two runs.
Its JSON form (`revenant.benchmark_comparison`, version 1) has the same content as the Markdown
form.
