# Structure

```
pipeline/        CPU steps (ffmpeg + COLMAP + numpy); run on Modal by default
infra/modal/     the Modal app `revenant-recon`: cameras, train, clean/check, diff
tests/           pytest + Hypothesis; CPU only, no network, no Modal
scripts/         developer scripts (check.sh: ruff + pytest)
docs/            notes, decisions, devlog.md (one line per task)
.kiro/steering/  product, tech, structure (this file)
outputs/         local run results, git-ignored
```

## pipeline/

Modules: `probe frame_select colmap_run colmap_io solve_check scene splat_ply cleanup
splat_check register place diff` (one per step) and `paths settings errors fsutil reports spend_gate tools child
run cli`. They import each other but never `infra/`, except `cli.py`: its Modal factory imports
the `infra/modal` client lazily, after the Spend_Gate passes. No torch or gsplat at import time.

## infra/modal/

The Modal app and its images. Its functions call `pipeline/` code (cameras, clean, check,
register, diff) and add GPU training. The spend gate sits at the top of the file.

## tests/

`tests/test_<module>.py` mirrors `pipeline/<module>.py`. Fixtures build tiny synthetic
inputs (frames as numpy arrays, COLMAP `.bin` files written by the test). Property tests
(Hypothesis) for geometry and file formats: round-trips, invariants under transforms.
Tests that need the real `ffmpeg` or `colmap` binary are marked and skipped when missing.

## Data layout of one run

```
outputs/<commit>/
  report.json             the Report; reports/ holds one JSON per step
  frames/ match/          selected frames and their equalised grey copies
  colmap/                 database, logs and raw sparse models
  scene/                  undistorted pinhole scene (sparse/0, images/)
  splat/                  trained.ply, clean.ply
  logs/                   ffmpeg and child-process logs
outputs/_diffs/<older>__<newer>/  registration.json, diff.json, diff.ply, report.json
```

## Naming

- snake_case modules and functions; dataclasses for settings and reports.
- A place and a commit are ids, never paths taken from user input.
- New docs go in `docs/`; keep steering files under 50 lines each.
