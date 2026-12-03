# Structure

```
pipeline/        CPU steps (ffmpeg + COLMAP + numpy); run on Modal by default
infra/modal/     Modal apps for cameras, training, clean/check, diffs, and optional geometry priors
infra/local.py   local CUDA backend using the same training, geometry priors and diff stages
infra/reconstruction.py, infra/geometry.py  comparison file steps and depth/wall priors shared by local and Modal
web/demo/3d/navigation.js  Orbit/Walk navigation shared by the live viewer and the public demo
api/  web/       `revenant serve` (HTTP API + web app; docs/api.md, web.md); `log`, `show`, `mcp` (docs/mcp.md)
tests/           pytest + Hypothesis; CPU only, no network, no Modal
scripts/ powers/ developer scripts (check.sh: ruff + pytest); the Kiro power powers/revenant
docs/            notes, decisions, devlog.md (one line per task)
.kiro/           steering (this file; place-history auto, shift-handoff manual), specs, hooks, settings/mcp.json
outputs/         local run results, git-ignored
<project>/.revenant/  a local project (`revenant init`): project.json and outputs/, ignored by its own .gitignore
```

## pipeline/

Modules: `probe frame_select colmap_run colmap_io solve_check scene priors walls splat_ply cleanup
splat_check register place diff web_splat repeat benchmark` and `paths settings errors fsutil reports spend_gate tools child
project run cli`. Only `cli.py` imports `infra/`. It loads the local backend on demand and the
Modal client after the Spend_Gate passes. No torch or gsplat at import time.

## infra/modal/ and api/

The Modal apps call `pipeline/` code for the heavy stages, with GPU training and optional depth
inference. `api/` imports `pipeline/`, never `infra/`; jobs run the CLI as children.

## tests/

`tests/test_<module>.py` mirrors `pipeline/<module>.py` (`test_api_<module>.py` for `api/`). Tiny
synthetic fixtures (numpy frames, COLMAP `.bin` files written by the test); Hypothesis properties for
geometry and file formats. Tests needing the real `ffmpeg` or `colmap` are marked, skipped if missing.

## Data layout of one run

```
outputs/<commit>/
  report.json             the Report; reports/ holds one JSON per step
  frames/ match/ logs/    selected frames, their equalised grey copies; ffmpeg and child logs
  colmap/                 database, logs and raw sparse models
  scene/                  undistorted pinhole scene (sparse/0, images/)
  splat/                  trained.ply, clean.ply
outputs/_diffs/<older>__<newer>/  registration.json, diff.json, diff.ply, report.json
outputs/_places/ _uploads/ _jobs/  API place manifests, uploaded videos, job records and logs
```

## Naming

- snake_case modules and functions; dataclasses for settings and reports.
- A place and a commit are ids, never paths taken from user input.
- New docs go in `docs/`; keep steering files under 50 lines each.
