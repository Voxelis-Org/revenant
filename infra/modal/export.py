"""The Modal app `revenant-export`: the public demo's `.splat` files, made next to a diff on the volume.

One CPU function reads a finished diff job's diff.ply, older_shown.ply ("before") and
newer_aligned.ply ("after") from the Run_Volume (runs/<newer>/<diff job>/, written by
revenant-recon's diff_step) and returns each as an antimatter15 `.splat` cut to a budget
(pipeline/web_splat.py); the diff keeps every tinted Gaussian. The 200 MB PLYs stay on Modal
(AGENTS.md rule 3); only the small `.splat` files come back. Run it with
scripts/export_web_splat.py, which runs this app ephemerally.

The Spend_Gate comes first, as in app.py: without REVENANT_APPROVED_SPEND=1 this module raises
SpendNotApproved before `import modal`, so no image, volume or function is defined. Inside a
Modal container MODAL_IS_REMOTE=1 skips the check.
"""

import os
import time
from pathlib import Path, PurePosixPath

from pipeline.spend_gate import require_approved

if os.environ.get("MODAL_IS_REMOTE") != "1":
    require_approved(os.environ)  # raises SpendNotApproved before `import modal`
import modal  # noqa: E402

from infra.modal.pins import PYTHON, VOLUME_MOUNT, VOLUME_NAME  # noqa: E402
from pipeline.paths import diff_job_id, volume_run_dir  # noqa: E402

APP_NAME = "revenant-export"
# (PLY in the diff job folder, name of the web file); the diff first.
SOURCES = (("diff.ply", "diff"), ("older_shown.ply", "before"), ("newer_aligned.ply", "after"))

# numpy only, at the version in pyproject.toml; read_splat and the encoder come from `pipeline/`.
image = (
    modal.Image.debian_slim(python_version=PYTHON)
    .pip_install("numpy==2.2.6")
    .add_local_python_source("pipeline", "infra")
)

app = modal.App(APP_NAME)
runs_volume = modal.Volume.from_name(VOLUME_NAME)  # never created here: the diff must exist already


def diff_job_dir(older: str, newer: str) -> PurePosixPath:
    """`runs/<newer>/<diff job id>` on the Run_Volume; ValueError on a bad commit name."""
    return volume_run_dir(newer, diff_job_id(older))


@app.function(image=image, volumes={VOLUME_MOUNT: runs_volume}, timeout=900, retries=0, cpu=2.0, memory=4096)
def web_splats(older: str, newer: str, budget: int) -> dict:
    """The three `.splat` files of the diff `older` -> `newer`, each cut to `budget` Gaussians.

    Returns {"files": {name: bytes}, "counts": {name: WebSplatResult.counts()}, "labels": the
    diff.ply `change` label counts by name, "seconds": per file, "volume_path"}.
    """
    import numpy as np

    from pipeline.diff import NAMES
    from pipeline.splat_ply import read_splat
    from pipeline.web_splat import CHANGE_COLUMN, WebSplatSettings, diff_keep_mask, to_web_splat

    relative = diff_job_dir(older, newer)
    job_dir = Path(VOLUME_MOUNT) / relative
    runs_volume.reload()
    out: dict = {"files": {}, "counts": {}, "labels": {}, "seconds": {}, "volume_path": str(relative)}
    for ply, name in SOURCES:
        start = time.perf_counter()
        g = read_splat(job_dir / ply)
        keep = None
        if name == "diff":
            keep = diff_keep_mask(g, WebSplatSettings().keep_labels)
            values, counts = np.unique(np.asarray(g.extras[CHANGE_COLUMN]).round().astype(np.int64), return_counts=True)
            out["labels"] = {NAMES.get(int(v), str(int(v))): int(c) for v, c in zip(values, counts, strict=True)}
        result = to_web_splat(g, budget, keep)
        out["files"][name] = result.data
        out["counts"][name] = result.counts()
        out["seconds"][name] = round(time.perf_counter() - start, 2)
        print(f"{name}: {result.counts()} in {out['seconds'][name]} s", flush=True)
        del g, result
    return out
