"""Optional MoGe-2 depth inference and CPU wall refinement on the training scene."""

import os
from pathlib import Path

from pipeline.spend_gate import require_approved

if os.environ.get("MODAL_IS_REMOTE") != "1":
    require_approved(os.environ)
import modal  # noqa: E402

from infra.geometry import CHECKPOINT, CHECKPOINT_SHA256, MODEL, UTILS, depth_for_scene, walls_for_scene  # noqa: E402
from infra.modal.app import post_image, runs_volume, train_base_image  # noqa: E402
from infra.modal.pins import TORCH_INDEX, VOLUME_MOUNT  # noqa: E402
from pipeline.paths import volume_run_dir  # noqa: E402

WEIGHTS = "/opt/moge-2/model.pt"

depth_image = (
    train_base_image.pip_install("torchvision==0.21.0+cu124", index_url=TORCH_INDEX, extra_options="--no-deps")
    .pip_install(
        "setuptools==80.9.0",
        "scipy==1.15.3",
        "opencv-python-headless==5.1.0.95",
        "huggingface-hub==1.26.0",
        "click==8.4.2",
        "httpx==0.28.1",
        "httpcore==1.0.9",
        "h11==0.16.0",
        "anyio==4.14.2",
        "idna==3.18",
        "certifi==2026.7.22",
        "packaging==25.0",
        "pyyaml==6.0.3",
        "tqdm==4.70.0",
        extra_options="--no-deps",
    )
    .env({"HF_HUB_OFFLINE": "1"})
    .run_commands(
        f"pip install --no-deps --no-build-isolation 'moge @ {MODEL}' 'utils3d_moge @ {UTILS}'",
        "python -c 'from moge.model.v2 import MoGeModel'",
        "mkdir -p /opt/moge-2",
        f"python -c \"import urllib.request; urllib.request.urlretrieve('{CHECKPOINT}', '{WEIGHTS}')\"",
        f"echo '{CHECKPOINT_SHA256}  {WEIGHTS}' | sha256sum -c -",
    )
    .add_local_python_source("pipeline", "infra")
)

app = modal.App("revenant-geometry")


def _root(commit: str, run_id: str, placed: bool) -> Path:
    root = Path(VOLUME_MOUNT) / volume_run_dir(commit, run_id)
    return root / "placed" if placed else root


@app.function(
    image=depth_image, volumes={VOLUME_MOUNT: runs_volume}, gpu="L4", cpu=4, memory=8192, timeout=600, retries=0
)
def depth_priors(commit: str, run_id: str, placed: bool) -> dict:
    runs_volume.reload()
    report = depth_for_scene(_root(commit, run_id, placed), Path(WEIGHTS))
    if report["fitted_frames"]:
        runs_volume.commit()
    return report


@app.function(image=post_image, volumes={VOLUME_MOUNT: runs_volume}, cpu=4, memory=8192, timeout=360, retries=0)
def wall_priors(commit: str, run_id: str, placed: bool) -> dict:
    runs_volume.reload()
    report = walls_for_scene(_root(commit, run_id, placed))
    if report.get("changed_frames", report["refined_patches"]):
        runs_volume.commit()
    return report
