"""The Modal_App `revenant-recon`: a GPU function that trains a splat (Requirements 9.6, 9.7, 10.1-10.7, 11.2)
and a CPU function that runs the clean and check steps next to it on the volume.

The Spend_Gate comes first: without REVENANT_APPROVED_SPEND=1 this module raises
SpendNotApproved before `import modal`, so no image, volume or function is defined. Inside a
Modal container MODAL_IS_REMOTE=1 skips the check, because the Owner's variable does not exist
there. Never import, run or deploy this module without the Owner's approval for that run.

The image is built on first use by `app.run()` (from infra.modal.client) and cached by Modal.
Splat writing and scene reading come from `pipeline/`. Clean and check run here too (owner's
decision of 2026-11-20: heavy work stays off the 8 GB Mac), through `pipeline.child`, unchanged.
"""

import json
import os
import re
import shutil
from pathlib import Path, PurePosixPath

from pipeline.spend_gate import require_approved

if os.environ.get("MODAL_IS_REMOTE") != "1":
    require_approved(os.environ)  # raises SpendNotApproved before `import modal`
import modal  # noqa: E402

from infra.modal.pins import (  # noqa: E402
    APP_NAME,
    APT_PACKAGES,
    APT_SNAPSHOT,
    BASE_IMAGE,
    BASE_IMAGE_DIGEST,
    BUILD_ENV,
    CAMERAS_APT_PACKAGES,
    CAMERAS_BASE_IMAGE,
    COLMAP_CMAKE_FLAGS,
    COLMAP_COMMIT_PREFIX,
    COLMAP_TAG,
    GSPLAT_SDIST_SHA256,
    GSPLAT_VERSION,
    NODE_SHA256,
    NODE_VERSION,
    PYTHON,
    SPLAT_TRANSFORM_DIR,
    SPLAT_TRANSFORM_VERSION,
    TRAIN_REQUIREMENTS,
    VOLUME_MOUNT,
    VOLUME_NAME,
)
from pipeline.paths import volume_run_dir  # noqa: E402

_REPO = Path(__file__).resolve().parents[2]  # read lazily, only when Modal builds the image

train_base_image = (
    modal.Image.from_registry(f"{BASE_IMAGE}@{BASE_IMAGE_DIGEST}", add_python=PYTHON)
    .run_commands(  # apt from a fixed snapshot: transitive packages are fixed too
        # jammy-updates and jammy-security too: the base image's libc6 comes from them, and
        # libc6-dev in the release pocket pins an older libc6 that apt cannot downgrade to.
        f"printf 'deb https://snapshot.ubuntu.com/ubuntu/{APT_SNAPSHOT} %s main\\n'"
        " jammy jammy-updates jammy-security > /etc/apt/sources.list",
        "apt-get update && apt-get install -y --no-install-recommends " + " ".join(APT_PACKAGES),
        "gcc --version && g++ --version",
    )
    .pip_install_from_requirements(str(_REPO / TRAIN_REQUIREMENTS))  # hash-checking mode: every line has a hash
    .run_commands(
        f"printf 'gsplat=={GSPLAT_VERSION} --hash=sha256:{GSPLAT_SDIST_SHA256}\\n' > /tmp/gsplat.txt",
        "pip install --no-build-isolation --no-deps --no-binary gsplat --require-hashes -r /tmp/gsplat.txt",
        env=BUILD_ENV,
    )
    .run_commands(  # fail the build, never a job
        "python -c \"import gsplat, gsplat.csrc as c; assert gsplat.__version__ == '1.5.3'; print(c.__file__)\"",
        "test \"$(cuobjdump --list-elf $(python -c 'import gsplat.csrc as c; print(c.__file__)')"
        " | grep -o 'sm_[0-9]*' | sort -u | tr '\\n' ' ')\" = 'sm_80 sm_86 sm_89 sm_90 '",
    )
)
train_image = train_base_image.add_local_python_source("pipeline", "infra")

# Clean and check need numpy, scipy and Pillow: a small CPU image, versions as in pyproject.toml.
# Node and splat-transform (pins.NODE_*, SPLAT_TRANSFORM_*) make the SOG viewing copy after
# cleaning (T19); the build fails if either does not report its pinned version, never a job.
_NODE_DIR = f"/opt/node-v{NODE_VERSION}-linux-x64"
post_image = (
    modal.Image.debian_slim(python_version=PYTHON)
    .apt_install("curl", "ca-certificates", "xz-utils")
    .run_commands(
        f"curl -fsSL -o /tmp/node.tar.xz https://nodejs.org/dist/v{NODE_VERSION}/node-v{NODE_VERSION}-linux-x64.tar.xz",
        f"echo '{NODE_SHA256}  /tmp/node.tar.xz' | sha256sum -c -",
        "tar -xJf /tmp/node.tar.xz -C /opt && rm /tmp/node.tar.xz",
        f"ln -s {_NODE_DIR}/bin/node /usr/local/bin/node && ln -s {_NODE_DIR}/bin/npm /usr/local/bin/npm",
        f'test "$(node --version)" = v{NODE_VERSION}',
    )
    .add_local_dir(str(_REPO / SPLAT_TRANSFORM_DIR), "/opt/splat-transform", copy=True)
    .run_commands(
        "cd /opt/splat-transform && npm ci --ignore-scripts --no-audit --no-fund",
        # splat-transform prints its version on stderr
        "/opt/splat-transform/node_modules/.bin/splat-transform --version 2>&1"
        f" | grep -F 'v{SPLAT_TRANSFORM_VERSION} '",
    )
    .pip_install("numpy==2.2.6", "scipy==1.15.3", "pillow==12.3.0")
    .add_local_python_source("pipeline", "infra")
)

# Frames, cameras and registration: ffmpeg and COLMAP 4.2.1 built from source (pins.COLMAP_*).
# The conda-forge build failed its version check on some Modal CPU workers (2026-12-01); a portable
# source build (no -march=native) ran on all of them. The build fails if `colmap -h` does not
# report the pinned tag and commit, never a job.
cameras_image = (
    modal.Image.from_registry(CAMERAS_BASE_IMAGE, add_python=PYTHON)
    .apt_install(*CAMERAS_APT_PACKAGES)
    .run_commands(
        "mkdir -p /usr/include/opencv4",  # Ubuntu's OpenImageIO CMake config names it; COLMAP needs no OpenCV
        "for lib in libblas.so.3 liblapack.so.3 libopenblas.so.0; do "
        'update-alternatives --set "$lib-x86_64-linux-gnu" "/usr/lib/x86_64-linux-gnu/openblas-openmp/$lib"; done',
        f"git clone --depth 1 --branch {COLMAP_TAG} https://github.com/colmap/colmap.git /tmp/colmap",
        f'test "$(git -C /tmp/colmap rev-parse --short=7 HEAD)" = {COLMAP_COMMIT_PREFIX}',
        "cmake -S /tmp/colmap -B /tmp/colmap/build -GNinja " + " ".join(COLMAP_CMAKE_FLAGS),
        'cmake --build /tmp/colmap/build --parallel "$(nproc)" --target install',
        "ldconfig && rm -rf /tmp/colmap",
        f"colmap -h | head -1 | grep -F 'COLMAP {COLMAP_TAG} (Commit {COLMAP_COMMIT_PREFIX}'",
        "ffmpeg -version | head -1",
    )
    .pip_install("numpy==2.2.6", "scipy==1.15.3", "pillow==12.3.0")
    .add_local_python_source("pipeline", "infra")
)

app = modal.App(APP_NAME)
runs_volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)


@app.function(
    image=train_image,
    gpu="H100",
    volumes={VOLUME_MOUNT: runs_volume},
    timeout=3600,
    retries=0,
    max_containers=1,
    cpu=4.0,
    memory=32768,
)
def train(commit_name: str, run_id: str, settings: dict, *, prior_info: dict | None = None) -> dict:
    """Validates both ids, reloads the volume, trains runs/<commit>/<run_id>/scene, writes
    splat/trained.ply and train.json there, commits the volume and returns
    {"sha256", "report", "volume_path"}."""
    from infra.modal import trainer  # torch and gsplat load inside the trainer's functions
    from pipeline.fsutil import atomic_write_json, sha256_file
    from pipeline.scene import read_scene

    relative: PurePosixPath = volume_run_dir(commit_name, run_id)  # ValueError on a bad id
    runs_volume.reload()
    run_dir = Path(VOLUME_MOUNT) / relative
    scene_dir = run_dir / "scene"
    out_ply = run_dir / "splat" / "trained.ply"
    out_ply.parent.mkdir(parents=True, exist_ok=True)

    def log(line: str) -> None:
        print(line, flush=True)

    plan = trainer.make_plan(dict(settings), read_scene(scene_dir))
    report = dict(trainer.train_scene(scene_dir, out_ply, plan, log, prior_info=prior_info))
    # Plain JSON types only: torch values (TorchVersion, tensors) cannot be unpickled on the Mac,
    # which has no torch (found on run 20261120-130930-993221 after a finished training).
    report = json.loads(json.dumps(report, default=str))
    sha256 = sha256_file(out_ply)
    report["sha256"] = sha256
    atomic_write_json(run_dir / "train.json", report)
    runs_volume.commit()
    return {"sha256": sha256, "report": report, "volume_path": str(relative)}


@app.function(image=post_image, volumes={VOLUME_MOUNT: runs_volume}, timeout=1800, retries=0, cpu=2.0, memory=4096)
def child_step(commit_name: str, run_id: str, step: str) -> dict:
    """Runs `pipeline.child` clean or check on runs/<commit>/<run_id> and commits the volume.
    Returns {"exit_code", "report"} with the Step_Report the child wrote (None if it wrote none)."""
    from pipeline import child

    if step not in ("clean", "check"):
        raise ValueError(f"step must be clean or check, got {step!r}")
    run_dir = Path(VOLUME_MOUNT) / volume_run_dir(commit_name, run_id)
    runs_volume.reload()
    code = child.main([step, str(run_dir)])
    report_path = run_dir / "reports" / f"{step}.json"
    report = json.loads(report_path.read_text()) if report_path.is_file() else None
    runs_volume.commit()
    return {"exit_code": int(code), "report": report}


_SAFE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


def _copy_tree(src: Path, dst: Path, skip: tuple[str, ...] = ()) -> None:
    for path in sorted(src.rglob("*")):
        rel = path.relative_to(src)
        if path.is_file() and not any(rel.as_posix().startswith(p) for p in skip):
            (dst / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, dst / rel)


@app.function(image=cameras_image, volumes={VOLUME_MOUNT: runs_volume}, timeout=3600, retries=0, cpu=8.0, memory=16384)
def cameras_step(commit_name: str, job_id: str, video_name: str, frame_cap: int | None = None) -> dict:
    """Probe, frames and cameras (`run_commit --until cameras`) for the video uploaded to
    runs/<commit>/<job>/video/<name>, keeping at most `frame_cap` frames (`--preset`; the
    FrameSettings default when None). Works on local disk, then copies the Run_Folder (without
    the COLMAP database) to runs/<commit>/<job>/outputs/<commit>/. Returns the run outcome."""
    from pipeline.run import RunRequest, run_commit
    from pipeline.settings import FrameSettings, Settings
    from pipeline.tools import ColmapCli, FfmpegDecoder, FfprobeTool, SubprocessChildRunner, Tools

    if not _SAFE_NAME.fullmatch(video_name):
        raise ValueError(f"bad video name {video_name!r}")
    job_dir = Path(VOLUME_MOUNT) / volume_run_dir(commit_name, job_id)
    runs_volume.reload()
    work = Path("/tmp/work")
    shutil.rmtree(work, ignore_errors=True)
    (work / "video").mkdir(parents=True)
    video = work / "video" / video_name
    shutil.copy2(job_dir / "video" / video_name, video)

    def no_modal() -> object:
        raise RuntimeError("cameras_step never trains")

    tools = Tools(FfprobeTool(), FfmpegDecoder(), ColmapCli(), no_modal, SubprocessChildRunner())
    req = RunRequest(video=video, video_arg=video_name, commit_name=commit_name, until="cameras")
    frames = FrameSettings() if frame_cap is None else FrameSettings(frame_cap=int(frame_cap))
    outcome = run_commit(req, outputs_root=work / "outputs", tools=tools, settings=Settings(frames=frames), env={})
    out_dir = job_dir / "outputs" / commit_name
    shutil.rmtree(out_dir, ignore_errors=True)
    _copy_tree(work / "outputs" / commit_name, out_dir, skip=("colmap/database.db",))
    runs_volume.commit()
    return {"exit_code": outcome.exit_code, "stdout": list(outcome.stdout), "stderr": list(outcome.stderr)}


@app.function(image=cameras_image, volumes={VOLUME_MOUNT: runs_volume}, timeout=3600, retries=0, cpu=8.0, memory=16384)
def register_step(newer: str, job_id: str) -> dict:
    """Joint COLMAP solve of runs/<newer>/<job>/input/{older,newer}/{match,solved}; writes
    registration.json and, when the commits line up, placed/scene: the newer commit's frames
    (input/newer/frames) with the joint solve's poses in the older frame (pipeline/place.py)."""
    from infra.reconstruction import register_and_place
    from pipeline.fsutil import atomic_write_json
    from pipeline.tools import ColmapCli

    job_dir = Path(VOLUME_MOUNT) / volume_run_dir(newer, job_id)
    runs_volume.reload()
    work = Path("/tmp/reg")
    local = Path("/tmp/reg-in")
    shutil.rmtree(local, ignore_errors=True)
    _copy_tree(job_dir / "input", local)
    shutil.rmtree(job_dir / "placed", ignore_errors=True)
    scene = Path("/tmp/placed/scene")
    result = register_and_place(
        work,
        local / "older/match",
        local / "older/solved",
        local / "newer/match",
        local / "newer/solved",
        local / "newer/frames",
        scene,
        colmap=ColmapCli(),
    )
    if result.get("placed"):
        _copy_tree(scene, job_dir / "placed" / "scene")
    _copy_tree(work / "logs", job_dir / "logs")
    _copy_tree(work / "sparse", job_dir / "sparse")
    atomic_write_json(job_dir / "registration.json", result)
    runs_volume.commit()
    return result


@app.function(
    image=train_image,
    gpu="H100",
    volumes={VOLUME_MOUNT: runs_volume},
    timeout=3600,
    retries=0,
    max_containers=1,
    cpu=4.0,
    memory=32768,
)
def train_placed(newer: str, job_id: str, settings: dict, *, prior_info: dict | None = None) -> dict:
    """Trains runs/<newer>/<job>/placed/scene (the newer commit in the older frame) into
    placed/trained.ply with the commit's own train settings. Returns the train report."""
    from infra.modal import trainer
    from pipeline.fsutil import atomic_write_json, sha256_file
    from pipeline.scene import read_scene

    job_dir = Path(VOLUME_MOUNT) / volume_run_dir(newer, job_id)
    runs_volume.reload()
    scene_dir = job_dir / "placed" / "scene"
    out_ply = job_dir / "placed" / "trained.ply"
    plan = trainer.make_plan(dict(settings), read_scene(scene_dir))
    report = dict(
        trainer.train_scene(scene_dir, out_ply, plan, lambda line: print(line, flush=True), prior_info=prior_info)
    )
    report = json.loads(json.dumps(report, default=str))
    report["sha256"] = sha256_file(out_ply)
    atomic_write_json(job_dir / "placed" / "train.json", report)
    runs_volume.commit()
    return report


@app.function(
    image=train_image,
    gpu="A10",
    volumes={VOLUME_MOUNT: runs_volume},
    timeout=900,
    retries=0,
    max_containers=1,
    cpu=4.0,
    memory=32768,
)
def render_views(older: str, older_run: str, newer: str, job_id: str, count: int = 6) -> dict:
    """For checking a diff by eye: from `count` of the older commit's cameras, spread over its
    video, a 2 x 2 sheet (its photo, older_shown.ply, newer_aligned.ply, diff.ply) as PNG bytes."""
    from infra.reconstruction import view_sheets

    vol = Path(VOLUME_MOUNT)
    old_dir = vol / volume_run_dir(older, older_run)
    job_dir = vol / volume_run_dir(newer, job_id)
    runs_volume.reload()
    return dict(view_sheets(old_dir / "scene", job_dir, count))


@app.function(image=post_image, volumes={VOLUME_MOUNT: runs_volume}, timeout=1800, retries=0, cpu=4.0, memory=16384)
def clean_placed(newer: str, job_id: str) -> dict:
    """The commit cleanup (pipeline/cleanup.py) of placed/trained.ply into placed/clean.ply."""
    from infra.reconstruction import clean_placement
    from pipeline.fsutil import atomic_write_json

    job_dir = Path(VOLUME_MOUNT) / volume_run_dir(newer, job_id)
    runs_volume.reload()
    placed = job_dir / "placed"
    counts = clean_placement(placed)
    atomic_write_json(placed / "clean.json", counts)
    runs_volume.commit()
    return counts


@app.function(
    image=train_image,
    gpu="A10",
    volumes={VOLUME_MOUNT: runs_volume},
    timeout=2700,
    retries=0,
    max_containers=1,
    cpu=8.0,
    memory=32768,
)
def diff_step(older: str, older_run: str, newer: str, job_id: str, *, repeat_before: dict | None = None) -> dict:
    """Diff of the older commit's clean.ply and the placed newer splat (placed/clean.ply), both
    in the older frame; writes diff.json, and diff.ply, newer_aligned.ply and older_shown.ply
    into the job folder."""
    from infra.reconstruction import compare
    from pipeline.paths import diff_job_id

    vol = Path(VOLUME_MOUNT)
    old_dir = vol / volume_run_dir(older, older_run)
    job_dir = vol / volume_run_dir(newer, job_id)
    runs_volume.reload()
    repeat = None
    if repeat_before is not None:
        ref = vol / volume_run_dir(repeat_before["commit"], diff_job_id(older))
        registration = json.loads((ref / "registration.json").read_text())
        if not registration.get("ok") or any(
            registration.get(key) != repeat_before[key] for key in ("matrix", "joint_to_older")
        ):
            raise ValueError("The cached Modal repeat placement changed. Align the repeat capture again.")
        repeat = ref / "placed"
    result = compare(old_dir, job_dir / "placed", job_dir, repeat_before=repeat)
    runs_volume.commit()
    return result


@app.function(image=post_image, volumes={VOLUME_MOUNT: runs_volume}, timeout=1800, retries=0, cpu=4.0, memory=16384)
def diff_view_copies(newer: str, job_id: str) -> dict:
    """SOG viewing copies (pipeline/splat_view.py, T19) of the diff's diff.ply, newer_aligned.ply
    and older_shown.ply in the job folder, next to them; {name: report}. Best effort."""
    from pipeline.splat_view import view_copies

    job_dir = Path(VOLUME_MOUNT) / volume_run_dir(newer, job_id)
    runs_volume.reload()
    out = view_copies(job_dir, ("diff.ply", "newer_aligned.ply", "older_shown.ply"))
    runs_volume.commit()
    return out
