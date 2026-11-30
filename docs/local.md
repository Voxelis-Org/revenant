# Run Revenant on your GPU

Local projects keep captures, Gaussian splats, diffs, check sheets, and job logs on your
computer. FFmpeg and COLMAP run on the CPU. Training, depth priors, and diff rendering use
CUDA. Local jobs require no Modal account or spend approval.

## Install the workstation tools

Use x86-64 Linux or WSL2 with an NVIDIA GPU supported by CUDA 12.4, such as an RTX 30 or
40 series card. Install a compatible NVIDIA driver, the CUDA 12.4 Toolkit (`nvcc` and
`CUDA_HOME`), a compatible C++ compiler, FFmpeg, FFprobe, and COLMAP 4.2.1. The first
gsplat execution compiles CUDA kernels. Full reconstruction on Apple Silicon and AMD GPUs
is unavailable with this CUDA backend. [NVIDIA CUDA 12.4 installation guide](https://docs.nvidia.com/cuda/archive/12.4.1/cuda-installation-guide-linux/) · [PyTorch CUDA wheels](https://docs.pytorch.org/get-started/previous-versions/#v260) · [gsplat 1.5.3](https://pypi.org/project/gsplat/1.5.3/)

One way to install COLMAP and FFmpeg on Linux is with a conda-forge environment.

```sh
micromamba create -n revenant-tools -c conda-forge 'colmap=4.2.1=cpu_gpl_h68f24ef_409' ffmpeg
micromamba activate revenant-tools
```

From the Revenant source checkout, install the Python environment and check CUDA.

```sh
uv sync --locked --python 3.11 --extra local
source .venv/bin/activate
revenant doctor
```

`doctor` checks the three video and camera binaries and runs a tiny gsplat forward and
backward pass. If gsplat needs to compile, wait for the check to finish before starting a job.
Use shorter captures if your workstation runs out of memory. The training defaults are
shared with Modal, so runtime and memory depend on the scene and GPU.

## Initialize and use a project

```sh
revenant init ~/captures/workshop
cd ~/captures/workshop
revenant commit before.mp4 --name before
revenant commit after.mp4 --name after
revenant diff before after --views 3
revenant log
revenant show before..after
revenant gui
```

Run commands from the project directory or any subdirectory. `init` derives the place name
from the directory, or accepts `--name`. It writes a Git-ignored `.revenant/` directory
with the project configuration and `outputs/`. Finished CLI commits join the initialized
place. `commit --until cameras` stops after the CPU solve. Run the same commit again without
that option to continue training with the saved cameras. Local diffs reuse joint camera
registration and placed training when the input runs match. Use `--redo-registration` to
solve again.

`revenant gui` starts the web app on loopback and opens it in your browser. Open the
initialized place, select a video under **Add a commit**, and choose **Reconstruct locally**.
Use **Diff two commits** or select the follow-up diff when adding a video. The **Jobs** page
shows live logs. `revenant serve` starts the same app without opening a browser. The 3D
viewer loads pinned JavaScript from jsDelivr. Browser requests for captures and results go
to the local server.

### Commands

| Command | What it does in a project |
| --- | --- |
| `revenant init [dir] [--name place]` | Creates `.revenant/` in `dir` (default: the current folder). Running it again is safe; a different `--name` is refused. |
| `revenant doctor [--priors depth]` | Checks FFmpeg, FFprobe, COLMAP, and a gsplat pass on CUDA, plus the MoGe-2 setup with `--priors`. |
| `revenant commit <video> --name <name> [--priors MODE] [--preset fast\|default\|quality] [--until cameras]` | Reconstructs one video on this machine and adds it to the place when it finishes. |
| `revenant diff <older> <newer> [--views N] [--redo-registration]` | Aligns two completed commits and renders N check sheets on the GPU. |
| `revenant log`, `revenant show <commit>`, `revenant show <older>..<newer>` | Reads the place's history. |
| `revenant fsck [--verify-hashes]` | Checks `.revenant/outputs/` for broken, stale, or stray files. |
| `revenant gui`, `revenant serve [--port N] [--max-jobs N]` | Starts the web app on 127.0.0.1. Local jobs have no default limit. |
| `revenant mcp` | Serves the project's history to Kiro and other agents over stdio. |

### Where things live

```
workshop/                 your project folder; it can also be a Git repository
  .revenant/
    .gitignore            "*", so Git never sees captures or splats
    project.json          {"version": 1, "place": "workshop"}
    outputs/              commits, _diffs/, _places/, _jobs/, _uploads/, _locks/
```

Back up or move a project by copying the whole folder. Captures and splats can take several
gigabytes, so keep them out of Git and share results as evidence exports from the web app.

To retry a failed upload after fixing its setup error, run the command shown on its job
page from the project directory. It uses the copy of the video saved by the server.

Outside an initialized project, `commit`, `diff`, `serve`, and `gui` use Modal by default and
accept `--local` for local processing. Explicit `REVENANT_OUTPUTS` selects a data directory
without project discovery. Pair it with `--local` for processing.

## Optional SOG viewing copies

After cleaning, Revenant writes `splat/clean.sog`, a compressed copy the web app loads instead of
the PLY, with PlayCanvas's splat-transform (the Modal clean image has it). Locally it is optional:
install the pinned version with `npm install -g @playcanvas/splat-transform@3.8.0` (Node 22 or
newer), or point `REVENANT_SPLAT_TRANSFORM` at its binary. Without it, commits and diffs are
unchanged and the app loads the PLYs.

## Optional depth and wall priors

Depth priors are the default prior mode (2026-12-01). Without this install, a local commit
prints a note and trains from the COLMAP points (the train report records the fallback), as
`--priors none` does. For **Depth priors** or **Depth + wall refinement**, install the pinned
MoGe-2 runtime in the active Revenant environment. Pass
`--python .venv/bin/python` as shown when running the install from the source checkout.

```sh
uv pip install --python .venv/bin/python --no-deps \
  --index-url https://download.pytorch.org/whl/cu124 'torchvision==0.21.0+cu124'
uv pip install --python .venv/bin/python 'opencv-python-headless==5.1.0.95' 'huggingface-hub==1.26.0' 'tqdm==4.70.0'
uv pip install --python .venv/bin/python --no-deps \
  'moge @ https://codeload.github.com/microsoft/MoGe/tar.gz/74fbce054ebed49800de42d0ad0e83495065719a' \
  'utils3d_moge @ https://codeload.github.com/EasternJournalist/utils3d-moge/tar.gz/62f09d58509485564e24d5d9f6aac9ee9ebc0c37'
export REVENANT_MOGE_WEIGHTS="$HOME/.cache/revenant/moge-2-vitb-normal.pt"
curl -fL --create-dirs -o "$REVENANT_MOGE_WEIGHTS" \
  https://huggingface.co/Ruicheng/moge-2-vitb-normal/resolve/ca5f0e07ff01d3e5a364c1d954ed12ee1814b368/model.pt
revenant doctor --priors depth
```

Use `revenant` from the activated environment to keep these extra packages installed.
Revenant verifies the checkpoint's SHA-256 before loading it and reads it from disk for
each depth run. Set `REVENANT_MOGE_WEIGHTS` in the shell that starts the GUI as well.
Select the mode in the browser or use `revenant commit --priors depth` or `--priors walls`.
The report lists which mode the camera solve could support. A diff uses the older
commit's actual geometry mode. [MoGe upstream](https://github.com/microsoft/MoGe/tree/74fbce054ebed49800de42d0ad0e83495065719a) · [Reconstruction notes](reconstruction-notes.md#optional-geometry-priors)
