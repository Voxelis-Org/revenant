# Design Document: commit-pipeline

## Overview

`uv run revenant commit <video> --name <commit>` turns one phone video into one commit: a
trained, cleaned Gaussian splat `outputs/<commit>/splat/clean.ply`, recorded in
`outputs/<commit>/report.json` as artifact kind `gaussian_ply`.

The Owner's Mac (M1, 8 GB) runs everything except training: decoding and frame selection,
COLMAP, the solve check, undistortion, cleanup and the final check. Training runs once on a
Modal H100, and only after the Spend_Gate passes on the Mac. Clean and check run in child
processes that read and write the splat in chunks, so their peak memory stays below 1.5 GB
for a splat of up to 3,000,000 Gaussians.

Main design choices:

- **Pure core, injected tools.** Every step is a pure function on numpy arrays plus a thin
  layer that calls ffprobe, ffmpeg, COLMAP or Modal through a protocol in `pipeline/tools.py`.
  Tests replace each tool with a Fake_Tool. A run that used a fake is marked `simulated`.
- **Two decode passes.** Pass 1 pipes small grey frames (320 px wide) to score every frame.
  Pass 2 asks ffmpeg for only the selected frames (`select` filter), already scaled to at most
  1600 px. The Mac never holds more than one full-size frame at a time.
- **The Scene_Folder is the hand-off.** `scene/` holds an undistorted pinhole model and its
  images. The cameras Step_Report marks it complete only after it has been checked. A rerun
  with the same video reuses it and goes straight to training.
- **The spend gate comes before any Modal import.** `pipeline/run.py` checks
  `REVENANT_APPROVED_SPEND == "1"` before it calls the Modal factory. `infra/modal/app.py`
  checks it again on its first lines, before `import modal`.
- **One trainer, pinned.** gsplat 1.5.3 is built from its hash-checked sdist for sm_80, 86, 89
  and 90 during the image build. The trainer resets opacity itself, because gsplat 1.5.3's
  own reset never runs. It also stops growth at the Gaussian cap.

Requirements served: all of Requirements 1 to 16. Each module below lists the criteria it
covers.

### Research findings that shaped the design

All of these were checked while writing this design. None is a measurement of a run.

| Finding | Source | Effect on the design |
|---|---|---|
| COLMAP 4.2.1 (`bd1fcf6`) still writes `cameras.bin`, `images.bin` and `points3D.bin` in the 3.x layout, and adds `rigs.bin` and `frames.bin`. `Reconstruction::ReadBinary` reads `rigs.bin` and `frames.bin` only when they exist. Without them it builds one rig per camera and one frame per image. | [reconstruction.cc](https://github.com/colmap/colmap/blob/bd1fcf654d2dd8fefa1466999c190a246f83f4b9/src/colmap/scene/reconstruction.cc), [reconstruction_io_binary.cc](https://github.com/colmap/colmap/blob/bd1fcf654d2dd8fefa1466999c190a246f83f4b9/src/colmap/scene/reconstruction_io_binary.cc) | Model_IO reads and writes the two extra files when present. The Solve_Check removes the frames of dropped images, so that `frames.bin` refers to no missing image. |
| In 4.2.1, `image_t`, `camera_t`, `rig_t`, `frame_t` and `point2D_t` are uint32, `point3D_t` is uint64 with invalid = 2^64−1, and the camera `model_id` is a C `int`. | [types.h](https://github.com/colmap/colmap/blob/bd1fcf654d2dd8fefa1466999c190a246f83f4b9/src/colmap/util/types.h) | Exact dtypes in `colmap_io`. |
| `image_undistorter --output_type COLMAP` writes `<out>/images/`, `<out>/sparse/*.bin` (all five files), plus `stereo/` and scripts. The undistorted camera is always `PINHOLE`. | [undistorters.cc](https://github.com/colmap/colmap/blob/bd1fcf654d2dd8fefa1466999c190a246f83f4b9/src/colmap/controllers/undistorters.cc), [undistortion.cc](https://github.com/colmap/colmap/blob/bd1fcf654d2dd8fefa1466999c190a246f83f4b9/src/colmap/image/undistortion.cc) | Undistort into `colmap/undistorted/`, then move only `images/` and `sparse/*.bin` into `scene/`. |
| 4.x option names: `FeatureExtraction.use_gpu`, `FeatureMatching.use_gpu`, `SequentialMatching.overlap`, `ImageReader.single_camera`, `ImageReader.camera_model`. `global_mapper` and `mapper` take `--database_path --image_path --output_path`. `view_graph_calibrator` takes only `--database_path` plus tuning options. | [option_manager.cc](https://github.com/colmap/colmap/blob/bd1fcf654d2dd8fefa1466999c190a246f83f4b9/src/colmap/controllers/option_manager.cc), [exe/sfm.cc](https://github.com/colmap/colmap/blob/bd1fcf654d2dd8fefa1466999c190a246f83f4b9/src/colmap/exe/sfm.cc) | Exact command lines below. |
| The local `colmap -h` prints `COLMAP 4.2.1 (Commit Unknown on Unknown without GPU support, std hash maps)` as its first line. | this Mac | Version check by regex on the first line. |
| ffmpeg 9.0.2 duplicates frames to fill timestamp gaps unless `-fps_mode passthrough` is given. A `select` of 2 frames from a 10-frame clip gave 6 frames without it and 2 with it. | this Mac, synthetic clip (tested on CPU) | Both decode passes use `-fps_mode passthrough`. |
| ffmpeg auto-rotates by default. With `-noautorotate` the pipe carries the frame as stored. A clip tagged `-display_rotation 90` reports side data `rotation: 90`, and auto-rotation turns it 90° counter-clockwise. | this Mac, synthetic clip (tested on CPU) | Decode with `-noautorotate`. Turn upright with `np.rot90(frame, k=rotation // 90)`, where rotation is in counter-clockwise degrees. |
| gsplat 1.5.3 `DefaultStrategy.step_post_backward` resets opacity under `if step % self.reset_every == 0 & step > 0`, which is always false. `_prune_gs` prunes oversized Gaussians only when `step > reset_every`. `_grow_gs(params, optimizers, state, step)` duplicates, then splits. `ops.reset_opa(params, optimizers, state, value)` clamps opacity. | [default.py](https://github.com/nerfstudio-project/gsplat/blob/v1.5.3/gsplat/strategy/default.py), [ops.py](https://github.com/nerfstudio-project/gsplat/blob/v1.5.3/gsplat/strategy/ops.py) | Keep `reset_every=3000` so oversize pruning still runs. Apply the reset ourselves. Subclass `_grow_gs` to enforce the cap. |
| gsplat 1.5.3 sdist SHA-256 on PyPI is `343f080c470e891ba3c697c03bdf0952cb982d1d535fdc24adb23c2cb4fba906`. `setup.py` builds the `gsplat.csrc` extension unless `BUILD_NO_CUDA=1`. | [PyPI JSON](https://pypi.org/pypi/gsplat/1.5.3/json), [setup.py](https://github.com/nerfstudio-project/gsplat/blob/v1.5.3/setup.py) | Pinned hash, re-verified by pip `--require-hashes` at build time. |
| Docker Hub reports the manifest-list digest of `nvidia/cuda:12.4.1-devel-ubuntu22.04` as `sha256:da6791294b0b04d7e65d87b7451d6f2390b4d36225ab0701ee7dfec5769829f5` (last updated 2024-04-24). | Docker Hub API, looked up 2026-11-19 | Pinned. Re-verify at the first approved build. |
| Modal function containers set `MODAL_IS_REMOTE=1`. | [Modal docs: environment variables](https://modal.com/docs/guide/environment_variables) | The gate in `app.py` skips the check only when that variable is `1`, and it runs before `import modal`. |
| Latest `modal` client on PyPI is 1.6.4. scipy ≥ 1.16 and numpy ≥ 2.3 need Python ≥ 3.12. | PyPI JSON | Pin `modal==1.6.4`, `numpy==2.2.6`, `scipy==1.15.3`, `pillow==12.3.0` for Python 3.11. |

## Architecture

```mermaid
flowchart TD
    A["revenant commit &lt;video&gt; --name &lt;commit&gt; [--until cameras]<br/>pipeline/cli.py (parent process, Mac)"] --> B{"arguments valid?<br/>name pattern, readable file,<br/>Run_Folder owned by this video"}
    B -- no --> E2["exit 2<br/>no file written"]
    B -- yes --> C{"cameras step complete<br/>for this SHA-256?"}
    C -- yes --> G
    C -- no --> F["frames step (Mac, parent)<br/>probe.py: ffprobe<br/>frame_select.py: ffmpeg pipe, 2 passes"]
    F --> K["cameras step (Mac, parent)<br/>colmap_run.py: COLMAP 4.2.1 CPU<br/>solve_check.py, undistort, scene check"]
    K --> U{"--until cameras?"}
    U -- yes --> E0a["status cameras_done, exit 0"]
    U -- no --> G{"Spend_Gate<br/>REVENANT_APPROVED_SPEND == '1'"}
    G -- no --> E3["status ready_to_train, exit 3<br/>zero Modal calls"]
    G -- yes --> M["import infra.modal.client (lazy)<br/>upload scene to volume revenant-recon-runs"]
    M --> T["train (Modal H100, app revenant-recon)<br/>infra/modal/app.py + trainer.py"]
    T --> D["download splat/trained.ply<br/>compare SHA-256"]
    D --> CL["clean step (Mac, child process)<br/>python -m pipeline.child clean"]
    CL --> CK["check step (Mac, child process)<br/>python -m pipeline.child check"]
    CK --> E0b["status completed, exit 0<br/>prints clean.ply path and Gaussian count"]
```

| Step | Process | Tools | Network | Spends money |
|---|---|---|---|---|
| argument and Run_Folder checks | CLI parent | none | no | no |
| frames (`probe` + selection) | CLI parent | ffprobe, ffmpeg | no | no |
| cameras | CLI parent | COLMAP 4.2.1 (CPU) | no | no |
| Spend_Gate | CLI parent | none | no | no |
| train | CLI parent drives Modal; training runs in a Modal container | Modal client, gsplat on H100 | yes | yes |
| clean | child process on the Mac | scipy KD-tree | no | no |
| check | child process on the Mac | scipy KD-tree | no | no |

### Run_Folder layout

Decision 1 puts runs at `outputs/<commit>/`. The tasks update `structure.md` to match. Masks
are left out (Decision 12).

```
outputs/<commit>/
  report.json                     the Report
  reports/                        one Step_Report per step
    frames.json cameras.json train.json clean.json check.json
  frames/000123.jpg ...           selected colour frames, upright, long edge <= 1600 px
  match/000123.jpg ...            equalised grey copies, same names and sizes
  colmap/
    database.db
    logs/<command>.log            stdout and stderr of each COLMAP call
    sparse/<k>/                   global_mapper output
    sparse_mapper/<k>/            mapper fallback output (only when used)
    solved/                       the model accepted by the Solve_Check (written by Model_IO)
    undistorted/                  image_undistorter staging folder
  scene/                          the Scene_Folder
    images/000123.jpg ...
    sparse/0/cameras.bin images.bin points3D.bin rigs.bin frames.bin
  splat/
    trained.ply                   downloaded from the Run_Volume
    clean.ply                     written by the Cleaner
```

Temporary files sit next to their final name as `.<name>.tmp-<pid>-<6 hex>` (Requirement 2.2).

Run_Volume layout (Modal volume `revenant-recon-runs`):

```
runs/<commit>/<run_id>/
  scene/images/  scene/sparse/0/   uploaded by the CLI
  splat/trained.ply                written by the Trainer
  train.json                       the Trainer's own report (also returned to the CLI)
```

## Components and Interfaces

All modules are new. `pipeline/` modules import each other and numpy. They never import
torch, gsplat or modal at module level. scipy and Pillow are imported inside the functions that
use them. The single exception to "pipeline never imports infra" is the composition function
in `pipeline/cli.py` (see `cli.py` below and Open decision 1).

### Packaging (`pyproject.toml`)

`[tool.uv] package = false` stops uv from installing the project, so no `revenant` script
can exist. Switch to a packaged project with a pinned hatchling backend:

```toml
[build-system]
requires = ["hatchling==1.33.0"]
build-backend = "hatchling.build"

[project]
# name, version, description, requires-python and license stay as they are
dependencies = [
    "numpy==2.2.6",
    "scipy==1.15.3",
    "pillow==12.3.0",
    "modal==1.6.4",
]

[project.scripts]
revenant = "pipeline.cli:main"

[tool.hatch.build.targets.wheel]
packages = ["pipeline", "infra"]

[tool.pytest.ini_options]
testpaths = ["tests"]
markers = [
    "needs_ffmpeg: needs the real ffmpeg and ffprobe binaries",
    "needs_colmap: needs the real colmap 4.2.1 binary",
    "slow: full-size memory test, runs only with REVENANT_SLOW_TESTS=1",
    "desk_video: real desk video, runs only with REVENANT_DESK_VIDEO set",
]
```

Delete the `[tool.uv]` table, because `package = false` is its only key. uv then installs the
project in editable mode on `uv sync`, and `uv run revenant` works. The tasks add
`pipeline/__init__.py`, `infra/__init__.py` and `infra/modal/__init__.py` (all empty), remove
the `.gitkeep` files, and commit the new `uv.lock`. `modal` is a normal dependency. The test in
Requirement 16.7 proves that importing `pipeline` never loads it.

### `pipeline/paths.py`

Builds every path from the Commit_Name and fixed folder names (Requirements 1.7, 2.1, 10.1).

```python
COMMIT_NAME: re.Pattern  # ^[a-z0-9][a-z0-9_-]{0,63}$
RUN_ID: re.Pattern       # ^[a-z0-9][a-z0-9-]{0,63}$
STEPS = ("frames", "cameras", "train", "clean", "check")

@dataclass(frozen=True)
class RunPaths:
    root: Path            # outputs/<commit>
    frames: Path; match: Path; colmap: Path; colmap_logs: Path; database: Path
    sparse: Path; sparse_mapper: Path; solved: Path; undistorted: Path
    scene: Path; scene_images: Path; scene_sparse: Path   # scene/sparse/0
    splat: Path; trained: Path; clean: Path
    reports: Path; report: Path
    def step_report(self, step: str) -> Path: ...

def run_paths(outputs_root: Path, commit_name: str) -> RunPaths      # ValueError on a bad name
def volume_run_dir(commit_name: str, run_id: str) -> PurePosixPath   # runs/<commit>/<run_id>
def outputs_root() -> Path   # <repo root>/outputs, from this file's location (editable install)
```

### `pipeline/settings.py`

Frozen dataclasses with every default from the requirements table. Each field has a source
comment. Full definitions are under Data Models. `GAUSSIAN_CAP = 3_000_000` is one module
constant used by train, clean and check. Function:
`settings_dict(obj) -> dict` (a `dataclasses.asdict` wrapper for reports).

### `pipeline/errors.py`

```python
Stage = Literal["probe", "frames", "cameras", "train", "clean", "check"]

class StageError(Exception):
    def __init__(self, stage: Stage, description: str, advice: str) -> None: ...

class UsageError(Exception):           # CLI exit 2 before any step; message for stderr
    ...

class ColmapFormatError(ValueError):   # names the file; Model_IO (Requirement 6.5-6.7)
    path: Path

class PlyFormatError(ValueError):      # names the file and the first fault (Requirement 12.4-12.7)
    path: Path

class ToolFailure(Exception):          # raised by real tools, turned into StageErrors by steps
    kind: Literal["missing", "exit", "timeout", "no_output"]
    command: str; exit_code: int | None; seconds: float

class SpendNotApproved(RuntimeError):  # names REVENANT_APPROVED_SPEND (Requirement 9.7)
    ...
```

### `pipeline/fsutil.py`

Atomic writes and hashing (Requirements 2.1-2.3, 2.4).

```python
@contextmanager
def atomic_open(path: Path) -> Iterator[BinaryIO]:
    """Write `.<name>.tmp-<pid>-<hex>` in the same folder, flush, fsync, os.replace over
    `path`. On any exception the temp file is unlinked and `path` keeps its old content."""

def atomic_write_bytes(path: Path, data: bytes) -> None
def atomic_write_json(path: Path, obj: object) -> None   # json.dumps(allow_nan=False, indent=2)
def sha256_file(path: Path, chunk_bytes: int = 1 << 20) -> str
def inside(root: Path, path: Path) -> Path               # resolve; ValueError if outside root
def reset_dir(root: Path, path: Path) -> None            # rmtree + mkdir, only inside root
```

`inside` guards every delete and every write, so no code path can touch anything outside the
Run_Folder (Requirements 1.7, 2.1).

### `pipeline/reports.py`

Step_Reports and the Report (Requirements 15.1-15.10, 2.4, 2.8).

```python
def new_step_report(step: str, simulated: bool) -> StepReport
def finish_step_report(r: StepReport, *, status: Literal["success", "failed"],
                       seconds: float, error: StageError | Exception | None) -> StepReport
def write_step_report(paths: RunPaths, r: StepReport) -> None
def read_step_report(paths: RunPaths, step: str) -> dict | None   # None if missing or invalid JSON
def write_report(paths: RunPaths, r: Report) -> None
def read_report(paths: RunPaths) -> dict | None
def recorded_video_shas(paths: RunPaths) -> set[str]   # from report.json and reports/*.json
```

Reports are built only from explicit fields. No code passes `os.environ` or a tool's
environment into a report, and Requirement 15.8 has a test for it.

### `pipeline/spend_gate.py`

```python
ENV_VAR = "REVENANT_APPROVED_SPEND"
def approved(env: Mapping[str, str]) -> bool        # env.get(ENV_VAR) == "1", nothing else
def require_approved(env: Mapping[str, str]) -> None  # raises SpendNotApproved
```

Requirements 9.1, 9.2, 9.5. The module reads the mapping it is given and never writes to it.

### `pipeline/tools.py`

Tool protocols, the real implementations and the `Tools` bundle (Requirement 16.1). Every tool
has `simulated: bool`: `False` for the real tools and `True` for every Fake_Tool.

```python
@dataclass(frozen=True)
class CommandResult:
    command: str; args: tuple[str, ...]; exit_code: int | None
    seconds: float; timed_out: bool; log_path: Path | None

class ProbeTool(Protocol):
    simulated: bool
    def version(self) -> str: ...
    def probe(self, video: Path, timeout_s: float) -> dict: ...      # parsed ffprobe JSON

class DecodeTool(Protocol):
    simulated: bool
    def version(self) -> str: ...
    def decode(self, video: Path, *, width: int, height: int,
               pix_fmt: Literal["gray", "rgb24"], select: Sequence[int] | None,
               timeout_s: float) -> Iterator[np.ndarray]: ...
    # yields (height, width) uint8 or (height, width, 3) uint8 arrays in stored orientation;
    # raises ToolFailure(kind="exit" | "timeout") when ffmpeg fails

class ColmapTool(Protocol):
    simulated: bool
    def version(self) -> str | None: ...                              # None when not found
    def run(self, command: str, options: Sequence[tuple[str, str]], *,
            timeout_s: float, log_path: Path) -> CommandResult: ...

@dataclass(frozen=True)
class TrainCallResult:
    sha256: str                 # of runs/<commit>/<run_id>/splat/trained.ply
    report: dict                # the Trainer's train report
    volume_path: str

class ModalTool(Protocol):
    simulated: bool
    def upload_scene(self, scene: Path, commit_name: str, run_id: str) -> None: ...
    def train(self, commit_name: str, run_id: str, settings: dict) -> TrainCallResult: ...
    def download_splat(self, commit_name: str, run_id: str, out: BinaryIO) -> None: ...

class KDTree(Protocol):
    def query(self, x: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]: ...
    def query_ball_point(self, x: np.ndarray, r: np.ndarray, p: float) -> Sequence[Sequence[int]]: ...

KDTreeFactory = Callable[[np.ndarray], KDTree]
def scipy_kdtree(points: np.ndarray) -> KDTree     # scipy.spatial.cKDTree, imported inside

class ChildRunner(Protocol):
    def run(self, step: Literal["clean", "check"], run_root: Path, simulated: bool) -> int: ...

@dataclass
class Tools:
    ffprobe: ProbeTool
    decoder: DecodeTool
    colmap: ColmapTool
    modal_factory: Callable[[], ModalTool]   # called only after the Spend_Gate passes
    child_runner: ChildRunner
    kdtree_factory: KDTreeFactory = scipy_kdtree

class UsageTracker:
    """Wraps each tool. Records that it was called and whether it was simulated."""
    def wrap(self, tool: T) -> T: ...
    @property
    def simulated(self) -> bool: ...   # True if any wrapped tool with simulated=True was called
```

Real implementations, all in this module, use `subprocess.Popen(..., start_new_session=True)`
and `os.killpg(SIGKILL)` on timeout. stdout and stderr go to a log file, never to memory:

- `FfprobeTool`: `ffprobe -v error -show_entries stream=index,codec_type,width,height,avg_frame_rate,r_frame_rate:stream_side_data=rotation:stream_tags=rotate:format=duration -of json <video>`.
- `FfmpegDecoder`:
  `ffmpeg -v error -nostdin -noautorotate -i <video> -map 0:v:0 -vf <filters> -fps_mode passthrough -f rawvideo -pix_fmt <gray|rgb24> -`.
  `<filters>` is `scale=W:H:flags=area` for pass 1, or
  `select='eq(n\,i1)+eq(n\,i2)+…',scale=W:H:flags=lanczos` for pass 2. It reads exactly
  `W·H·c` bytes per frame with `readinto`. A watchdog `threading.Timer` kills the process group
  at the timeout.
- `ColmapCli`: `colmap <command> --<key> <value> …`. `version()` runs `colmap -h` and matches
  `^COLMAP (\d+\.\d+\.\d+)` on the first line.
- `SubprocessChildRunner`: `[sys.executable, "-m", "pipeline.child", step, str(run_root)]`
  plus `--simulated` when set. It returns the exit code.

The real `ModalTool` lives in `infra/modal/client.py`. It is created only through
`Tools.modal_factory`.

### `pipeline/probe.py`

Requirements 3.1-3.6.

```python
@dataclass(frozen=True)
class VideoInfo:
    duration_s: float; width: int; height: int; fps: float
    rotation: Literal[0, 90, 180, 270]   # counter-clockwise degrees to turn the frame upright
    raw_rotation: float | None           # as ffprobe reported it

def parse_probe(data: dict) -> VideoInfo           # pure; raises StageError("probe", ...)
def probe_video(video: Path, tool: ProbeTool, s: ProbeSettings) -> VideoInfo
```

`probe_video` checks that the file exists and opens (3.4) before it calls ffprobe. It turns a
`ToolFailure` into the Stage_Error of 3.4. `parse_probe` does the following:

1. Take the first stream with `codec_type == "video"`. If there is none, raise 3.2.
2. Read `format.duration`, falling back to the stream duration. Read `width` and `height`.
   For the frame rate, parse `avg_frame_rate` as `num/den`; when it is `0/0`, use
   `r_frame_rate`. A missing value, a non-finite value or a value ≤ 0 raises 3.5 and names the
   value.
3. Raise 3.3 when the duration is greater than 60 s. Exactly 60 s is accepted.
4. Rotation: side data `rotation` (counter-clockwise degrees) when present. Otherwise use the
   `rotate` tag, which is clockwise, as `-rotate`. Then `round(r / 90) * 90 % 360`.

### `pipeline/frame_select.py`

Requirements 4.1-4.11.

```python
def upright_size(info: VideoInfo) -> tuple[int, int]               # (w, h) after rotation
def scoring_request(info: VideoInfo, scoring_width: int) -> tuple[int, int]   # stored (w, h)
def saved_size(info: VideoInfo, max_edge: int) -> tuple[int, int]  # upright (w, h)
def upright(frame: np.ndarray, rotation: int) -> np.ndarray        # np.rot90(frame, rotation // 90)
def laplacian_variance(gray: np.ndarray) -> float
def window_count(duration_s: float, frame_cap: int, per_second: int) -> int
def window_bounds(n_frames: int, windows: int) -> np.ndarray       # shape (windows + 1,)
def select_frames(scores: np.ndarray, windows: int) -> np.ndarray  # selected indices, increasing
def to_grey(rgb: np.ndarray) -> np.ndarray                         # BT.601, uint8
def equalize(gray: np.ndarray) -> np.ndarray                       # global histogram equalisation
def frame_name(index: int) -> str                                   # f"{index:06d}.jpg"

@dataclass(frozen=True)
class FrameSelection:
    decoded: int; windows: int; indices: tuple[int, ...]; scores: tuple[float, ...]
    names: tuple[str, ...]; saved_size: tuple[int, int]

def select_and_save(video: Path, info: VideoInfo, paths: RunPaths,
                    decoder: DecodeTool, s: FrameSettings) -> FrameSelection
```

`select_and_save` runs pass 1 and collects one float64 score per decoded frame (about 3,600
for a 60 s clip at 60 fps). It then calls `select_frames`, checks the minimum of 20 frames,
runs pass 2 and writes each frame through `atomic_open`. Both folders use JPEG quality 95,
encoded with Pillow. Both use the same `.jpg` names, because COLMAP matches images by name
between `match/` (features) and `frames/` (colour, undistortion). If pass 2 yields a different
number of frames than was selected, it raises a `frames` Stage_Error (see Error Handling).

### `pipeline/colmap_io.py`

Model_IO (Requirements 6.1-6.7). Data classes are under Data Models.

```python
CAMERA_MODELS: dict[int, tuple[str, int]] = {1: ("PINHOLE", 4), 4: ("OPENCV", 8), 5: ("OPENCV_FISHEYE", 8)}
INVALID_POINT3D = 2**64 - 1

def read_model(folder: Path) -> ColmapModel
def write_model(folder: Path, model: ColmapModel) -> None
def validate_links(model: ColmapModel) -> None      # raises ColmapFormatError at the first bad reference
def read_counts(folder: Path) -> ModelCounts        # image and 3D point counts from the 8-byte headers
def encode_model(model: ColmapModel) -> dict[str, bytes]   # file name -> bytes; pure
def decode_model(files: Mapping[str, bytes], folder: Path) -> ColmapModel   # pure
```

`write_model` validates and encodes every file in memory first. It then writes each file
through `atomic_write_bytes`, so a bad model leaves the folder untouched (6.7). `rigs.bin` and
`frames.bin` are read when present and written only when the model holds them.

### `pipeline/colmap_run.py`

Camera_Solver (Requirements 5.1-5.11, 8.1-8.5).

```python
def colmap_commands(paths: RunPaths, s: CameraSettings) -> dict[str, list[tuple[str, str]]]  # pure
def pick_model(counts: Sequence[tuple[int, ModelCounts]]) -> int | None   # pure; 5.5 tie rules
def solve_cameras(paths: RunPaths, selection: FrameSelection, colmap: ColmapTool,
                  s: CameraSettings, report: StepReport) -> SceneSummary
def move_sparse(undistorted: Path, scene_sparse0: Path) -> None
def scene_problems(scene: Path, solved: ColmapModel, kept: Sequence[str],
                   tol: float, *, model: ColmapModel | None = None) -> list[str]

@dataclass(frozen=True)
class SceneSummary:
    placed: int; kept: int; points3d: int; mapper_used: Literal["global_mapper", "mapper"]
    models: tuple[int, ...]                   # Placed_Image count per model
    solve: SolveCheckResult
```

`solve_cameras` writes the cameras Step_Report on every exit path (5.8, 7.8). It writes
`status: "success"` with `completed: true` only after `scene_problems` returns nothing (8.3,
8.5).

After undistortion, average the cameras' picture-up vectors and require a mean length of at least
0.8 to estimate the up axis. Sample each image's centre, corners and edge midpoints. A highest ray
below 40 degrees above the inferred horizon adds capture advice to the camera and commit reports
and appears in the CLI and web commit page (8.6).

### `pipeline/solve_check.py`

Solve_Check (Requirements 7.1-7.8). Pure, apart from `apply_solve_check`.

```python
def shared_point_counts(model: ColmapModel) -> np.ndarray   # (I, I) int32, symmetric, zero diagonal
def find_groups(model: ColmapModel, tie: int) -> list[np.ndarray]   # image indices per Group
def largest_group(model: ColmapModel, groups: list[np.ndarray]) -> int
def drop_images(model: ColmapModel, keep_ids: np.ndarray) -> ColmapModel
def solve_check(model: ColmapModel, tie: int) -> tuple[ColmapModel, SolveCheckResult]

@dataclass(frozen=True)
class SolveCheckResult:
    groups: int; sizes: tuple[int, ...]          # descending
    kept: tuple[str, ...]; dropped: tuple[str, ...]   # dropped in ascending order

def apply_solve_check(paths: RunPaths, model_dir: Path, selected: int,
                      s: CameraSettings) -> tuple[ColmapModel, SolveCheckResult]
```

`apply_solve_check` writes the checked model to `colmap/solved/` and deletes the dropped
images' files from `frames/` and `match/`. If too few images are left, it raises 7.7. It
leaves the mapper output folder unchanged, so the raw solve can still be inspected.

### `pipeline/scene.py`

Scene reading for training (Requirement 10.4). It is imported by `infra/modal/trainer.py`.

```python
@dataclass(frozen=True)
class TrainingScene:
    names: tuple[str, ...]; image_paths: tuple[Path, ...]
    K: np.ndarray            # (I, 3, 3) float64, from PINHOLE fx fy cx cy
    world_to_cam: np.ndarray # (I, 4, 4) float64, from qvec (w, x, y, z) and tvec
    sizes: np.ndarray        # (I, 2) int64 width, height
    points_xyz: np.ndarray   # (P, 3) float64
    points_rgb: np.ndarray   # (P, 3) uint8

def read_scene(scene_dir: Path) -> TrainingScene     # rejects non-PINHOLE cameras
def quat_to_rotation(q: np.ndarray) -> np.ndarray    # (N, 4) -> (N, 3, 3)
def camera_centres(world_to_cam: np.ndarray) -> np.ndarray   # -R^T t
def scene_extent(world_to_cam: np.ndarray, outlier_factor: float, margin: float) -> float
```

### `pipeline/splat_ply.py`

PLY_IO (Requirements 12.1-12.7). It is also used by the Trainer on Modal.

```python
@dataclass(frozen=True)
class PlyHeader:                    # what the header says, before validation
    path: Path; fmt: str; elements: tuple[tuple[str, int], ...]
    properties: tuple[tuple[str, str], ...]   # (type, name) of the vertex element
    body_offset: int

@dataclass(frozen=True)
class SplatLayout:                  # a validated Splat_PLY vertex layout
    names: tuple[str, ...]; sh_degree: int; has_normals: bool; extras: tuple[str, ...]
    vertex_count: int; body_offset: int
    @property
    def row_bytes(self) -> int: ...     # 4 * len(names)
    def column(self, name: str) -> int: ...

def standard_names(sh_degree: int, normals: bool) -> tuple[str, ...]
def parse_header(path: Path) -> PlyHeader                 # raises PlyFormatError (12.4)
def layout_problems(h: PlyHeader) -> list[str]            # every 12.5 fault, in file order
def read_layout(path: Path) -> SplatLayout                # raises at the first fault (12.4-12.6)
def iter_rows(path: Path, layout: SplatLayout, chunk: int) -> Iterator[tuple[int, np.ndarray]]
    # (start index, (n, P) float32 rows); n <= chunk; readinto a reused buffer, no mmap
def read_splat(path: Path) -> GaussianArrays              # whole file; for tests and small files
def write_splat(path: Path, g: GaussianArrays) -> None    # atomic (12.7)
def write_rows(path: Path, names: Sequence[str], count: int,
               chunks: Iterable[np.ndarray]) -> None      # atomic, streamed; checks the row total
```

### `pipeline/cleanup.py`

Cleaner (Requirements 13.1-13.18).

```python
@dataclass(frozen=True)
class CleanCounts:
    input: int; nonfinite: int; faint: int; isolated: int; guard_kept: int; kept: int
    removed_share: float; cell_edge: float; median_mean_distance: float; outside_capture: int

def mean_neighbour_distance(positions: np.ndarray, tree: KDTree, k: int, chunk: int) -> np.ndarray
def cell_guard(positions: np.ndarray, alpha: np.ndarray, faint: np.ndarray, edge: float,
               min_count: int, share: float) -> np.ndarray       # bool per finite Gaussian
def clean_masks(positions: np.ndarray, alpha: np.ndarray, s: CleanSettings,
                kdtree_factory: KDTreeFactory) -> CleanMasks     # pure on the finite subset
def clean_splat(trained: Path, out: Path, s: CleanSettings,
                kdtree_factory: KDTreeFactory, *, scene_dir: Path | None = None) -> CleanCounts
```

### `pipeline/splat_check.py`

Splat_Checker (Requirements 14.1-14.11).

```python
@dataclass(frozen=True)
class CheckResult:
    ok: bool; reasons: tuple[str, ...]
    gaussians: int | None; sh_degree: int | None; sha256: str; size_bytes: int
    missing: tuple[str, ...]          # required properties found missing (14.2)

def missing_properties(names: Sequence[str]) -> tuple[str, ...]   # pure, see Key Algorithms
def check_splat(clean: Path, scene_sparse0: Path, s: CheckSettings,
                kdtree_factory: KDTreeFactory) -> CheckResult
```

### `pipeline/child.py`

The entry point of the clean and check child processes (Requirements 13.11, 13.16, 14.10,
14.11).

```python
def peak_rss_bytes() -> int        # ru_maxrss: bytes on darwin, KiB elsewhere (x 1024)
def main(argv: Sequence[str]) -> int
    # python -m pipeline.child {clean|check} <run_root> [--simulated]
    # writes reports/<step>.json itself; exit 0 = success, 1 = Stage_Error recorded, 70 = other error
```

The child gets the Run_Folder path from the parent. That path was built from the
Commit_Name. The child holds no Modal client and imports nothing from `infra/`.

### `pipeline/run.py`

Orchestration, reuse and status (Requirements 1, 2, 9.1-9.5, 10.6, 11.1, 11.6, 11.8, 11.9, 15).

```python
@dataclass(frozen=True)
class RunRequest:
    video: Path; video_arg: str; commit_name: str; until: Literal["cameras"] | None

@dataclass(frozen=True)
class RunOutcome:
    exit_code: Literal[0, 1, 2, 3]; stdout: tuple[str, ...]; stderr: tuple[str, ...]

class FolderState(Enum):
    EMPTY = "empty"; CAMERAS_DONE = "cameras_done"; REDO = "redo"

def folder_state(paths: RunPaths, sha: str) -> FolderState   # raises UsageError (2.7)
def cameras_complete(paths: RunPaths, sha: str) -> bool      # the three conditions of 2.5
def new_run_id(existing: Collection[str], now: datetime, token: str) -> str
def run_commit(req: RunRequest, *, outputs_root: Path, tools: Tools, settings: Settings,
               env: Mapping[str, str], clock: Callable[[], float] = time.monotonic) -> RunOutcome
```

### `pipeline/cli.py`

```python
def main(argv: Sequence[str] | None = None) -> int
def build_parser() -> argparse.ArgumentParser   # prog "revenant", subcommand "commit"
def real_tools() -> Tools                       # modal_factory imports infra.modal.client lazily
```

`argparse` prints the usage line and exits 2 for a missing argument or an `--until` value other
than `cameras` (1.8). `main` then validates the name (1.3) and the video path (1.4) before it
creates any folder. It calls `run_commit(env=os.environ)`, prints the outcome's lines and
returns its exit code.

### `infra/modal/pins.py`

Plain data. It imports nothing but `typing`, so CPU tests can read it (Requirement 10.8). See
the Modal side for values.

### `infra/modal/app.py`

The Modal_App (Requirements 9.6, 9.7, 10.1-10.7, 11.2-11.5, 11.7, 11.10, 11.11). The first
statements are:

```python
import os
from pipeline.spend_gate import require_approved
if os.environ.get("MODAL_IS_REMOTE") != "1":
    require_approved(os.environ)        # raises SpendNotApproved before `import modal`
import modal  # noqa: E402
```

After that come the image, `app = modal.App("revenant-recon")`, `runs_volume` and one function:

```python
@app.function(image=train_image, gpu="H100", volumes={"/vol": runs_volume},
              timeout=3600, retries=0, max_containers=1, cpu=4.0, memory=32768)
def train(commit_name: str, run_id: str, settings: dict) -> dict:
    """Validates both ids, reloads the volume, trains runs/<commit>/<run_id>/scene, writes
    splat/trained.ply and train.json there, commits the volume and returns
    {"sha256", "report", "volume_path"}."""
```

### `infra/modal/client.py`

The real `ModalTool` (Requirements 10.1, 11.1, 11.6). It imports `infra.modal.app` inside its
constructor, so the gate in `app.py` runs a second time.

```python
class ModalClient:
    simulated = False
    def upload_scene(self, scene: Path, commit_name: str, run_id: str) -> None
        # runs_volume.batch_upload(): put_directory(scene/images, .../scene/images),
        #                             put_directory(scene/sparse/0, .../scene/sparse/0)
    def train(self, commit_name: str, run_id: str, settings: dict) -> TrainCallResult
        # with modal.enable_output(), app.run(): train.remote(commit_name, run_id, settings)
    def download_splat(self, commit_name: str, run_id: str, out: BinaryIO) -> None
        # for chunk in runs_volume.read_file(f"runs/{commit}/{run_id}/splat/trained.ply"): out.write(chunk)
```

`app.run()` starts an ephemeral app from the module's `App` object. The CLI therefore needs no
deployed app and no `modal run` or `modal deploy`. Images are built on first use and cached
by Modal from then on.

### `infra/modal/trainer.py`

The gsplat training loop. torch and gsplat are imported inside `train_scene` and the strategy
subclass factory. Everything else is pure Python and numpy, and has CPU tests.

```python
@dataclass(frozen=True)
class TrainPlan:
    steps: int; time_budget_s: float; sh_degree: int; sh_interval: int
    l1_weight: float; ssim_weight: float
    densify_start: int; densify_every: int; densify_end: int
    reset_every: int; reset_opacity: float; reset_steps: tuple[int, ...]
    gaussian_cap: int; extent: float; lrs: dict[str, float]; seed: int

def densification_end(steps: int) -> int                   # min(15_000, floor(0.9 * steps))
def reset_schedule(steps: int, every: int, densify_end: int) -> tuple[int, ...]
def sh_degree_at(step: int, interval: int, max_degree: int) -> int
def position_lr(step: int, steps: int, base: float, extent: float, final_share: float) -> float
def should_stop(elapsed_s: float, budget_s: float) -> bool  # elapsed >= budget
def limit_growth(score: np.ndarray, candidates: np.ndarray, allowed: int) -> np.ndarray
def finalize_gaussians(raw: dict[str, np.ndarray], sh_degree: int) -> tuple[GaussianArrays, int]
    # normalise quaternions in float64, cast to float32, drop rows with any non-finite value
def make_plan(settings: dict, scene: TrainingScene) -> TrainPlan
def train_scene(scene_dir: Path, out_ply: Path, plan: TrainPlan, log: Callable[[str], None], *,
                prior_info: dict | None = None) -> dict
```

With `--priors depth` or `--priors walls`, run the optional `revenant-geometry` Modal app
before the trainer. The depth function fits per-frame MoGe estimates to observed COLMAP points
and writes an atomic archive in the training run's `geometry/` folder. The wall function tests
planar depths using separate groups of source views and writes an archive only when it accepts
an update. The trainer consumes the archive identified by the current call's result, uses a bounded
sample for initialization, and adds a fading rendered log-depth loss only on frames with targets.
Diff re-training chooses the mode actually used by the older commit (11.12–11.15).

## Data Models

### Settings (`pipeline/settings.py`)

```python
GAUSSIAN_CAP = 3_000_000  # proposed, unmeasured; ~0.75 GB at SH 3 so an 8 GB Mac can clean it

@dataclass(frozen=True)
class ProbeSettings:
    max_duration_s: float = 60.0          # reported by earlier work
    tool_timeout_s: float = 1200.0        # reported by earlier work

@dataclass(frozen=True)
class FrameSettings:
    frame_cap: int = 150                  # reported by earlier work ("default"; 120 fast, 200 quality)
    windows_per_second: int = 4           # reported by earlier work
    scoring_width: int = 320              # reported by earlier work
    max_saved_edge: int = 1600            # reported by earlier work
    min_selected: int = 20                # reported by earlier work (fewest placed frames)
    jpeg_quality: int = 95                # reported by earlier work (its frame JPEGs)
    tool_timeout_s: float = 1200.0        # reported by earlier work

@dataclass(frozen=True)
class CameraSettings:
    colmap_version: str = "4.2.1"         # tech.md
    camera_model: str = "OPENCV"          # reported by earlier work
    sequential_overlap: int = 15          # reported by earlier work (25 for quality)
    tool_timeout_s: float = 1200.0        # reported by earlier work
    tie_points: int = 30                  # reported by earlier work
    min_kept: int = 20                    # reported by earlier work
    min_kept_share: float = 0.5           # user request
    pose_tolerance: float = 1e-6          # Requirement 8.4

@dataclass(frozen=True)
class TrainSettings:
    steps: int = 15_000                   # reported by earlier work ("default" preset)
    gpu: str = "H100"                     # reported by earlier work (6.6 min vs 18.7 min on A10)
    time_budget_s: float = 3300.0         # proposed, unmeasured (earlier work used 3300 / 3550)
    function_timeout_s: int = 3600        # proposed, unmeasured
    sh_degree: int = 3                    # Requirement 11.5
    sh_interval: int = 1000               # reported by earlier work
    l1_weight: float = 0.8                # reported by earlier work (L1 + 0.2 SSIM)
    ssim_weight: float = 0.2              # reported by earlier work
    densify_start: int = 500              # reported by earlier work
    densify_every: int = 100              # reported by earlier work
    densify_end_max: int = 15_000         # reported by earlier work
    densify_end_share: float = 0.9        # reported by earlier work
    reset_every: int = 3000               # reported by earlier work
    reset_opacity: float = 0.01           # proposed, unmeasured (2 x prune opacity 0.005)
    gaussian_cap: int = GAUSSIAN_CAP
    lr_means: float = 1.6e-4              # reported by earlier work, times the scene extent
    lr_means_final_share: float = 0.01    # reported by earlier work
    lr_scales: float = 5e-3               # gsplat simple_trainer default, unmeasured here
    lr_quats: float = 1e-3                # gsplat simple_trainer default, unmeasured here
    lr_opacities: float = 5e-2            # gsplat simple_trainer default, unmeasured here
    lr_sh0: float = 2.5e-3                # gsplat simple_trainer default, unmeasured here
    lr_shn: float = 2.5e-3 / 20           # gsplat simple_trainer default, unmeasured here
    extent_outlier_factor: float = 5.0    # reported by earlier work
    extent_margin: float = 1.1            # reported by earlier work
    seed: int = 0                         # proposed

@dataclass(frozen=True)
class CleanSettings:
    opacity_cut: float = 0.005            # reported by earlier work (0.05 thinned a room)
    neighbours: int = 8                   # reported by earlier work
    isolation_factor: float = 8.0         # reported by earlier work
    guard_min_count: int = 8              # reported by earlier work
    guard_share: float = 0.10             # reported by earlier work
    cell_edge_factor: float = 2.0         # proposed, unmeasured
    max_removed_share: float = 0.70       # reported by earlier work
    gaussian_cap: int = GAUSSIAN_CAP
    chunk: int = 262_144                  # proposed, unmeasured
    memory_budget_bytes: int = 1_500_000_000  # proposed, unmeasured

@dataclass(frozen=True)
class CheckSettings:
    min_gaussians: int = 50_000           # proposed, unmeasured; reset after the first desk run
    rot_zero_norm: float = 1e-8           # proposed, unmeasured
    position_rel_tol: float = 1e-6        # Requirement 14.5
    gaussian_cap: int = GAUSSIAN_CAP
    chunk: int = 262_144                  # proposed, unmeasured
    memory_budget_bytes: int = 1_500_000_000  # proposed, unmeasured

@dataclass(frozen=True)
class Settings:
    probe: ProbeSettings = ProbeSettings(); frames: FrameSettings = FrameSettings()
    cameras: CameraSettings = CameraSettings(); train: TrainSettings = TrainSettings()
    clean: CleanSettings = CleanSettings(); check: CheckSettings = CheckSettings()
```

### Step_Report (`reports/<step>.json`)

```python
@dataclass
class StepReport:
    step: str                         # frames | cameras | train | clean | check
    status: Literal["success", "failed"]
    completed: bool                   # cameras only: the Scene_Folder passed criteria 8.1, 8.2, 8.4
    simulated: bool
    video_sha256: str
    started_at: str                   # ISO 8601 UTC
    seconds: float                    # wall clock, >= 0
    inputs: dict                      # file names relative to the Run_Folder, counts in
    settings: dict                    # settings_dict of the step's dataclass
    counts: dict                      # step-specific, listed per requirement
    versions: dict                    # {"ffmpeg": "...", "ffprobe": "...", "colmap": "4.2.1", ...}
    commands: list[dict]              # cameras: {command, options, exit_code, seconds, placed}
    error: dict | None                # {"stage", "description", "advice"} or {"stage", "type", "description"}
    peak_rss_bytes: int | None        # clean and check (13.16, 14.11)
    memory_budget_bytes: int | None
```

Fields per step:

- **frames**: `probe` {duration_s, width, height, fps, rotation, raw_rotation}, `decoded`,
  `windows`, `selected`, `picks` [{index, name, blur_score}], and `frame_cap`, `scoring_width`
  and `max_saved_edge` under `settings` (3.1, 4.10).
- **cameras**: `commands`, `models` (Placed_Image count per model), `mapper_used`,
  `fallback` {failed_command, exit_code} or null, and `solve_check` {groups, sizes, kept,
  dropped, dropped_names}. Then `scene_images` and `scene_points3d` (5.4, 5.5, 5.8, 7.8, 8.3).
- **train**: the Trainer's report (11.7) plus `run_id`, `sha256` and `downloaded_sha256`.
- **clean**: the `CleanCounts` fields, the settings used, `peak_rss_bytes` and
  `memory_budget_bytes` (13.8, 13.16).
- **check**: `ok`, `reasons`, `gaussians`, `sh_degree`, `sha256`, `size_bytes` and
  `peak_rss_bytes` (14.11).

### Report (`report.json`)

A `completed` run, written atomically. Times and counts are invented for illustration and are
not measured:

```json
{
  "commit_name": "desk-1",
  "video_name": "IMG_0420.MOV",
  "video_sha256": "9f2c…64 lowercase hex…",
  "status": "completed",
  "failure": null,
  "simulated": false,
  "run_id": "20261120-101500-a1b2c3",
  "run_ids": ["20261120-101500-a1b2c3"],
  "duration_s": 41.7,
  "decoded_frames": 1251,
  "selected_frames": 150,
  "placed_images": 148,
  "kept_images": 146,
  "trained_gaussians": 1834221,
  "cleaned_gaussians": 1790012,
  "steps": {
    "frames":  {"ran": true,  "reused": false, "seconds": 38.2},
    "cameras": {"ran": true,  "reused": false, "seconds": 412.9},
    "train":   {"ran": true,  "reused": false, "seconds": 655.0},
    "clean":   {"ran": true,  "reused": false, "seconds": 44.1},
    "check":   {"ran": true,  "reused": false, "seconds": 9.6}
  },
  "artifact": {
    "kind": "gaussian_ply",
    "path": "splat/clean.ply",
    "sha256": "…",
    "size_bytes": 444520117,
    "gaussians": 1790012,
    "sh_degree": 3
  },
  "started_at": "2026-11-20T10:00:02Z",
  "finished_at": "2026-11-20T10:19:03Z"
}
```

Rules:

- While a run is in progress the Report has `"status": null`. It is first written right after
  the SHA-256 is computed and before the frames step (2.4). It is written again when the run
  ends. A process that is killed leaves `null`, which a reader treats as "interrupted".
- A step that did not run has `{"ran": false, "reused": false, "seconds": null}`, and its
  counts are `null`, never 0 (15.3). A reused step has `{"ran": false, "reused": true,
  "seconds": null}`. Its counts are copied from its reused Step_Report.
- `failure` is `{"stage", "description"}` for `failed` (15.4, 15.9), else `null`.
- `run_ids` carries every earlier run id of this Commit_Name forward from the previous Report.
  `new_run_id` uses it to keep run ids unique (10.6).

### COLMAP model arrays (`pipeline/colmap_io.py`)

Structure of arrays. Each array keeps the file's record order, and each dtype matches COLMAP
4.2.1's binary type.

```python
@dataclass
class Cameras:
    ids: np.ndarray          # (C,) uint32
    model_ids: np.ndarray    # (C,) int32
    widths: np.ndarray       # (C,) uint64
    heights: np.ndarray      # (C,) uint64
    params: list[np.ndarray] # C arrays of float64, length fixed by the model id

@dataclass
class Images:
    ids: np.ndarray          # (I,) uint32
    qvec: np.ndarray         # (I, 4) float64, cam_from_world rotation (w, x, y, z)
    tvec: np.ndarray         # (I, 3) float64
    camera_ids: np.ndarray   # (I,) uint32
    names: list[str]         # UTF-8, no NUL
    p2d_offsets: np.ndarray  # (I + 1,) int64 into the flat 2D point arrays
    p2d_xy: np.ndarray       # (M, 2) float64
    p2d_point3d: np.ndarray  # (M,) uint64, INVALID_POINT3D = no 3D point

@dataclass
class Points3D:
    ids: np.ndarray          # (P,) uint64
    xyz: np.ndarray          # (P, 3) float64
    rgb: np.ndarray          # (P, 3) uint8
    error: np.ndarray        # (P,) float64
    track_offsets: np.ndarray  # (P + 1,) int64
    track_image: np.ndarray    # (T,) uint32
    track_p2d: np.ndarray      # (T,) uint32

@dataclass
class Rig:
    rig_id: int                                  # uint32
    ref_sensor: tuple[int, int] | None           # (type int32, id uint32)
    sensors: list[tuple[int, int, np.ndarray | None]]  # (type, id, 7 float64 pose or None)

@dataclass
class Frames:
    ids: np.ndarray           # (F,) uint32
    rig_ids: np.ndarray       # (F,) uint32
    rig_from_world: np.ndarray  # (F, 7) float64 (qw, qx, qy, qz, tx, ty, tz)
    data_offsets: np.ndarray  # (F + 1,) int64
    data_sensor_type: np.ndarray  # (D,) int32
    data_sensor_id: np.ndarray    # (D,) uint32
    data_id: np.ndarray           # (D,) uint64 (the image id for camera sensors)

@dataclass
class ColmapModel:
    cameras: Cameras; images: Images; points3d: Points3D
    rigs: list[Rig] | None    # None when rigs.bin is absent
    frames: Frames | None     # None when frames.bin is absent

@dataclass(frozen=True)
class ModelCounts:
    images: int; points3d: int
```

Equality for Requirement 6.3 compares ids, names and orders directly, and compares every
float through `.view(np.uint64)`, so NaN payloads and −0.0 count as bit-identical.

### Gaussian arrays (`pipeline/splat_ply.py`)

```python
@dataclass
class GaussianArrays:
    sh_degree: int                 # 0..3
    positions: np.ndarray          # (N, 3) float32  x y z
    normals: np.ndarray | None     # (N, 3) float32  nx ny nz, or None
    f_dc: np.ndarray               # (N, 3) float32
    f_rest: np.ndarray             # (N, 3, K) float32, K = (d+1)^2 - 1; [:, c, :] is channel c
    opacity: np.ndarray            # (N,) float32, logit
    scales: np.ndarray             # (N, 3) float32, log
    rotations: np.ndarray          # (N, 4) float32, (w, x, y, z), not normalised by PLY_IO
    extras: dict[str, np.ndarray]  # name -> (N,) float32, in file order
```

`f_rest[:, c, :]` for c = 0, 1, 2 maps to file columns `f_rest_{cK}..f_rest_{cK+K-1}`. That is
the channel-major order in Requirement 12.1. The Trainer converts gsplat's `shN` (N, K, 3)
with `shN.transpose(1, 2)`.

## Key Algorithms

### Windows and per-window argmax (Requirements 4.1, 4.3-4.6)

```
W = min(frame_cap, floor(duration_s * windows_per_second))   # 0 when the clip is < 0.25 s
N = number of frames received from the pass-1 pipe
bounds[k] = (k * N) // W  for k = 0..W                       # integer maths, no floats
for k in 0..W-1:
    lo, hi = bounds[k], bounds[k+1]
    if lo < hi: pick lo + argmax(scores[lo:hi])               # np.argmax takes the first maximum
```

`bounds` never decreases, so the picks come out in strictly increasing order. Window k covers
exactly `[floor(kN/W), floor((k+1)N/W))`. When N < W, some windows are empty and yield nothing.
The output has at most W ≤ frame_cap entries and at most one per window. Scores are kept for
every frame (8 bytes each), and frames are not.

### Laplacian variance (Requirement 4.2)

The pass-1 frame is ffmpeg's `gray` (luma) output at the scoring size. It is converted to
float64 and turned upright:

```
L = g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:] - 4 * g[1:-1, 1:-1]   # valid region only
blur_score = L.var()    # population variance (ddof = 0); 0.0 when either side < 3 px
```

The 4-neighbour kernel is symmetric under 90° turns, so the score does not depend on the
rotation step. The step is still applied, which keeps the code path the same as for saved
frames.

### Sizes and rotation (Requirements 3.1, 4.2, 4.7, 4.8)

```
upright (Wu, Hu) = (w, h) if rotation in {0, 180} else (h, w)
scoring: sw = 320; sh = max(1, round(320 * Hu / Wu)); ask ffmpeg for (sw, sh) turned back to stored orientation
saved:   if max(Wu, Hu) <= 1600: (Wu, Hu) unchanged (never enlarged)
         else s = 1600 / max(Wu, Hu); long edge = 1600 exactly; short edge = round(short * s)
upright frame = np.rot90(stored_frame, k = rotation // 90)    # counter-clockwise turns
```

`round` keeps the aspect ratio within 1 px. Pass 2 asks ffmpeg for the saved size in stored
orientation (width and height swapped for 90° and 270°) with Lanczos scaling, then turns the
frame upright in numpy. The grey copy is `equalize(to_grey(upright_rgb))`:

```
grey  = round(0.299 R + 0.587 G + 0.114 B)
hist  = bincount(grey, 256); cdf = cumsum(hist); cmin = first non-zero cdf; n = grey.size
lut   = identity if n == cmin else round((cdf - cmin) * 255 / (n - cmin)) clipped to 0..255
```

### Groups by union-find (Requirements 7.1-7.3)

Pair counts are computed from tracks, not by testing every pair of images against every
point:

```
for each 3D point p:
    imgs_p = sorted unique image indices in p's track     # several observations in one image count once
emit pairs: group points by len(imgs_p) = L >= 2; stack them as an (n_L, L) matrix;
            for (a, b) in triu_indices(L, 1): pair codes = imgs[:, a] * I + imgs[:, b]
shared = bincount(all pair codes, minlength = I*I).reshape(I, I); shared += shared.T
```

The cost is Σ_p L_p², with I ≤ 200 images and L_p usually below 20. The I×I matrix holds at
most 40,000 int32 entries. Union-find with path halving and union by size runs over pairs
with `shared[a, b] >= 30`, a < b. Each Placed_Image lands in exactly one Group, and an image
with no Tie is a Group of one.

Largest_Group: sort Groups by (−image count, −distinct 3D points observed by the Group, lowest
image id in the Group) and take the first.

### Model rewrite after dropping images (Requirements 7.4-7.6)

`drop_images(model, keep_ids)`:

1. **Images**: keep the records whose id is in `keep_ids`, in their original order, with their
   2D points as they are.
2. **Tracks**: remove the elements whose image is dropped, keeping order. A point whose track
   becomes empty is deleted. Points with at least one kept observation keep their id, xyz,
   rgb, error and remaining track unchanged.
3. **2D links**: a kept image's 2D point that referred to a deleted point becomes
   `INVALID_POINT3D`. Others are untouched. The kept images' own observations never pointed at
   dropped images, so those links stay consistent.
4. **Frames** (when `frames.bin` exists): remove data ids of camera type whose `data_id` is a
   dropped image. Delete frames left with no data id. **Rigs** stay as they are.
5. `validate_links` runs before writing (6.7).

When every image is kept, the function returns the model unchanged (7.6), and
`apply_solve_check` writes it to `colmap/solved/` byte for byte.

### COLMAP 4.2.1 binary layouts (Requirements 6.1-6.5)

All values are little-endian, with no padding.

| File | Layout |
|---|---|
| `cameras.bin` | `u64 n`; n × (`u32 camera_id`, `i32 model_id`, `u64 width`, `u64 height`, `f64 params[num_params(model_id)]`) |
| `images.bin` | `u64 n`; n × (`u32 image_id`, `f64 qw qx qy qz`, `f64 tx ty tz`, `u32 camera_id`, name bytes + `\0`, `u64 m`, m × (`f64 x`, `f64 y`, `u64 point3D_id`)) |
| `points3D.bin` | `u64 n`; n × (`u64 point3D_id`, `f64 x y z`, `u8 r g b`, `f64 error`, `u64 t`, t × (`u32 image_id`, `u32 point2D_idx`)) |
| `rigs.bin` (4.x) | `u64 n`; n × (`u32 rig_id`, `u32 num_sensors`, [if > 0: `i32 ref_type`, `u32 ref_id`], (num_sensors − 1) × (`i32 type`, `u32 id`, `u8 has_pose`, [if 1: `f64 qw qx qy qz tx ty tz`])) |
| `frames.bin` (4.x) | `u64 n`; n × (`u32 frame_id`, `u32 rig_id`, `f64 qw qx qy qz tx ty tz`, `u32 d`, d × (`i32 sensor_type`, `u32 sensor_id`, `u64 data_id`)) |

What 4.x changes: `images.bin`, `cameras.bin` and `points3D.bin` keep the 3.x layout. COLMAP
4.2.1 writes all five files from mappers and from `image_undistorter`. A folder with only the
three classic files still loads, through the legacy path (one rig per camera, one frame per
image). Our writer writes `rigs.bin` and `frames.bin` exactly when the model has them, so
every model we rewrite stays readable by COLMAP and keeps its frames consistent with its
images. The camera sensor type value (`CAMERA = 0` in `SensorType`) is checked against
`sensor/rig.h` at `bd1fcf6` before the tasks begin.

Reading is a bounds-checked cursor over `path.read_bytes()`. The fixed-size parts of each
record use `np.frombuffer` with a structured dtype, for example the 2D points as
`[('x','<f8'),('y','<f8'),('id','<u8')]`. Every read checks the remaining length first:

- A short file raises `ColmapFormatError(path, "expected at least E bytes, file has A")`.
- Bytes left over after the declared records raise `"expected E bytes, file has A"`.
- A missing file raises naming the path.

No partial model is returned (6.5). An unknown model id raises with the file, camera id and
model id (6.6). The writer emits the same layout from the arrays in their stored order, so
read → write → read is the identity, and write → read → write gives the same bytes (6.3, 6.4).

### COLMAP commands (Requirements 5.1-5.6, 5.10, 8.1)

All paths are absolute and inside the Run_Folder. Each call has its own log file and a
1200 s timeout.

```
colmap -h                                                      # first line must match COLMAP 4.2.1
colmap feature_extractor   --database_path colmap/database.db --image_path match
                           --ImageReader.single_camera 1 --ImageReader.camera_model OPENCV
                           --FeatureExtraction.use_gpu 0
colmap sequential_matcher  --database_path colmap/database.db
                           --SequentialMatching.overlap 15 --FeatureMatching.use_gpu 0
colmap view_graph_calibrator --database_path colmap/database.db
colmap global_mapper       --database_path colmap/database.db --image_path frames
                           --output_path colmap/sparse
# fallback, only after a non-timeout failure of the calibrator or global_mapper,
# or no model with >= 1 Placed_Image:
colmap mapper              --database_path colmap/database.db --image_path frames
                           --output_path colmap/sparse_mapper
# after the Solve_Check passes:
colmap image_undistorter   --image_path frames --input_path colmap/solved
                           --output_path colmap/undistorted --output_type COLMAP
```

Features come from the grey copies in `match/`. The mappers get `--image_path frames`, because
they read that folder only to colour the 3D points, and the names are the same. This way the
SfM points carry real colours, which the Trainer uses to initialise the Gaussians. Each mapper
gets an empty output folder, created just before it runs.

Model choice (5.5): read `read_counts` for every numbered subfolder of the folder written by
the last mapper. Pick by (most images, most 3D points, lowest index).

Move to `scene/` (8.1, 8.2):

```
reset_dir(scene)
os.replace(colmap/undistorted/images, scene/images)            # same filesystem: rename
mkdir scene/sparse/0
for f in colmap/undistorted/sparse/*.bin: os.replace(f, scene/sparse/0/f.name)
```

`stereo/` and the scripts stay in `colmap/undistorted/`. Then `scene_problems` reads
`scene/sparse/0` with Model_IO and checks four things:

- Every camera is `PINHOLE` (id 1). A `SIMPLE_PINHOLE` camera never occurs here, because
  4.2.1's `UndistortCamera` always writes `PINHOLE`. Model_IO reports any other id as an error.
- The three name sets are equal: the files in `scene/images`, the image names in the model,
  and the images the Solve_Check kept.
- Each image's qvec and tvec differ from `colmap/solved` by at most 1e-6 per component.
- Each image's pixel size equals its camera's width and height. Pillow reads only the header
  for this.

### Splat_PLY header and chunked IO (Requirements 12.1-12.6, 13.12, 13.14, 14.11)

Header parsing reads at most 64 KiB, line by line, as ASCII:

```
line 1 == "ply"                                     else 12.4 "not a PLY header"
"format binary_little_endian 1.0"                   else 12.4 "format <x> is not binary_little_endian"
"comment …" / "obj_info …" are skipped
"element <name> <count>" ; "property <type> <name>" belongs to the last element
"end_header" ends the header; body_offset = byte after its "\n"
no "element vertex"                                 -> 12.4 "no vertex element"
an element other than vertex                        -> PlyFormatError naming it (Open decision 6)
```

`layout_problems` walks the vertex properties against the expected sequence:

- `x y z`, then optional `nx ny nz`, then `f_dc_0..2`.
- `f_rest_i` for consecutive i from 0. The count must be 0, 9, 24 or 45, and the SH degree
  follows from it.
- `opacity scale_0..2 rot_0..3`, then extras.

It returns every fault: a missing name, a type other than `float`/`float32`, an out-of-order
name, or a wrong `f_rest` count. `read_layout` raises the first one (12.5). Extras may not use
a standard name, and may not match `^(f_dc|f_rest|scale|rot)_\d+$`.

Chunked reading opens the file once, seeks to `body_offset` and reuses one buffer:

```
buf = np.empty((chunk, P), '<f4')
for start in range(0, N, chunk):
    n = min(chunk, N - start)
    got = f.readinto(memoryview(buf)[:n * P * 4])   # no np.memmap: mapped pages count toward RSS
    if got < n * P * 4: raise 12.6 (expected N*P*4 bytes after the header, got …)
    yield start, buf[:n]
```

A short body raises before any rows are returned when the size known from `os.fstat` is too
small, and otherwise at the chunk where it falls short. `read_splat` checks the size up front,
so it never returns partial arrays. Writing streams the header and then each chunk's rows
through `atomic_open`, so a partial file never sits at the final name (12.7). Values are moved
as raw float32, so NaN payloads survive (12.3).

### Cleanup (Requirements 13.1-13.10, 13.12-13.15, 13.17-13.18)

Pass A reads the header. If `vertex_count > gaussian_cap`, it raises 13.17 before reading any
vertex data. It then streams the rows in chunks and keeps, for the whole splat, only three
arrays (13.12):

```
finite[i]    = all(isfinite(row i))                 # every property, normals and extras included (13.1)
positions    = rows[:, x..z] for finite rows        # float32 (F, 3)
alpha        = sigmoid(float64(opacity)) for finite rows
```

If there are fewer than 9 finite Gaussians, it raises 13.10. Otherwise:

```
tree  = kdtree_factory(positions)                   # scipy cKDTree in real runs
for each chunk of <= chunk positions:               # 13.13
    d, _ = tree.query(chunk_positions, k = 9)        # includes the point itself at distance 0
    mean8[chunk] = d.sum(axis = 1) / 8
med   = median(mean8)
isolated = mean8 > 8 * med                          # strictly greater (13.3)
faint    = alpha < 0.005                            # strictly below; 0.005 is kept (13.2)
edge  = 2 * med
cell  = floor(positions / edge) as int64 triples    # grid anchored at the origin
                                                    # if edge == 0: cell = the exact position
keys, inverse = unique(cell, axis = 0, return_inverse = True)
count = bincount(inverse); paint = bincount(inverse, alpha)
faint_paint = bincount(inverse, alpha * faint)
guarded_cell = (count >= 8) & (faint_paint > 0.10 * paint)
guarded = faint & guarded_cell[inverse]             # 13.4
```

Why `sum / 8` is exact: cKDTree returns the 9 smallest distances, and the point itself is at
distance 0. If the point is in the result, the other 8 distances sum to the same total. If it
is not, at least 9 points sit at distance 0, so every returned distance is 0 and the mean is
0 either way. Duplicate positions therefore need no special handling.

Removal and rule-ordered counting (13.5, 13.8). Each removed Gaussian is counted under the
first rule that removes it:

```
r1 = ~finite
r2 = finite & faint & ~guarded
r3 = finite & ~r2 & isolated              # guarded Gaussians can still be removed here
r4 = remaining centres inside fewer than two training camera frames
keep = ~(r1 | r2 | r3 | r4)
guard_kept = keep & guarded
removed_share = (N - keep.sum()) / N
```

For `r4`, project batches no larger than `chunk` into the matching training scene. A centre
counts when it is in front of the camera and lands in `[0, width) × [0, height)`. Stop counting
it once it reaches the threshold. The check uses camera bounds and leaves occlusion to the diff's
depth renders. `outside_capture` records the rule's removal count.

No rule looks at distance from the origin, the scene centre or the cameras. If
`removed_share > 0.70`, it raises 13.6 and writes nothing. Otherwise pass B streams the rows
again and writes the kept rows of each chunk, in order, through `write_rows`, with the same
property names and a header count of `keep.sum()` (13.7, 13.14).

Every quantity is a per-point function of the positions, opacities, scene statistics or camera
coverage. Each is independent of how the rows were split into chunks, so the output bytes and
counts are the same for every chunk size (13.15).

Memory at the cap, estimated and not measured: positions 36 MB, alpha 24 MB, flags 9 MB,
mean8 24 MB, cKDTree about 150 MB (a float64 copy plus indices and nodes), query results per
chunk 38 MB, cell triples 72 MB plus about 100 MB for the `unique` sort, a 62 MB read buffer,
and about 100 MB for the interpreter with numpy and scipy. That totals roughly 0.6 GB against
the 1.5 GB budget.

### Splat check and the untrained-point-cloud test (Requirements 14.1-14.9, 14.11)

One pass over `splat/clean.ply` hashes exactly the bytes it reads. It hashes the header bytes,
then each body chunk, then confirms EOF. Size and SHA-256 therefore come from the checked
bytes (14.7). The pass collects every reason before it decides:

1. **File reasons (14.8):** a missing file, 0 bytes, not binary little-endian, or a body that
   is shorter or longer than `vertex_count × row_bytes`.
2. **Layout reasons (14.1, 14.2):** `missing_properties(names)` plus `layout_problems`. When a
   required property is missing, value checks are skipped and the reasons say so.
3. **Value reasons (14.3):** the count of Gaussians with a non-finite required property, or
   with ‖rot‖ < 1e-8, and the 0-based index of the first one.
4. **Count reason (14.4):** `vertex_count < 50,000`.
5. **Untrained point cloud (14.5, 14.9):** read `scene/sparse/0` with Model_IO. If that fails,
   add "the untrained-point-cloud check could not run". Otherwise build a tree on
   `xyz.astype(float32).astype(float64)`. For each chunk of result positions r, compute
   `t = 1e-6 * max(1, |r|)` per axis and query
   `tree.query_ball_point(r, r = t.max(axis=1), p = inf)`. Then confirm one candidate q with
   `|r_a − q_a| ≤ t_a` on every axis. At the first position with no such q, the result is
   trained, and the remaining chunks skip this query. If every position matches, add
   "untrained point cloud". The per-axis tolerance uses the result's own coordinate.

`missing_properties` (14.2) works on the set of names present:

```
idx = {i for name "f_rest_i" present}
c   = 0 if not idx else min(v in {9, 24, 45} with v > max(idx)); if max(idx) >= 45: c = 45
d   = {0: 0, 9: 1, 24: 2, 45: 3}[c]
missing = [n for n in standard_names(d, normals=False) if n not in present]   # in standard order
```

Removing any one `f_rest_j` from a degree-d file leaves max(idx) equal to 3((d+1)²−1)−1, or
one less when j was the last index. The smallest valid count above that is still the
original. So exactly the removed name is reported. The other required names are found
missing by plain set difference, whatever the property order.

### Opacity reset, densification end and the Gaussian cap (Requirements 11.3, 11.11)

```
densify_end = min(15_000, floor(0.9 * steps))
reset_steps = [s for s in range(3000, steps, 3000) if s < densify_end]   # 15k steps: 3000, 6000, 9000, 12000
```

The strategy is `CappedDefaultStrategy(DefaultStrategy)` with `refine_start_iter=500`,
`refine_every=100`, `refine_stop_iter=densify_end`, `reset_every=3000`, `prune_opa=0.005` and
`absgrad=False`. `reset_every` stays at 3000 because gsplat 1.5.3's `_prune_gs` prunes
oversized Gaussians only when `step > reset_every`. Its built-in reset is dead code in 1.5.3,
and the Trainer asserts `gsplat.__version__ == "1.5.3"`, so it cannot start running unnoticed.
After `strategy.step_post_backward(...)` at step s, the loop does:

```
if s in reset_steps: gsplat.strategy.ops.reset_opa(params, optimizers, state, value = 0.01); record s
```

`CappedDefaultStrategy._grow_gs` builds the same `is_dupli` and `is_split` masks as 1.5.3,
with code adapted from gsplat (Apache-2.0, attributed in the file). Then:

```
allowed = cap - n
if allowed <= 0: return 0, 0                                     # record cap_reached_step once
cand = is_dupli | is_split
if cand.sum() > allowed:
    keep = limit_growth(grad_score, cand, allowed)               # the `allowed` highest scores, ties by lower index
    is_dupli &= keep; is_split &= keep
duplicate(...); split(...)                                       # each adds exactly one net Gaussian
```

Each duplicate or split adds one net Gaussian, so the count never passes the cap. If the SfM
points alone exceed the cap, a seeded random subset of `cap` points is used at initialisation.

### Time budget (Requirement 11.4)

```
t0 = monotonic()                      # just before step 0; image loading is outside the budget
for s in range(steps):
    … one step …
    if should_stop(monotonic() - t0, 3300) and s + 1 < steps:
        reached, reason = s + 1, "time budget"; break
else: reached, reason = steps, "training length"
write PLY (finalize_gaussians), sha256, train.json, volume.commit()
```

The function timeout is 3600 s. That leaves at least 300 s, minus the time to load the
images, for writing up to 744 MB, hashing it and committing the volume. Whether 300 s is
enough is unmeasured (see Risks).

### Writing the trained splat (Requirements 11.5, 11.10)

`finalize_gaussians` turns the tensors into numpy arrays and does the following:

1. Normalise each quaternion in float64 and cast it to float32. A zero quaternion becomes NaN.
2. Drop every row with any non-finite value, and count the drops.
3. Assert `|‖rot‖ − 1| ≤ 1e-5` on the rows that remain.

Normals are written as zeros for compatibility with standard 3DGS PLY readers. If no row
remains, it raises and writes nothing.

### Peak memory of a child process (Requirements 13.16, 14.11)

```python
def peak_rss_bytes() -> int:
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(r) if sys.platform == "darwin" else int(r) * 1024   # macOS: bytes; Linux: KiB
```

The child calls this after its work and before it writes its Step_Report. Each step runs in a
fresh `python -m pipeline.child` process, so the figure belongs to that step alone. The budget
is not enforced at run time (Open decision 5). The report records `peak_rss_bytes`,
`memory_budget_bytes` and `over_budget`, and the slow test asserts the bound.

## The Modal Side

### Pins (`infra/modal/pins.py`)

```python
APP_NAME = "revenant-recon"
VOLUME_NAME = "revenant-recon-runs"
VOLUME_MOUNT = "/vol"
PYTHON = "3.11"
BASE_IMAGE = "nvidia/cuda:12.4.1-devel-ubuntu22.04"
BASE_IMAGE_DIGEST = "sha256:da6791294b0b04d7e65d87b7451d6f2390b4d36225ab0701ee7dfec5769829f5"
# Docker Hub manifest list, last updated 2024-04-24, looked up 2026-11-19. Re-verify at the first approved build.
APT_SNAPSHOT = "TODO-verify"           # snapshot.ubuntu.com timestamp, e.g. "20261119T000000Z"
APT_PACKAGES = ("build-essential=12.9ubuntu3",)   # jammy release pocket (packages.ubuntu.com)
TRAIN_REQUIREMENTS = "infra/modal/requirements-train.txt"   # uv pip compile --generate-hashes
TORCH_VERSION = "2.6.0+cu124"
TORCH_INDEX = "https://download.pytorch.org/whl/cu124"
GSPLAT_VERSION = "1.5.3"
GSPLAT_SDIST_SHA256 = "343f080c470e891ba3c697c03bdf0952cb982d1d535fdc24adb23c2cb4fba906"  # PyPI; pip re-checks
CUDA_ARCHS = ("8.0", "8.6", "8.9", "9.0")
BUILD_ENV = {
    "TORCH_CUDA_ARCH_LIST": "8.0;8.6;8.9;9.0", "MAX_JOBS": "8",
    "CC": "gcc", "CXX": "g++",                          # Modal's added Python is built with clang
    "LDSHARED": "gcc -pthread -shared", "LDCXXSHARED": "g++ -pthread -shared",
}
```

`requirements-train.txt` is generated on the Mac at no cost, with network access:

```
uv pip compile infra/modal/requirements-train.in --python-version 3.11 \
  --python-platform x86_64-manylinux_2_28 --generate-hashes --emit-index-url \
  --index-url https://download.pytorch.org/whl/cu124 --extra-index-url https://pypi.org/simple \
  --index-strategy unsafe-best-match -o infra/modal/requirements-train.txt
```

The `.in` file lists `torch==2.6.0+cu124`, `numpy==2.2.6`, `pillow==12.3.0`,
`setuptools==<exact>`, `wheel==<exact>`, `ninja==1.13.2`, and gsplat 1.5.3's runtime
dependencies `jaxtyping` and `rich`, each pinned exactly. gsplat itself is left out because it
is built separately. Every line of the output is `name==version` with `--hash=sha256:…`.

Tests that fail until the TODO items are filled:

- `tests/test_pins.py::test_apt_snapshot_pinned` fails while `APT_SNAPSHOT` is `TODO-verify`.
- `tests/test_pins.py::test_train_requirements_hashed` fails until `requirements-train.txt`
  exists and every requirement line has `==` and a hash.
- `tests/test_pins.py::test_no_todo_markers` fails while any pin value contains `TODO`.

The tasks fill these from public sources (snapshot.ubuntu.com, `uv pip compile`) before
`scripts/check.sh` is required to pass. None of this needs Modal.

### Image layers (`infra/modal/app.py`)

```python
train_image = (
    modal.Image.from_registry(f"{BASE_IMAGE}@{BASE_IMAGE_DIGEST}", add_python=PYTHON)
    .run_commands(                                   # apt from a fixed snapshot: transitive packages are fixed too
        f"printf 'deb https://snapshot.ubuntu.com/ubuntu/{APT_SNAPSHOT} %s main\\n'"
        " jammy jammy-updates jammy-security > /etc/apt/sources.list",  # base libc6 is from -updates
        "apt-get update && apt-get install -y --no-install-recommends " + " ".join(APT_PACKAGES),
        "gcc --version && g++ --version",
    )
    .pip_install_from_requirements(TRAIN_REQUIREMENTS)   # hash-checking mode: every line has a hash
    .run_commands(
        f"printf 'gsplat=={GSPLAT_VERSION} --hash=sha256:{GSPLAT_SDIST_SHA256}\\n' > /tmp/gsplat.txt",
        "pip install --no-build-isolation --no-deps --no-binary gsplat --require-hashes -r /tmp/gsplat.txt",
        env=BUILD_ENV,
    )
    .run_commands(                                   # fail the build, never a job
        "python -c \"import gsplat, gsplat.csrc as c; assert gsplat.__version__ == '1.5.3'; print(c.__file__)\"",
        "test \"$(cuobjdump --list-elf $(python -c 'import gsplat.csrc as c; print(c.__file__)')"
        " | grep -o 'sm_[0-9]*' | sort -u | tr '\\n' ' ')\" = 'sm_80 sm_86 sm_89 sm_90 '",
    )
    .add_local_python_source("pipeline", "infra")    # last: Modal adds local sources at container start
)
```

How the build enforces Requirements 10.2, 10.3 and 10.7:

- pip downloads the sdist, compares its SHA-256 with the pinned hash, and stops before it
  builds anything when they differ. No gsplat is installed (10.7).
- `--no-binary gsplat` forces the sdist, and the build compiles `gsplat.csrc` for exactly the
  four architectures.
- The import line fails the build if the extension is missing. gsplat's JIT fallback is never
  needed at run time.
- The `cuobjdump` line checks that the set of architectures is exactly the four expected (10.3).

### Volume, upload, train, download, run id

1. **Run id** (10.6): `new_run_id` returns `YYYYMMDD-HHMMSS-<6 hex>` (UTC, lowercase), which
   matches `^[a-z0-9][a-z0-9-]{0,63}$`. It draws again if the id is already in the Report's
   `run_ids`. The id is recorded in the Report before the upload.
2. **Clear stale results**: delete `splat/trained.ply` and `splat/clean.ply` in the Run_Folder,
   so a failed train leaves no `trained.ply` (11.8).
3. **Upload** (11.1): `batch_upload()` puts `scene/images/` and `scene/sparse/0/` under
   `runs/<commit>/<run_id>/scene/`. The volume handle comes from
   `modal.Volume.from_name("revenant-recon-runs", create_if_missing=True)`.
4. **Train**: inside `app.run()`, call `train.remote(commit, run_id, settings_dict(train))`.
   The function checks both ids against their patterns, calls `runs_volume.reload()`, builds
   the path from fixed names only, trains, writes `splat/trained.ply` and `train.json`, hashes
   the PLY, calls `runs_volume.commit()` and returns.
5. **Download** (11.6, 11.9): stream `read_file` chunks into `atomic_open(splat/trained.ply)`
   while hashing. If the hash differs from the Trainer's, abort the atomic write, so the temp
   file is unlinked and no `trained.ply` appears. Then raise the 11.9 Stage_Error.
6. **Errors** (11.8): any exception from `train.remote`, including Modal's
   `FunctionTimeoutError` at 3600 s, becomes `StageError("train", f"training run {run_id} failed: …", advice)`.

The gate sits at both ends. `run.py` calls `approved(env)` once, after the cameras step and
before `tools.modal_factory()` (9.1, 9.3). `infra.modal.client` imports `infra.modal.app`,
whose first statements re-check the gate before `import modal` (9.6, 9.7). In a Modal function
container, `MODAL_IS_REMOTE=1` skips the check, because the owner's variable does not exist
there. Credentials come only from Modal's own config (`~/.modal.toml`) or `MODAL_TOKEN_*`
variables. No code reads, logs or reports them (10.5).

Running the app by hand with Modal's own command line uses the module form, so the
`infra.modal` package imports resolve. It goes through the same gate.

## Correctness Properties

*A property is a characteristic or behavior that should hold true across all valid executions of a system-essentially, a formal statement about what the system should do. Properties serve as the bridge between human-readable specifications and machine-verifiable correctness guarantees.*

The properties follow from the prework analysis, after redundant ones were merged. Several
are model-based: the fast implementation is compared with a small, obviously correct
reference written in the test. Criteria that are better served by examples, edge cases,
smoke or integration tests are listed in the Testing Strategy.

### Property 1: Commit names are accepted exactly by the pattern

*For any* string `s`, the CLI accepts `s` as `--name` if and only if `s` matches
`^[a-z0-9][a-z0-9_-]{0,63}$` and does not hold `__`. For every rejected `s`, the exit status is 2 and the bytes
under `outputs/` are unchanged.

**Validates: Requirements 1.3**

### Property 2: Every write stays in the Run_Folder and ignores the video's name

*For any* video file name and folder (including `..`, spaces, dots and non-ASCII characters)
and any valid Commit_Name, a run with Fake_Tools creates, changes or deletes files only under
`outputs/<Commit_Name>/`. Temporary files are included. No created path contains a component
taken from the video path.

**Validates: Requirements 1.7, 2.1**

### Property 3: Atomic writes leave old content or nothing

*For any* previous content (or no file) at a final name, any new content and any failure
injected after k written bytes, the final name afterwards holds either the previous content
or nothing, never a partial file, and no temporary file is left in the folder. When no failure
is injected, the final name holds exactly the new content.

**Validates: Requirements 2.2, 2.3**

### Property 4: Probe parsing normalises what ffprobe reports

*For any* ffprobe JSON with one video stream, a positive finite duration, a positive size, a
frame rate given as `num/den` (with `avg_frame_rate` = `0/0` falling back to `r_frame_rate`)
and a rotation given as side data, as a `rotate` tag or not at all, `parse_probe` returns:

- the duration, the stored width and height, and `num/den` as given;
- a rotation in {0, 90, 180, 270} equal to the side-data value (or the negated tag) rounded to
  the nearest multiple of 90, modulo 360.

**Validates: Requirements 3.1**

### Property 5: Probe validation refuses exactly the bad values

*For any* otherwise valid probe result in which one field is changed, `parse_probe` raises a
Stage_Error with Stage `probe` naming that field if and only if the change makes the field
invalid. A field is invalid when it is missing, non-finite, or ≤ 0, or, for the duration only,
greater than 60 s. A duration of exactly 60.0 s is accepted, and the next float above it is
refused.

**Validates: Requirements 3.3, 3.5**

### Property 6: Frame selection is one argmax per non-empty Window

*For any* score array of length N ≥ 0 (with many equal scores), duration and frame cap,
`select_frames(scores, W)` with `W = min(cap, floor(4 · duration))` has these four properties:

- It equals a reference loop that, for each Window `[floor(kN/W), floor((k+1)N/W))` that is
  not empty, picks the lowest index of the maximum score.
- It has at most `cap` entries.
- No two entries fall in the same Window.
- Its entries are strictly increasing.

**Validates: Requirements 4.1, 4.3, 4.4, 4.5, 4.6**

### Property 7: Blur_Score ignores quarter turns and is zero for flat frames

*For any* uint8 grey frame of at least 3×3 pixels, `laplacian_variance(np.rot90(g, k))` equals
`laplacian_variance(g)` for k = 1, 2, 3, the score is ≥ 0, and a frame with one constant
value scores 0.

**Validates: Requirements 4.2**

### Property 8: Saved frames are upright, capped at 1600 px and never enlarged

*For any* stored size (w, h) from 1 to 8192 px and rotation in {0, 90, 180, 270},
`saved_size` returns the upright size (w, h swapped for 90° and 270°) unchanged when its
longest edge is ≤ 1600. Otherwise it returns a size whose longest edge is exactly 1600 and
whose short edge is within 1 px of the exact aspect ratio. *For any* frame array,
`upright(frame, r)` has that upright shape and maps the stored top-left pixel to the corner
that a counter-clockwise turn of r degrees predicts.

**Validates: Requirements 4.7**

### Property 9: Equalisation keeps size and pixel order

*For any* uint8 grey image, `equalize(g)` has the same shape and dtype, and for any two
pixels, `g[a] ≤ g[b]` implies `equalize(g)[a] ≤ equalize(g)[b]`.

**Validates: Requirements 4.8**

### Property 10: The kept COLMAP_Model follows the tie rules

*For any* list of (model index, Placed_Image count, 3D point count) with at least one model
with ≥ 1 Placed_Image, `pick_model` returns the index that is smallest under the key
(−images, −points, index).

**Validates: Requirements 5.5**

### Property 11: Model_IO round trip preserves every value

*For any* valid COLMAP_Model with 0 to 50 images, 0 to 500 3D points, cameras of model
PINHOLE, OPENCV or OPENCV_FISHEYE, 2D points with and without a 3D point, and with or without
`rigs.bin` and `frames.bin`, reading the written model gives an equal model. Equal means the
same ids in the same order, the same names, and every number bit-identical when compared as
unsigned integers.

**Validates: Requirements 6.1, 6.3**

### Property 12: Rewriting a written model gives the same bytes

*For any* model as in Property 11, writing it, reading it back and writing it again produces
`cameras.bin`, `images.bin` and `points3D.bin` (and `rigs.bin` and `frames.bin` when present)
byte-identical to the first write.

**Validates: Requirements 6.4**

### Property 13: Corrupt COLMAP files are refused, naming the file

*For any* valid encoded model and any one of its files, deleting that file, removing or
appending k ≥ 1 bytes, or changing a camera's model id to any int32 outside {1, 4, 5} makes
`read_model` raise a `ColmapFormatError`. The error names the file. For a length change it
gives the expected and actual byte counts, and for a model id it gives the camera id and the
model id. No model is returned.

**Validates: Requirements 6.5, 6.6**

### Property 14: Bad references are refused and leave the folder untouched

*For any* valid model and any single corruption, the writer raises an error naming the first
bad reference, and every byte of every file already in the target folder is unchanged. The
corruptions are: a 2D point referring to a missing 3D point id, a track element referring to
a missing image or 2D point index, or a 2D point and a track that disagree about their link.

**Validates: Requirements 6.7**

### Property 15: The Solve_Check keeps exactly the Largest_Group

*For any* COLMAP_Model, the Groups returned by `find_groups` partition the Placed_Images, and
each Group is a connected component of the graph whose edges join images sharing at least
30 distinct 3D points. A brute-force reference (Python sets and breadth-first search)
computes the same components. The set of images `solve_check` keeps equals the reference
Largest_Group, chosen by most images, then most observed 3D points, then lowest image id.

**Validates: Requirements 7.1, 7.2, 7.3**

### Property 16: The rewritten model stays consistent

*For any* COLMAP_Model and any set of images to keep, the model returned by `drop_images`
has these properties:

- Model_IO writes and reads it back without error.
- Every track element refers to a kept image.
- Every 2D point of a kept image refers to an existing 3D point or none.
- No 3D point has an empty track.
- Every 3D point with at least one observation from a kept image is present, with the same
  id, xyz, rgb and error, and the same kept observations in the same order.
- `frames.bin`, when present, refers to no dropped image.

**Validates: Requirements 7.4, 7.5**

### Property 17: A model with one Group passes through unchanged

*For any* COLMAP_Model whose Placed_Images all belong to one Group, `solve_check` returns a
model equal to its input in the sense of Property 11 and lists no dropped image, and
`apply_solve_check` deletes no file from `frames/` or `match/`.

**Validates: Requirements 7.6**

### Property 18: The scene check flags exactly the mismatches

*For any* three sets of image names (files, model, kept), any per-image pose offsets and any
image sizes, `scene_problems` reports a problem if and only if one of these holds:

- the three sets differ;
- some pose component differs by more than 1e-6;
- some image's pixel size differs from its camera's size;
- some camera is not PINHOLE.

**Validates: Requirements 8.1, 8.2, 8.4**

### Property 19: The Spend_Gate passes only for the string "1"

*For any* environment mapping, `approved(env)` is true if and only if `env` holds
`REVENANT_APPROVED_SPEND` with the value exactly `"1"`. Unset, empty, `"0"`, `"true"`, `"yes"`,
`" 1"`, `"1 "` and every other string fail.

**Validates: Requirements 9.2**

### Property 20: The run leaves the spend variable as it found it

*For any* starting state of `REVENANT_APPROVED_SPEND` (unset, or any string value), the
variable is in the same state after `run_commit` returns, whatever status the run ends with.
The run uses Fake_Tools.

**Validates: Requirements 9.5**

### Property 21: Run ids are well formed and new

*For any* set of earlier run ids and any sequence of random tokens (including tokens that
collide with earlier ids), `new_run_id` returns an id that matches `^[a-z0-9][a-z0-9-]{0,63}$`
and is not in the set.

**Validates: Requirements 10.6**

### Property 22: Opacity resets happen exactly at the planned steps

*For any* training length L from 1 to 100,000, `reset_schedule(L, 3000, densification_end(L))`
is exactly the steps s with s > 0, s ≡ 0 (mod 3000), s < L and s < min(15,000, floor(0.9 L)),
in increasing order. For L = 15,000 that is (3000, 6000, 9000, 12000).

**Validates: Requirements 11.3**

### Property 23: Training stops on the time budget

*For any* sequence of non-decreasing clock readings and any budget, the loop driver used by
the Trainer stops after the first step at which the elapsed time is ≥ the budget, unless that
step is the last one. It reports the reached step count and the reason "time budget". If the
budget is never reached, it runs every step and reports "training length".

**Validates: Requirements 11.4**

### Property 24: Written Gaussians are finite and have unit rotations

*For any* raw Gaussian arrays (including NaN, infinities and zero quaternions),
`finalize_gaussians` returns these:

- only rows whose every property is finite after normalisation;
- quaternions with |‖q‖ − 1| ≤ 1e-5;
- 45 `f_rest` columns for SH degree 3;
- a dropped count equal to the input rows minus the output rows.

When no row survives, it raises an error.

**Validates: Requirements 11.5, 11.10**

### Property 25: Growth never passes the Gaussian cap

*For any* score array, candidate mask and allowed count a ≥ 0, `limit_growth` returns a
subset of the candidates with exactly min(a, number of candidates) entries. Every chosen
candidate scores at least as high as every unchosen one, with ties broken by lower index. So
for any current count n ≤ cap, growing by the chosen candidates gives at most cap Gaussians.

**Validates: Requirements 11.11**

### Property 26: Splat_PLY round trip is bit-exact

*For any* Gaussian set with SH degree 0 to 3, N ≥ 0 rows, with or without normals, with zero
or more extra float32 properties, and with any float32 bit patterns (NaN payloads and
infinities included), these hold:

- `write_splat` writes the header properties in the order of Requirement 12.1.
- `read_splat` returns the SH degree, a normals indication, and every field bit-for-bit equal
  to the input, in the same order.

**Validates: Requirements 12.1, 12.2, 12.3**

### Property 27: Layout faults name the first wrong property

*For any* valid Splat_PLY header and one mutation of its vertex properties (drop a required
property, change one type to a non-float32 type, swap two required properties, or change the
`f_rest` count to a value outside {0, 9, 24, 45}), `read_layout` raises a `PlyFormatError`
naming the file and the first property at fault in file order.

**Validates: Requirements 12.5**

### Property 28: Short bodies are refused with byte counts

*For any* valid Splat_PLY and any k from 1 to its body length, removing the last k bytes
makes `read_splat` and `read_layout` raise a `PlyFormatError`. The error gives the file path,
`vertex_count × row_bytes` as expected, and the actual body length.

**Validates: Requirements 12.6**

### Property 29: A refused write changes nothing

*For any* writer input with a fault (different row counts, SH degree outside 0 to 3, an empty
extra name, an extra name equal to a standard name, or an exception injected during the
write), `write_splat` raises. No new file appears at the target path, and an existing file
there keeps every byte.

**Validates: Requirements 12.7**

### Property 30: Cleanup matches the brute-force rules

*For any* Splat_PLY with between 9 and 400 Gaussians, `clean_splat` behaves as a reference
that uses O(n²) distances and a dict of Cells. The splats include NaN or infinite values in
any property, opacities on both sides of the cut (the exact logit of 0.005 included),
clusters, outliers and duplicate positions. In particular:

- It removes the same Gaussians under criteria 1 to 3, with the guard of criterion 4.
- It counts each removed Gaussian under the first rule that removes it, and
  `input = kept + nonfinite + faint + isolated`.
- When the removed share is ≤ 70 %, it writes `clean.ply` with the same property names and
  exactly the input rows that were kept, bit-identical and in their original order.

**Validates: Requirements 13.1, 13.2, 13.3, 13.4, 13.7, 13.8**

### Property 31: Cleanup does not depend on where the scene sits

*For any* splat with no Gaussian below the opacity cut, whose positions lie on an integer
grid within ±2^20, and any integer translation within ±2^20 per axis, the set of kept
Gaussians is the same before and after translating every position.

**Validates: Requirements 13.5**

### Property 32: Cleanup output does not depend on the chunk size

*For any* Splat_PLY as in Property 30 and any chunk size from 1 to 262,144, the following
hold:

- `clean_splat` writes a `clean.ply` byte-identical to the one written with a single chunk
  holding every Gaussian, and records the same counts.
- Every vertex read, every KD-tree query and every row chunk written covers at most `chunk`
  rows.
- `trained.ply` keeps every byte.

**Validates: Requirements 13.12, 13.13, 13.14, 13.15, 16.10**

### Property 33: A missing required property is named exactly

*For any* Splat_PLY with SH degree 0 to 3, at least 1 Gaussian, with or without normals and
with or without extras, from which exactly one required property is removed, `check_splat`
rejects the file, and its `missing` list equals exactly the removed property.

**Validates: Requirements 14.2**

### Property 34: Bad values are counted and located

*For any* otherwise valid result and any non-empty set of rows given a NaN or infinity in a
required property, or a rotation with norm below 1e-8, `check_splat` rejects the result. The
reason states the size of that set and its smallest index.

**Validates: Requirements 14.3**

### Property 35: Untrained point clouds are recognised

*For any* set of scene 3D points (float64) and any non-empty multiset of them rounded to
float32 as result positions, `check_splat` rejects the result as an untrained point cloud. If
one result position is then moved by more than `1e-6 × max(1, |coordinate|)` on some axis
away from every scene point, this reason is not given.

**Validates: Requirements 14.5**

### Property 36: `simulated` is true exactly when a fake or a simulated report took part

*For any* combination of tools called in a run (each fake or real) and reused Step_Reports
(each with `simulated` true or false), the Report and every Step_Report the run writes have
`simulated` equal to: any called tool is a Fake_Tool, or any reused Step_Report has
`simulated: true`.

**Validates: Requirements 15.5, 15.6**

## Error Handling

### Exit codes

| Code | When |
|---|---|
| 0 | `completed`, or `cameras_done` with `--until cameras` |
| 1 | a step raised a Stage_Error or another error; the Report has status `failed` |
| 2 | usage error, bad `--name`, unreadable video, or a Run_Folder that belongs to another video; no Report is written or changed |
| 3 | `ready_to_train`: the Spend_Gate failed after a completed or reused cameras step |

Stage_Errors print three lines to stderr: `<stage>: <description>` and `advice: <advice>`,
plus the path of the Report. Other errors print `<stage>: <ErrorType>: <message>`. The CLI
never prints a traceback for a Stage_Error. For other errors it writes the traceback to
`reports/<step>.json` under `error.traceback`, and prints only the summary.

### Failures, messages and advice

| Stage | Cause | Description (template) | Advice |
|---|---|---|---|
| (CLI) | bad `--name` | `--name must match ^[a-z0-9][a-z0-9_-]{0,63}$, got '<value>'` | (exit 2) |
| (CLI) | video missing, not a file, unreadable | `cannot read video: <path>` | (exit 2) |
| (CLI) | Run_Folder holds another video, or files with no SHA | `outputs/<commit> belongs to a different video` | `choose a new --name` (exit 2) |
| probe | no video stream | `the file has no video stream` | export the clip as an ordinary phone video (H.264 or HEVC) |
| probe | longer than 60 s | `the clip is <d> s long; the limit is 60 s` | trim the clip or film a shorter walk |
| probe | missing file, ffprobe exit ≠ 0, timeout | `ffprobe could not read the file (<which>)` | check the file path or re-export the clip as an ordinary phone video |
| probe | bad duration, size or fps | `ffprobe reported no valid <field> (<value>)` | re-export the clip as an ordinary phone video |
| frames | ffmpeg exit ≠ 0, timeout, zero frames | `decoding failed: <which>` | re-export the video from the phone as a standard video file and try again |
| frames | pass 2 returned a different frame count than selected (added by this design) | `decoding gave <n> of <m> selected frames` | re-export the video from the phone as a standard video file and try again |
| frames | fewer than 20 selected | `only <n> frames were selected; at least 20 are needed` | film a longer, slower walk |
| cameras | colmap missing or not 4.2.1 | `COLMAP 4.2.1 is required; found <version or none>` | install COLMAP 4.2.1 |
| cameras | extractor or matcher exit ≠ 0 | `<command> failed with exit code <n>` | film slowly with overlap between views, good light and textured surfaces in view |
| cameras | any COLMAP call past 1200 s | `<command> ran past the 1200 s limit` | film a shorter clip |
| cameras | no model from either mapper | `COLMAP could not place the frames` | film slowly with overlap between views, good light and textured surfaces in view |
| cameras | kept < 50 % or < 20 | `the camera solve kept <k> of <n> frames` | film one slow, continuous path without quick turns, keeping part of the previous view in each new view |
| cameras | undistortion failed or scene check failed | `undistortion failed: <problem>` | film slowly with overlap between views… (the same as above) |
| train | Trainer error, Modal error, 3600 s timeout | `training run <run_id> failed: <message>` | run the same command again; if it fails twice, film again with steadier motion |
| train | downloaded SHA-256 differs | `the download of run <run_id> did not match` | run the same command again |
| clean | `trained.ply` missing or unreadable | `splat/trained.ply could not be read: <problem>` | re-run the train step |
| clean | header count > 3,000,000 | `the trained splat has <n> Gaussians; the cap is 3,000,000` | re-run the train step |
| clean | fewer than 9 finite Gaussians | `only <n> Gaussians have finite values` | film again with more of the place in view |
| clean | removal share > 70 % | `cleanup would remove <p> % of the Gaussians; the limit is 70 %` | film again with steadier motion |
| check | any 14.x reason | `the result is not a valid trained splat: <reason>; <reason>; …` | film again with steadier motion and more of the place in view |

Model_IO and PLY_IO raise `ColmapFormatError` and `PlyFormatError`. The calling step turns
them into its own Stage_Error, keeping the file name and the fault.

Rules that hold on every failure path:

- The failed step writes its Step_Report with `status: "failed"` and the error. It never
  writes `success` (2.8).
- Files of finished steps are not touched (2.8).
- Temporary files are unlinked by `atomic_open` (2.3).
- The Report is written with status `failed`, `failure.stage` and `failure.description`
  before the CLI exits (15.4, 15.7, 15.9).
- Child processes write their own Step_Report. If a child exits with 70 or is killed, the
  parent writes a failed Step_Report naming the exit code. That is reported as a non-Stage
  error.

## Testing Strategy

### Layout

`tests/test_<module>.py` mirrors each module: `test_probe`, `test_frame_select`,
`test_colmap_io`, `test_colmap_run`, `test_solve_check`, `test_scene`, `test_splat_ply`,
`test_cleanup`, `test_splat_check`, `test_run`, `test_cli`, `test_fsutil`, `test_reports`,
`test_spend_gate`, `test_child`. Two more cover the Modal side: `test_trainer` for the pure
parts of `infra/modal/trainer.py`, and `test_pins`. Shared code lives in
`tests/fakes.py` and `tests/strategies.py`.

### Fake_Tools (`tests/fakes.py`)

Every fake has `simulated = True` and a `calls` list.

- **`FakeProbe(data | ToolFailure)`**: returns a given ffprobe JSON dict or raises.
- **`FakeDecoder(frames_fn, n_frames, fail=None)`**: `frames_fn(index, width, height,
  pix_fmt)` returns a synthetic uint8 frame, such as a pattern blurred by an amount that
  depends on the index, so scores are predictable. It honours `select`. It can fail with
  exit, timeout or zero frames, after k frames. It ignores frame rates on purpose.
- **`FakeColmap(script)`**: a map from command to a behaviour: exit code, `timed_out`, or a
  callback that writes outputs with `colmap_io.write_model`.
  - `global_mapper` and `mapper` write given models to `<output_path>/<k>/`.
  - `image_undistorter` writes PINHOLE copies of the input model plus copies of the named
    frames to `<output_path>/images/` and `<output_path>/sparse/`, the 4.x flat layout.
  - `version()` returns a configurable string or None.
- **`FakeModal(splat_fn, fail=None, wrong_sha=False)`**: records `upload_scene`, `train` and
  `download_splat`. `train` builds a synthetic splat with `splat_fn`, which is never the raw
  SfM cloud unless a test asks for one. It encodes the splat with `splat_ply.write_splat` and
  returns its SHA-256, or a wrong one. The test's `modal_factory` counts how many times it is
  called, so the gate tests can assert zero calls.
- **`RecordingKDTree(inner)`**: wraps `scipy_kdtree` and records the row count of every
  `query` and `query_ball_point` call.
- **`InProcessChildRunner`**: calls `pipeline.child.main` in-process, for speed. One test per
  step uses the real `SubprocessChildRunner`.

`conftest.py` holds autouse guards (16.2):

- `REVENANT_APPROVED_SPEND` is removed from the test process environment. A test that needs
  approval passes `env={"REVENANT_APPROVED_SPEND": "1"}` to `run_commit` directly.
- `socket.socket.connect` is patched to raise.
- A check confirms that `modal` was not imported by the test session's pipeline imports.

### Property tests (Hypothesis)

Every property test runs at least 100 examples. A `ci` profile in `tests/conftest.py`
registers `max_examples=100`, `deadline=None` and `print_blob=True` (16.3). Each test carries
the comment `# Feature: commit-pipeline, Property <n>: <title>`. Each correctness property is
implemented by one property-based test.

Strategies (`tests/strategies.py`):

| Property | Strategy |
|---|---|
| 1 | `st.text()` mixed with `st.from_regex(COMMIT_NAME, fullmatch=True)` and near misses (65 chars, uppercase, leading `-`) |
| 2 | file names from `st.text(alphabet=printable + "é ./", min_size=1)` without `/` or NUL, inside nested tmp folders; runs to `cameras_done` with fakes |
| 3 | `st.binary()` old and new content, `st.none()` for no old file, failure offset `st.integers(0, len(new))` |
| 4, 5 | dicts built with `st.fixed_dictionaries`: fps fractions `st.integers(1, 240000)/st.integers(1, 1001)`, rotations `st.sampled_from([0, 90, -90, 180, 270, -270, 89.6])` as side data or tag; one field replaced by `None`, `nan`, `inf`, `0`, negatives, or durations from `st.floats(59.9, 60.1)` plus `np.nextafter(60, inf)` |
| 6 | `n = st.integers(0, 4000)`; scores from `st.integers(0, 5)` cast to float, to force ties; `duration = st.floats(0, 60)`; `cap = st.integers(1, 300)` |
| 7 | `hnp.arrays(uint8, (h, w))` with h, w in 3..64, plus constant arrays |
| 8 | `w, h = st.integers(1, 8192)`, `rotation = st.sampled_from([0, 90, 180, 270])`; small marked arrays for the corner check |
| 9 | `hnp.arrays(uint8, shapes 1..64 × 1..64)` |
| 10 | lists of `(index, st.integers(0, 5), st.integers(0, 5))` with distinct indices |
| 11, 12 | `colmap_models()`: 1-3 cameras with model ids from {1, 4, 5} and params as `st.floats(allow_nan=True, allow_infinity=True, width=64)`; 0-50 images with unique ids and unique non-empty NUL-free names; 0-30 2D points each; 0-500 points; links drawn so that each 2D point is unlinked or linked to one point, and tracks are derived from the links; optional rigs and frames (one camera sensor, frame per image) |
| 13 | `colmap_models()` encoded, `st.sampled_from(files)`, `st.integers(1, 64)` bytes to cut or add, model ids from `st.integers(-2**31, 2**31-1).filter(not in {1, 4, 5})` |
| 14 | `colmap_models(min_points=1)` plus `st.sampled_from(["dangling_p2d", "track_image", "track_index", "unlinked"])` applied to a drawn element |
| 15, 16, 17 | `tied_models()`: 1-30 images split into 1-5 clusters; each cluster gets 30-60 points seen by random image subsets of size 2-6 inside it; 0-40 bridge points across clusters; a few single-observation points. For 17 the clusters are joined by ≥ 30 shared points. Keep sets for 16 come from `st.sets` of image ids |
| 18 | name sets from `st.sets(st.sampled_from(names))`, offsets from `st.floats(0, 2e-6)`, sizes off by `st.integers(-1, 1)` |
| 19 | `st.dictionaries(st.text(), st.text())` with and without the key, plus the listed values |
| 20 | `st.none() | st.text()` as the starting value; the run ends at `ready_to_train`, `cameras_done` or `failed` (drawn) |
| 21 | `st.sets(st.from_regex(RUN_ID, fullmatch=True))`, token sequences that start with colliding tokens |
| 22 | `st.integers(1, 100_000)` |
| 23 | clock readings as cumulative sums of `st.floats(0, 100)`; budget `st.floats(0, 5000)`; steps `st.integers(1, 200)` |
| 24 | `hnp.arrays(float32, (n, 59))` with `st.floats(width=32, allow_nan=True, allow_infinity=True)`, with zero quaternions forced in some rows |
| 25 | `hnp.arrays(float64, n)` scores with ties, `hnp.arrays(bool, n)` candidates, `allowed = st.integers(0, n + 5)` |
| 26 | `gaussian_sets()`: degree `st.integers(0, 3)`, N `st.integers(0, 64)`, normals `st.booleans()`, 0-3 extras named from `[a-z_]{1,8}` minus reserved names, values as `st.integers(0, 2**32-1)` viewed as float32, so every bit pattern can occur |
| 27 | a valid header from `gaussian_sets()` plus `st.sampled_from(["drop", "retype", "swap", "frest_count"])` and the position to mutate |
| 28 | a valid file plus `st.integers(1, body_len)` |
| 29 | `gaussian_sets()` with one drawn fault; an existing target file holding `st.binary()` |
| 30, 32 | `messy_splats()`: 9-400 Gaussians at degree 0 or 1; positions as 1-4 Gaussian clusters plus 0-10 far outliers plus duplicated rows; opacity logits from `st.floats(-12, 6)` with the exact `logit(0.005)` as float32 mixed in; NaN or inf placed in a random property of 0-20 rows. Chunk sizes `st.one_of(st.integers(1, 16), st.integers(1, 262_144))` |
| 31 | integer positions `st.integers(-2**20, 2**20)`, opacities above the cut, a translation `st.tuples(st.integers(-2**20, 2**20) × 3)` |
| 33 | `gaussian_sets(min_n=1)` written with a raw test writer that omits `st.sampled_from(required_names(d))` |
| 34 | `gaussian_sets(min_n=1)` with valid values, and a drawn index set of bad rows with a drawn kind of fault |
| 35 | scene points `hnp.arrays(float64, (p, 3), elements=st.floats(-1e4, 1e4))`; result positions drawn from them; a perturbation of `st.floats(2e-6, 1)` relative |
| 36 | `st.lists(st.tuples(tool_name, st.booleans()))` for called tools, `st.lists(st.booleans())` for reused reports |

The brute-force references for Properties 6, 15 and 30 live next to their tests, at about
20 lines each.

### Example, edge-case and smoke tests

- **CLI and run** (1.1, 1.2, 1.4-1.6, 1.8, 1.9, 2.4-2.8, 3.6, 5.11, 9.1, 9.3, 9.4, 11.1, 11.6,
  11.8, 11.9, 13.11, 14.6, 14.7, 14.10, 15.1-15.4, 15.7-15.10): full runs with fakes, one per
  scenario. Folder states are compared by snapshot: a map from relative path to SHA-256. The
  secret test (15.8) sets `MODAL_TOKEN_SECRET=sk-test-<random>` and greps every report's
  bytes for it.
- **Boundaries**: 19 and 20 selected frames (4.9), kept 20 of 40 and 19 of 38 and 20 of 41
  and 0 placed (7.7), removal share exactly 70 % and just above (13.6), 8 and 9 finite
  Gaussians (13.10), cap and cap + 1 with an empty body (13.17, with a small cap passed in the
  settings), 49,999 and 50,000 Gaussians (14.4, with `min_gaussians` set small for speed),
  and the four 14.8 file faults.
- **COLMAP commands** (5.1-5.4, 5.6-5.10, 8.5): `colmap_commands` compared with the exact
  lists above, the fallback triggers, a timeout for each command, a wrong version, and
  undistortion failures, all with `FakeColmap`.
- **Modal app gate** (9.6, 9.7): a subprocess runs `import infra.modal.app` with the variable
  unset. It must raise `SpendNotApproved` naming `REVENANT_APPROVED_SPEND`, and
  `"modal" not in sys.modules` must hold afterwards.
- **Pins** (10.2, 10.3, 10.8) in `test_pins.py`, which imports `infra.modal.pins` in a
  subprocess and asserts that modal is not loaded. It checks:
  - apt entries match `^[a-z0-9.+-]+=\S+$`;
  - every requirements line is `name==version` with `--hash=sha256:<64 hex>`;
  - `BASE_IMAGE_DIGEST` matches `^sha256:[0-9a-f]{64}$`;
  - `CUDA_ARCHS == ("8.0", "8.6", "8.9", "9.0")`;
  - `BUILD_ENV["TORCH_CUDA_ARCH_LIST"] == "8.0;8.6;8.9;9.0"`;
  - the gsplat hash is 64 hex characters;
  - the gsplat install line contains `--require-hashes` and `--no-binary gsplat`;
  - no value contains `TODO`.

  An AST scan confirms that no file under `infra/modal/` defines `write_splat`, `read_splat`
  or `read_scene` (10.4).
- **Imports** (16.6, 16.7): a subprocess imports every `pipeline.*` module and asserts that
  none of `torch`, `gsplat`, `modal`, `scipy` or `infra` is in `sys.modules`. scipy is
  allowed only after a function call.
- **Trainer plan** (11.2, 11.7): `make_plan` on a tiny synthetic scene gives the loss weights,
  the densification end, the reset steps, and an extent computed from cameras within 5× the
  median distance, with a 10 % margin.

### Markers and skips (`tests/conftest.py`)

| Marker | Runs when | Skip reason printed |
|---|---|---|
| `needs_ffmpeg` | `shutil.which("ffmpeg")` and `which("ffprobe")` | `ffmpeg not found on PATH` / `ffprobe not found on PATH` |
| `needs_colmap` | `which("colmap")` and the version is 4.2.1 | `colmap not found on PATH` / `colmap is <v>, need 4.2.1` |
| `slow` | `REVENANT_SLOW_TESTS == "1"` | `set REVENANT_SLOW_TESTS=1 to run the 3M-Gaussian memory test` |
| `desk_video` | `REVENANT_DESK_VIDEO` names an existing regular file | `REVENANT_DESK_VIDEO is unset` / `... is not a regular file: <path>` |

- **`needs_ffmpeg`**: decodes a 2 s synthetic clip made by ffmpeg's `testsrc2`, tagged with
  `-display_rotation 90`. It checks the pass-1 count, the `select` count, the rotation and
  `-fps_mode passthrough`.
- **`needs_colmap`**: writes a model with Model_IO and converts it with
  `colmap model_converter --output_type TXT` (6.2). It also runs the real
  `colmap image_undistorter` on a tiny synthetic model, which checks the 4.x flat layout and
  `move_sparse`.
- **`slow`** (13.16, 14.11, 16.9): writes a 3,000,000-Gaussian SH 3 synthetic splat (about
  744 MB with normals) and a matching scene. It runs both child processes for real and
  asserts each recorded peak ≤ 1,500,000,000 bytes.
- **`desk_video`** (16.5): runs the real CLI with `--until cameras`. It passes when the exit
  code is 0, the Report has status `cameras_done` and `simulated: false`, and the scene has
  ≥ 20 kept images.

### `scripts/check.sh`

The script is unchanged: `ruff check .`, `ruff format --check .`, then `pytest -q` with the
`ci` Hypothesis profile loaded from `conftest.py`. The `needs_*` tests run when the binaries
exist, as they do on the Owner's Mac. The `slow` and `desk_video` tests are skipped unless
their variables are set. The temporary "no tests collected" exit-5 branch can stay. Nothing
in the suite touches Modal or the network.

### What counts as measured

Results from these tests are labelled "tested on CPU" in `docs/devlog.md`. Only a real run on
real footage (the desk video) may be called measured, and the Report of that run must have
`simulated: false`.

## Risks and Things to Verify on the First Real Run

Everything in this section is unmeasured.

1. **COLMAP on the M1, 8 GB.** SIFT extraction of 150 grey 1600 px frames uses the default
   thread count. Peak memory and time are unknown. Earlier work reported about 5 min to map
   450 frames, on other hardware. Record the cameras step seconds and watch for swap.
2. **`view_graph_calibrator` without EXIF focal priors.** Earlier work reported that it was
   needed for the global mapper. Whether it succeeds on a phone clip with stripped metadata
   is unknown. The `mapper` fallback covers a failure, at a time cost.
3. **The `frames.bin` sensor type value** (`CAMERA = 0`) and the frame-to-image link come from
   reading the source, not from a file COLMAP wrote. Confirm both on the first real model,
   with the `needs_colmap` test plus an inspection.
4. **Mapper colours from `frames/`.** The design relies on the mappers reading `--image_path`
   only for colours. If 4.2.1 also re-reads images for something else, the colour JPEGs are
   used there too. They are the same images, so nothing should break. Check the point colours
   in `scene/sparse/0`.
5. **Run-to-run variation.** Earlier work reported that COLMAP results differ between runs,
   so the Solve_Check result can differ too. No seed is fixed in this spec.
6. **50 % kept threshold on loose stretches.** Earlier work also kept side groups that share
   ≥ 20 % of their points with the main group. This spec keeps the Largest_Group only
   (Decision 3). A desk video with one fast turn could fall under 50 % and fail.
7. **Training time, memory and the 3,000,000 cap.** The H100 time for 15,000 steps on a phone
   scene is unknown. Earlier work reported 6.6 min on a room. Whether the cap is ever reached
   is unknown.
8. **The 300 s margin** between the 3300 s training budget and the 3600 s function timeout:
   writing up to 744 MB, hashing it and committing the volume must fit inside it. If it does
   not, the run is lost (earlier work once lost a 30k run this way). Record the write seconds
   in `train.json`.
9. **SSIM in torch.** The SSIM used in the loss has no CPU test, because torch is not
   installed on the Mac. Check that the loss falls on the first run.
10. **The opacity reset clamp of 0.01** is a proposal (Requirement 11.3). Look at the
    trained splat for thinned surfaces after each reset.
11. **The guard Cell edge (2 × median) and the Paint rule** are proposals (Decision 10). Check
    the counts in the first clean report. A guard that saves almost nothing, or almost
    everything, is a sign to revisit them.
12. **The 50,000 minimum Gaussian count** is to be reset from the first desk run (Decision 5).
13. **Clean and check memory at the cap.** The design estimates about 0.6 GB. The slow test
    measures it on the Mac before the first real run.
14. **Upload and download size.** A JPEG scene of about 60 MB goes up, and a PLY of up to
    744 MB comes down over the Owner's network. Both times are unknown.
15. **Image build.** Several things are confirmed only by the first approved build:
    - the digest pin of the base image;
    - the apt snapshot;
    - that `gcc` is missing from the base image (otherwise `build-essential` can be dropped);
    - that `from_registry` accepts `tag@digest`;
    - the compile time of gsplat for four architectures;
    - the `cuobjdump` architecture check.
16. **`app.run()` from inside the CLI.** This is the documented programmatic path, but this
    repo has not used it yet. Confirm that it shows build output, that it stops the ephemeral
    app on Ctrl-C, and that `FunctionTimeoutError` surfaces as expected.

## Open Decisions for the Owner

1. **`pipeline/cli.py` imports `infra.modal.client` lazily, after the gate.** `structure.md`
   says pipeline modules never import `infra/`. This design keeps that rule for every module
   except the CLI's composition function, which makes one lazy import after the Spend_Gate
   passes. Alternative: move the CLI to a top-level `revenant/cli.py` that composes `pipeline`
   and `infra`, and leave `structure.md` unchanged.
2. **Pillow (`pillow==12.3.0`) as a dependency.** It is used for JPEG encoding of frames and
   for reading image headers. `frames/` and `match/` both use `.jpg` at quality 95, because
   COLMAP needs the same names in both folders.
3. **Model_IO also handles `rigs.bin` and `frames.bin`.** Requirement 6 names three files,
   but COLMAP 4.2.1 writes five. Without this, a dropped image would stay referenced from
   `frames.bin`.
4. **Report status `null` while a run is in progress.** Requirement 15.4 lists four final
   statuses. An interrupted run leaves `null`.
5. **The memory budget is recorded and tested, not enforced.** macOS does not enforce
   `RLIMIT_AS`, so a run over budget records `over_budget: true` and still succeeds.
6. **The PLY reader refuses elements other than `vertex`.** The Splat_PLY definition does not
   mention other elements.
7. **A new `frames` failure.** If decode pass 2 returns a different number of frames than
   pass 1 selected, the frames step fails with the decoding advice.
8. **apt pinning through snapshot.ubuntu.com.** A fixed snapshot timestamp also pins the
   transitive packages, which `name=version` pins alone cannot do.
