"""Fake_Tools for the CPU test suite (design: Testing Strategy, Fake_Tools).

Every fake has `simulated = True` and a `calls` list. Later tasks extend this file.
"""

from __future__ import annotations

import dataclasses
import hashlib
import shutil
import tempfile
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, Literal

import numpy as np

from pipeline.colmap_io import (
    CAMERA_MODELS,
    SENSOR_CAMERA,
    Cameras,
    ColmapModel,
    Frames,
    Images,
    Points3D,
    Rig,
    read_model,
    write_model,
)
from pipeline.errors import ToolFailure
from pipeline.paths import volume_run_dir
from pipeline.splat_ply import GaussianArrays, write_splat
from pipeline.tools import CommandResult, KDTree, KDTreeFactory, TrainCallResult, scipy_kdtree

# --- ffprobe ---------------------------------------------------------------------------------


class FakeProbe:
    """Returns the given ffprobe JSON dict, or raises the given ToolFailure."""

    simulated = True

    def __init__(self, result: dict | ToolFailure, version: str = "fake-ffprobe") -> None:
        self.result = result
        self._version = version
        self.calls: list[tuple[str, tuple]] = []

    def version(self) -> str:
        self.calls.append(("version", ()))
        return self._version

    def probe(self, video: Path, timeout_s: float) -> dict:
        self.calls.append(("probe", (Path(video), timeout_s)))
        if isinstance(self.result, ToolFailure):
            raise self.result
        return dict(self.result)


def probe_json(
    *,
    width: int = 160,
    height: int = 120,
    duration: str | None = "10.000000",
    avg_frame_rate: str = "30/1",
    r_frame_rate: str = "30/1",
    rotation: float | None = None,
    rotate_tag: str | None = None,
) -> dict:
    """An ffprobe JSON dict shaped like the real FfprobeTool output."""
    stream: dict = {
        "index": 0,
        "codec_type": "video",
        "width": width,
        "height": height,
        "avg_frame_rate": avg_frame_rate,
        "r_frame_rate": r_frame_rate,
        "tags": {} if rotate_tag is None else {"rotate": rotate_tag},
    }
    if rotation is not None:
        stream["side_data_list"] = [{"rotation": rotation}]
    data: dict = {"programs": [], "stream_groups": [], "streams": [stream], "format": {}}
    if duration is not None:
        data["format"]["duration"] = duration
    return data


# --- ffmpeg decoding -------------------------------------------------------------------------

FramesFn = Callable[[int, int, int, str], np.ndarray]


@dataclass(frozen=True)
class DecodeFailure:
    """How a FakeDecoder call fails.

    `kind`: "exit" or "timeout" raise ToolFailure after `after` frames; "zero" yields no frame.
    `on`: which calls fail: "scoring" (select is None), "select" (select given) or "any".
    """

    kind: Literal["exit", "timeout", "zero"]
    after: int = 0
    on: Literal["scoring", "select", "any"] = "any"


def pattern_frame(index: int, width: int, height: int, pix_fmt: str) -> np.ndarray:
    """A deterministic test frame: a checkerboard whose contrast depends on `index % 7`,
    so Blur_Scores differ between frames in a predictable way."""
    yy, xx = np.mgrid[0:height, 0:width]
    contrast = 20 + 30 * (index % 7)
    grey = (128 + np.where((xx // 4 + yy // 4) % 2 == 0, contrast, -contrast)).clip(0, 255).astype(np.uint8)
    if pix_fmt == "gray":
        return grey
    return np.stack([grey, np.roll(grey, 1, axis=1), np.roll(grey, 1, axis=0)], axis=-1)


class FakeDecoder:
    """Yields `frames_fn(index, width, height, pix_fmt)` for each decoded frame index.

    Honours `select` (frames come in increasing index order, indices past the clip are
    skipped, as with ffmpeg's select filter). Ignores frame rates on purpose.
    """

    simulated = True

    def __init__(
        self,
        frames_fn: FramesFn = pattern_frame,
        n_frames: int = 60,
        fail: DecodeFailure | None = None,
        version: str = "fake-ffmpeg",
    ) -> None:
        self.frames_fn = frames_fn
        self.n_frames = n_frames
        self.fail = fail
        self._version = version
        self.calls: list[tuple[str, dict]] = []

    def version(self) -> str:
        self.calls.append(("version", {}))
        return self._version

    def _fails(self, select: Sequence[int] | None) -> DecodeFailure | None:
        if self.fail is None:
            return None
        if self.fail.on == "any" or (self.fail.on == "scoring") == (select is None):
            return self.fail
        return None

    def decode(
        self,
        video: Path,
        *,
        width: int,
        height: int,
        pix_fmt: Literal["gray", "rgb24"],
        select: Sequence[int] | None,
        timeout_s: float,
    ) -> Iterator[np.ndarray]:
        self.calls.append(
            (
                "decode",
                {
                    "video": Path(video),
                    "width": width,
                    "height": height,
                    "pix_fmt": pix_fmt,
                    "select": None if select is None else tuple(select),
                    "timeout_s": timeout_s,
                },
            )
        )
        return self._frames(width, height, pix_fmt, select)

    def _frames(self, width: int, height: int, pix_fmt: str, select: Sequence[int] | None) -> Iterator[np.ndarray]:
        fail = self._fails(select)
        if fail is not None and fail.kind == "zero":
            return
        if select is None:
            indices = list(range(self.n_frames))
        else:
            indices = sorted({int(i) for i in select if 0 <= int(i) < self.n_frames})
        for count, index in enumerate(indices):
            if fail is not None and count == fail.after:
                raise _decode_failure(fail.kind)
            frame = np.asarray(self.frames_fn(index, width, height, pix_fmt), dtype=np.uint8)
            expected = (height, width) if pix_fmt == "gray" else (height, width, 3)
            assert frame.shape == expected, f"frames_fn gave {frame.shape}, expected {expected}"
            yield frame
        if fail is not None and fail.after >= len(indices):
            raise _decode_failure(fail.kind)


def _decode_failure(kind: str) -> ToolFailure:
    if kind == "timeout":
        return ToolFailure("timeout", "ffmpeg", None, 1200.0)
    return ToolFailure("exit", "ffmpeg", 1, 0.1)


# --- COLMAP ----------------------------------------------------------------------------------


@dataclass(frozen=True)
class Timeout:
    """A scripted COLMAP call that runs past its timeout."""

    seconds: float = 1200.0


# A behaviour is an exit code, a Timeout, or a callback that gets the options as a dict and
# the log path, may write outputs (for example with colmap_io.write_model), and returns one
# of the two.
ColmapCallback = Callable[[dict[str, str], Path], "int | Timeout"]
ColmapBehaviour = int | Timeout | ColmapCallback


# What a mapper writes: models in order (model k goes to `<output_path>/<k>/`), or a function
# of the options (for example one that lists `image_path`) that returns them.
MapperModels = Sequence[ColmapModel] | Callable[[dict[str, str]], Sequence[ColmapModel]]
MAPPER_COMMANDS = ("global_mapper", "mapper")


def fake_undistort(options: dict[str, str], log_path: Path) -> int:
    """`image_undistorter --output_type COLMAP` in COLMAP 4.x's flat layout: PINHOLE copies of
    the cameras of `input_path` (fx, fy, cx, cy = the first four params) in
    `<output_path>/sparse/*.bin`, and byte copies of the model's images from `image_path` in
    `<output_path>/images/`. Poses and points are unchanged."""
    model = read_model(Path(options["input_path"]))
    out, src = Path(options["output_path"]), Path(options["image_path"])
    cams = model.cameras
    pinhole = Cameras(
        ids=cams.ids.copy(),
        model_ids=np.full(len(cams.ids), 1, dtype=np.int32),
        widths=cams.widths.copy(),
        heights=cams.heights.copy(),
        params=[np.asarray(p[:4], dtype=np.float64).copy() for p in cams.params],
    )
    (out / "images").mkdir(parents=True, exist_ok=True)
    for name in model.images.names:
        shutil.copyfile(src / name, out / "images" / name)
    write_model(out / "sparse", dataclasses.replace(model, cameras=pinhole))
    return 0


class FakeColmap:
    """Runs scripted behaviours by command name. Unscripted commands exit with 0.

    `models["global_mapper"]` and `models["mapper"]` are written with `colmap_io.write_model`
    to `<output_path>/<k>/` when that mapper's behaviour comes out as exit code 0.
    An unscripted `image_undistorter` runs `fake_undistort`.
    """

    simulated = True

    def __init__(
        self,
        script: Mapping[str, ColmapBehaviour] | None = None,
        version: str | None = "4.2.1",
        models: Mapping[str, MapperModels] | None = None,
    ) -> None:
        self.script = dict(script or {})
        self._version = version
        self.models = dict(models or {})
        unknown = set(self.models) - set(MAPPER_COMMANDS)
        assert not unknown, f"models can only be given for {MAPPER_COMMANDS}, got {sorted(unknown)}"
        self.calls: list[tuple[str, tuple[tuple[str, str], ...]]] = []
        self.version_calls = 0

    def version(self) -> str | None:
        self.version_calls += 1
        return self._version

    def run(
        self,
        command: str,
        options: Sequence[tuple[str, str]],
        *,
        timeout_s: float,
        log_path: Path,
    ) -> CommandResult:
        options = tuple((str(k), str(v)) for k, v in options)
        self.calls.append((command, options))
        log_path = Path(log_path)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text(f"fake colmap {command}\n")
        behaviour = self.script.get(command, fake_undistort if command == "image_undistorter" else 0)
        outcome = behaviour(dict(options), log_path) if callable(behaviour) else behaviour
        if not isinstance(outcome, Timeout) and int(outcome) == 0 and command in self.models:
            self._write_models(command, dict(options))
        args = ("colmap", command, *(part for key, value in options for part in (f"--{key}", value)))
        if isinstance(outcome, Timeout):
            return CommandResult(command, args, None, max(outcome.seconds, timeout_s), True, log_path)
        return CommandResult(command, args, int(outcome), 0.01, False, log_path)

    @property
    def commands(self) -> list[str]:
        return [command for command, _ in self.calls]

    def _write_models(self, command: str, options: dict[str, str]) -> None:
        given = self.models[command]
        models = given(options) if callable(given) else given
        out = Path(options["output_path"])
        for k, model in enumerate(models):
            write_model(out / str(k), model)


def synthetic_model(
    names: Sequence[str],
    width: int,
    height: int,
    *,
    n_points: int = 40,
    model_id: int = 4,
    first_image_id: int = 1,
) -> ColmapModel:
    """A small valid model: one camera of `model_id` (OPENCV by default) of the given size, one
    image per name (ids from `first_image_id`), each seeing every one of `n_points` 3D points as
    its 2D point k, so all images form one Group. Poses differ per image; rigs and frames are
    included (one rig, one frame per image), as COLMAP 4.2.1 writes them."""
    n_img = len(names)
    rng = np.random.default_rng(n_img * 1000 + n_points)
    image_ids = np.arange(first_image_id, first_image_id + n_img, dtype=np.uint32)
    point_ids = np.arange(1, n_points + 1, dtype=np.uint64)
    f = 0.8 * max(width, height)
    n_params = CAMERA_MODELS[model_id][1]
    params = np.zeros(n_params, dtype=np.float64)
    params[:4] = [f, f, width / 2, height / 2]
    qvec = np.tile([1.0, 0.0, 0.0, 0.0], (n_img, 1))
    tvec = np.column_stack([-0.05 * np.arange(n_img), np.zeros(n_img), np.zeros(n_img)])
    xyz = np.column_stack([rng.uniform(-1, 1, n_points), rng.uniform(-1, 1, n_points), rng.uniform(4, 6, n_points)])
    xy = np.vstack([np.column_stack([rng.uniform(0, width, n_points), rng.uniform(0, height, n_points)])] * n_img)
    images = Images(
        ids=image_ids,
        qvec=qvec,
        tvec=tvec,
        camera_ids=np.ones(n_img, dtype=np.uint32),
        names=list(names),
        p2d_offsets=np.arange(0, (n_img + 1) * n_points, n_points, dtype=np.int64)[: n_img + 1],
        p2d_xy=xy.reshape(-1, 2),
        p2d_point3d=np.tile(point_ids, n_img),
    )
    points = Points3D(
        ids=point_ids,
        xyz=xyz,
        rgb=rng.integers(0, 256, (n_points, 3), dtype=np.uint8),
        error=np.full(n_points, 0.5),
        track_offsets=np.arange(0, (n_points + 1) * n_img, n_img, dtype=np.int64)[: n_points + 1],
        track_image=np.tile(image_ids, n_points),
        track_p2d=np.repeat(np.arange(n_points, dtype=np.uint32), n_img),
    )
    cameras = Cameras(
        ids=np.array([1], dtype=np.uint32),
        model_ids=np.array([model_id], dtype=np.int32),
        widths=np.array([width], dtype=np.uint64),
        heights=np.array([height], dtype=np.uint64),
        params=[params],
    )
    frames = Frames(
        ids=image_ids.copy(),
        rig_ids=np.ones(n_img, dtype=np.uint32),
        rig_from_world=np.hstack([qvec, tvec]),
        data_offsets=np.arange(n_img + 1, dtype=np.int64),
        data_sensor_type=np.full(n_img, SENSOR_CAMERA, dtype=np.int32),
        data_sensor_id=np.ones(n_img, dtype=np.uint32),
        data_id=image_ids.astype(np.uint64),
    )
    rigs = [Rig(rig_id=1, ref_sensor=(SENSOR_CAMERA, 1), sensors=[])]
    return ColmapModel(cameras=cameras, images=images, points3d=points, rigs=rigs, frames=frames)


# --- KD-tree ---------------------------------------------------------------------------------


class RecordingKDTree:
    """Wraps a KD-tree and records the row count of every `query` and `query_ball_point` call."""

    simulated = True

    def __init__(self, inner: KDTree, points_rows: int | None = None) -> None:
        self.inner = inner
        self.points_rows = points_rows
        self.calls: list[tuple[str, int]] = []

    def query(self, x: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        self.calls.append(("query", int(np.asarray(x).reshape(-1, np.asarray(x).shape[-1]).shape[0])))
        return self.inner.query(x, k)

    def query_ball_point(self, x: np.ndarray, r: np.ndarray, p: float) -> Sequence[Sequence[int]]:
        self.calls.append(("query_ball_point", int(np.asarray(x).reshape(-1, np.asarray(x).shape[-1]).shape[0])))
        return self.inner.query_ball_point(x, r, p=p)

    @classmethod
    def factory(cls, trees: list[RecordingKDTree], inner: KDTreeFactory = scipy_kdtree) -> KDTreeFactory:
        """A KDTreeFactory that builds RecordingKDTrees and appends each to `trees`."""

        def build(points: np.ndarray) -> RecordingKDTree:
            tree = cls(inner(points), points_rows=int(np.asarray(points).shape[0]))
            trees.append(tree)
            return tree

        build.simulated = True  # type: ignore[attr-defined]
        return build


# --- Child processes -------------------------------------------------------------------------


class InProcessChildRunner:
    """A ChildRunner that calls `pipeline.child.main` in this process, for speed.

    `settings` and `kdtree_factory` are passed through to `main`, so tests can use small
    limits (for example `min_gaussians`) or a RecordingKDTree.
    """

    simulated = True

    def __init__(self, settings: object | None = None, kdtree_factory: KDTreeFactory | None = None) -> None:
        self.settings = settings
        self.kdtree_factory = kdtree_factory
        self.calls: list[tuple[str, Path, bool]] = []

    def run(self, step: Literal["clean", "check"], run_root: Path, simulated: bool) -> int:
        from pipeline import child

        self.calls.append((step, Path(run_root), simulated))
        argv = [step, str(run_root)] + (["--simulated"] if simulated else [])
        return child.main(argv, settings=self.settings, kdtree_factory=self.kdtree_factory)  # type: ignore[arg-type]


# --- Modal -----------------------------------------------------------------------------------


def grid_splat(n_side: int = 6, sh_degree: int = 3, spacing: float = 0.25) -> GaussianArrays:
    """A small trained-looking splat: an n_side^3 grid of half-opaque Gaussians with unit
    rotations. Its positions are offset from the grid of any synthetic scene, so the check
    does not take it for an untrained point cloud; it passes clean with nothing removed."""
    axis = (np.arange(n_side, dtype=np.float32) * spacing + np.float32(0.1234)).astype(np.float32)
    xx, yy, zz = np.meshgrid(axis, axis, axis + np.float32(4.0), indexing="ij")
    positions = np.column_stack([xx.ravel(), yy.ravel(), zz.ravel()]).astype(np.float32)
    n, k = len(positions), (sh_degree + 1) ** 2 - 1
    rotations = np.zeros((n, 4), dtype=np.float32)
    rotations[:, 0] = 1.0
    return GaussianArrays(
        sh_degree=sh_degree,
        positions=positions,
        normals=None,
        f_dc=np.full((n, 3), 0.5, dtype=np.float32),
        f_rest=np.zeros((n, 3, k), dtype=np.float32),
        opacity=np.zeros(n, dtype=np.float32),
        scales=np.full((n, 3), np.log(0.05), dtype=np.float32),
        rotations=rotations,
        extras={},
    )


ModalFailure = Literal["upload_scene", "train", "download_splat"]


class FakeModal:
    """A ModalTool that never touches Modal. Records `upload_scene`, `train` and `download_splat`.

    `train` builds a synthetic splat with `splat_fn()`, encodes it with `write_splat` (in a
    temporary folder that is removed at once; the bytes stay in memory as the "volume" file)
    and returns its SHA-256, or a wrong one when `wrong_sha=True`. `fail` names the call that
    raises instead.
    """

    simulated = True

    def __init__(
        self,
        splat_fn: Callable[[], GaussianArrays] = grid_splat,
        fail: ModalFailure | None = None,
        wrong_sha: bool = False,
        chunk_bytes: int = 1 << 16,
    ) -> None:
        self.splat_fn = splat_fn
        self.fail = fail
        self.wrong_sha = wrong_sha
        self.chunk_bytes = chunk_bytes
        self.calls: list[tuple[str, tuple]] = []
        self.files: dict[str, bytes] = {}  # volume path -> bytes

    def _maybe_fail(self, call: str) -> None:
        if self.fail == call:
            raise RuntimeError(f"fake Modal failure in {call}")

    def upload_scene(self, scene: Path, commit_name: str, run_id: str) -> None:
        self.calls.append(("upload_scene", (Path(scene), commit_name, run_id)))
        self._maybe_fail("upload_scene")

    def train(self, commit_name: str, run_id: str, settings: dict) -> TrainCallResult:
        self.calls.append(("train", (commit_name, run_id, dict(settings))))
        self._maybe_fail("train")
        g = self.splat_fn()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "trained.ply"
            write_splat(path, g)
            data = path.read_bytes()
        volume_path = f"{volume_run_dir(commit_name, run_id)}/splat/trained.ply"
        self.files[volume_path] = data
        sha = hashlib.sha256(data).hexdigest()
        if self.wrong_sha:
            sha = hashlib.sha256(data + b"wrong").hexdigest()
        report = {"gaussians": len(g.positions), "steps": int(settings.get("steps", 0)), "stop_reason": "fake"}
        return TrainCallResult(sha256=sha, report=report, volume_path=volume_path)

    def download_splat(self, commit_name: str, run_id: str, out: BinaryIO) -> None:
        self.calls.append(("download_splat", (commit_name, run_id)))
        self._maybe_fail("download_splat")
        data = self.files[f"{volume_run_dir(commit_name, run_id)}/splat/trained.ply"]
        for start in range(0, len(data), self.chunk_bytes):
            out.write(data[start : start + self.chunk_bytes])

    @property
    def methods(self) -> list[str]:
        return [name for name, _ in self.calls]
