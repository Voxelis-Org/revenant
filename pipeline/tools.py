"""Tool protocols, the real tools and the `Tools` bundle (Requirements 15.5, 15.6, 16.1).

Every step calls ffprobe, ffmpeg, COLMAP, Modal, the KD-tree and the child processes through
the protocols below, so tests can swap each one for a Fake_Tool. Every tool has
`simulated: bool`: False for the real tools here, True for every Fake_Tool.

The real tools start their programs with `subprocess.Popen(..., start_new_session=True)` and
kill the whole process group with SIGKILL on a timeout. Program output goes to a log file
inside the Run_Folder (or is discarded when no log folder is given), never to a buffer in
memory. The exceptions are read from pipes: the raw frames of ffmpeg, one frame at a time,
and the few kB of ffprobe JSON and `-version` / `-h` text.
"""

from __future__ import annotations

import functools
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import IO, Any, BinaryIO, Literal, Protocol, TypeVar

import numpy as np

from pipeline.errors import ToolFailure

T = TypeVar("T")

VERSION_TIMEOUT_S = 60.0  # proposed: `-version` and `-h` answer at once
_COLMAP_VERSION = re.compile(r"^COLMAP (\d+\.\d+\.\d+)")


# --- Protocols ------------------------------------------------------------------------------


@dataclass(frozen=True)
class CommandResult:
    command: str
    args: tuple[str, ...]
    exit_code: int | None  # None when the call timed out
    seconds: float
    timed_out: bool
    log_path: Path | None


class ProbeTool(Protocol):
    simulated: bool

    def version(self) -> str: ...

    def probe(self, video: Path, timeout_s: float) -> dict: ...  # parsed ffprobe JSON


class DecodeTool(Protocol):
    simulated: bool

    def version(self) -> str: ...

    def decode(
        self,
        video: Path,
        *,
        width: int,
        height: int,
        pix_fmt: Literal["gray", "rgb24"],
        select: Sequence[int] | None,
        timeout_s: float,
    ) -> Iterator[np.ndarray]: ...

    # yields (height, width) uint8 or (height, width, 3) uint8 arrays in stored orientation;
    # raises ToolFailure(kind="exit" | "timeout") when ffmpeg fails


class ColmapTool(Protocol):
    simulated: bool

    def version(self) -> str | None: ...  # None when not found

    def run(
        self,
        command: str,
        options: Sequence[tuple[str, str]],
        *,
        timeout_s: float,
        log_path: Path,
    ) -> CommandResult: ...


@dataclass(frozen=True)
class TrainCallResult:
    sha256: str  # of runs/<commit>/<run_id>/splat/trained.ply
    report: dict  # the Trainer's train report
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


def scipy_kdtree(points: np.ndarray) -> KDTree:
    """scipy's cKDTree over `points` (n, 3); scipy is imported here, never at module import."""
    from scipy.spatial import cKDTree

    return cKDTree(points)


class ChildRunner(Protocol):
    def run(self, step: Literal["clean", "check"], run_root: Path, simulated: bool) -> int: ...


@dataclass
class Tools:
    ffprobe: ProbeTool
    decoder: DecodeTool
    colmap: ColmapTool
    modal_factory: Callable[[], ModalTool]  # called only after the Spend_Gate passes
    child_runner: ChildRunner
    kdtree_factory: KDTreeFactory = scipy_kdtree
    local_train: Callable[[Path, Path, dict], dict] | None = None


class UsageTracker:
    """Wraps each tool. Records that it was called and whether it was simulated.

    `wrap(tool)` returns a stand-in that forwards every attribute. Calling one of its methods
    (or the stand-in itself, for plain callables such as a KD-tree factory) records
    `(tool name, method, simulated)` in `calls`. A plain callable counts as simulated when it
    or the object it returns has `simulated = True`.
    """

    def __init__(self) -> None:
        self.calls: list[tuple[str, str, bool]] = []

    def record(self, tool_name: str, method: str, simulated: bool) -> None:
        self.calls.append((tool_name, method, bool(simulated)))

    def wrap(self, tool: T) -> T:
        return _Tracked(tool, self)  # type: ignore[return-value]

    @property
    def simulated(self) -> bool:
        """True if any wrapped tool with simulated=True was called."""
        return any(simulated for _, _, simulated in self.calls)


class _Tracked:
    def __init__(self, tool: Any, tracker: UsageTracker) -> None:
        object.__setattr__(self, "_tool", tool)
        object.__setattr__(self, "_tracker", tracker)

    def __getattr__(self, name: str) -> Any:
        tool = object.__getattribute__(self, "_tool")
        value = getattr(tool, name)
        if name.startswith("_") or not callable(value):
            return value
        tracker: UsageTracker = object.__getattribute__(self, "_tracker")

        @functools.wraps(value)
        def call(*args: Any, **kwargs: Any) -> Any:
            tracker.record(_tool_name(tool), name, getattr(tool, "simulated", False))
            return value(*args, **kwargs)

        return call

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        tool = object.__getattribute__(self, "_tool")
        tracker: UsageTracker = object.__getattribute__(self, "_tracker")
        result = tool(*args, **kwargs)
        simulated = bool(getattr(tool, "simulated", False) or getattr(result, "simulated", False))
        tracker.record(_tool_name(tool), "__call__", simulated)
        return result


def _tool_name(tool: Any) -> str:
    return getattr(tool, "__name__", None) or type(tool).__name__


# --- Process helpers ------------------------------------------------------------------------


def _kill_group(proc: subprocess.Popen) -> None:
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass


def _run_program(
    args: Sequence[str],
    *,
    timeout_s: float | None,
    stdout: IO[bytes] | int | None,
    stderr: IO[bytes] | int | None,
) -> tuple[int | None, float, bool]:
    """Run to the end or the timeout. Returns (exit code or None, seconds, timed out)."""
    start = time.monotonic()
    try:
        proc = subprocess.Popen(
            list(args),
            stdin=subprocess.DEVNULL,
            stdout=stdout,
            stderr=stderr,
            start_new_session=True,
        )
    except FileNotFoundError as exc:
        raise ToolFailure("missing", args[0], None, time.monotonic() - start) from exc
    try:
        exit_code: int | None = proc.wait(timeout=timeout_s)
        timed_out = False
    except subprocess.TimeoutExpired:
        _kill_group(proc)
        proc.wait()
        exit_code, timed_out = None, True
    except BaseException:
        _kill_group(proc)
        proc.wait()
        raise
    return exit_code, time.monotonic() - start, timed_out


def _program_output(args: Sequence[str], timeout_s: float = VERSION_TIMEOUT_S) -> tuple[int | None, bool, str]:
    """(exit code or None, timed out, stdout text) of a program with a few kB of output.

    The output is read from a pipe: it is small (ffprobe JSON, `-version`, `-h`), and a temp
    file would sit outside the Run_Folder (Requirement 2.1). stderr is discarded.
    """
    try:
        proc = subprocess.Popen(
            list(args),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
    except FileNotFoundError as exc:
        raise ToolFailure("missing", args[0], None, 0.0) from exc
    try:
        out, _ = proc.communicate(timeout=timeout_s)
        exit_code: int | None = proc.returncode
        timed_out = False
    except subprocess.TimeoutExpired:
        _kill_group(proc)
        out, _ = proc.communicate()
        exit_code, timed_out = None, True
    except BaseException:
        _kill_group(proc)
        proc.communicate()
        raise
    return exit_code, timed_out, (out or b"").decode("utf-8", errors="replace")


def _ffmpeg_family_version(program: str) -> str:
    """`ffmpeg version 8.0.1 Copyright ...` -> `8.0.1`."""
    exit_code, timed_out, text = _program_output([program, "-version"])
    first = text.splitlines()[0] if text.strip() else ""
    parts = first.split()
    if timed_out or exit_code != 0 or len(parts) < 3 or parts[1] != "version":
        raise ToolFailure("timeout" if timed_out else "no_output", program, exit_code)
    return parts[2]


# --- Real tools -----------------------------------------------------------------------------

FFPROBE_ENTRIES = (
    "stream=index,codec_type,width,height,avg_frame_rate,r_frame_rate"
    ":stream_side_data=rotation:stream_tags=rotate:format=duration"
)


class FfprobeTool:
    simulated = False

    def __init__(self, binary: str = "ffprobe") -> None:
        self.binary = binary

    def version(self) -> str:
        return _ffmpeg_family_version(self.binary)

    def command(self, video: Path) -> list[str]:
        return [self.binary, "-v", "error", "-show_entries", FFPROBE_ENTRIES, "-of", "json", _input_arg(video)]

    def probe(self, video: Path, timeout_s: float) -> dict:
        start = time.monotonic()
        exit_code, timed_out, text = _program_output(self.command(video), timeout_s)
        seconds = time.monotonic() - start
        if timed_out:
            raise ToolFailure("timeout", "ffprobe", None, seconds)
        if exit_code != 0:
            raise ToolFailure("exit", "ffprobe", exit_code, seconds)
        try:
            data = json.loads(text)
        except ValueError as exc:
            raise ToolFailure("no_output", "ffprobe", exit_code, seconds) from exc
        if not isinstance(data, dict):
            raise ToolFailure("no_output", "ffprobe", exit_code, seconds)
        return data


def _input_arg(video: Path) -> str:
    """An absolute path, so a file name starting with `-` is never read as an option."""
    return os.path.abspath(os.fspath(video))


def select_filter(select: Sequence[int]) -> str:
    """`select='(eq(n\\,i1)+eq(n\\,i2))+…'` for the given decoded frame indices.

    The sum is a balanced tree of brackets: ffmpeg 9.0.2's expression parser refuses a flat chain
    of more than about 100 terms ("Error while parsing expression", found on a real 55 s clip with
    150 picks), while a balanced tree of 600 terms parses (tested with ffmpeg 9.0.2 on this Mac)."""
    terms = [f"eq(n\\,{int(i)})" for i in select]
    if not terms:
        raise ValueError("select needs at least one frame index")

    def tree(lo: int, hi: int) -> str:
        if hi - lo == 1:
            return terms[lo]
        mid = (lo + hi) // 2
        return f"({tree(lo, mid)}+{tree(mid, hi)})"

    return f"select='{tree(0, len(terms))}'"


class FfmpegDecoder:
    simulated = False

    def __init__(self, binary: str = "ffmpeg", log_dir: Path | None = None) -> None:
        self.binary = binary
        self.log_dir = log_dir  # <log_dir>/ffmpeg.log inside the Run_Folder; None: stderr is discarded

    def version(self) -> str:
        return _ffmpeg_family_version(self.binary)

    def command(
        self,
        video: Path,
        *,
        width: int,
        height: int,
        pix_fmt: Literal["gray", "rgb24"],
        select: Sequence[int] | None,
    ) -> list[str]:
        if select is None:
            filters = f"scale={width}:{height}:flags=area"
        else:
            filters = f"{select_filter(select)},scale={width}:{height}:flags=lanczos"
        return [
            self.binary,
            "-v",
            "error",
            "-nostdin",
            "-noautorotate",
            "-i",
            _input_arg(video),
            "-map",
            "0:v:0",
            "-vf",
            filters,
            "-fps_mode",
            "passthrough",
            "-f",
            "rawvideo",
            "-pix_fmt",
            pix_fmt,
            "-",
        ]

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
        if pix_fmt not in ("gray", "rgb24"):
            raise ValueError(f"pix_fmt must be 'gray' or 'rgb24', got {pix_fmt!r}")
        if width <= 0 or height <= 0:
            raise ValueError(f"frame size must be positive, got {width}x{height}")
        if select is not None and len(select) == 0:
            return
        channels = 1 if pix_fmt == "gray" else 3
        shape = (height, width) if channels == 1 else (height, width, channels)
        frame_bytes = width * height * channels
        args = self.command(video, width=width, height=height, pix_fmt=pix_fmt, select=select)

        if self.log_dir is not None:
            self.log_dir.mkdir(parents=True, exist_ok=True)
            log: IO[bytes] = open(self.log_dir / "ffmpeg.log", "ab")  # closed in the finally below
        else:
            log = open(os.devnull, "wb")  # closed in the finally below
        start = time.monotonic()
        try:
            try:
                proc = subprocess.Popen(
                    args, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=log, start_new_session=True
                )
            except FileNotFoundError as exc:
                raise ToolFailure("missing", "ffmpeg", None, 0.0) from exc
            timed_out = threading.Event()

            def watchdog() -> None:
                timed_out.set()
                _kill_group(proc)

            timer = threading.Timer(timeout_s, watchdog)
            timer.daemon = True
            timer.start()
            try:
                assert proc.stdout is not None
                while True:
                    buf = bytearray(frame_bytes)
                    filled = _read_full(proc.stdout, buf)
                    if filled == 0:
                        break
                    if filled < frame_bytes:
                        proc.wait()
                        if timed_out.is_set():
                            raise ToolFailure("timeout", "ffmpeg", None, time.monotonic() - start)
                        if proc.returncode != 0:
                            raise ToolFailure("exit", "ffmpeg", proc.returncode, time.monotonic() - start)
                        # a frame cut short with exit 0: ffmpeg did not deliver what it promised
                        raise ToolFailure("no_output", "ffmpeg", proc.returncode, time.monotonic() - start)
                    yield np.frombuffer(buf, dtype=np.uint8).reshape(shape)
                exit_code = proc.wait()
                if timed_out.is_set():
                    raise ToolFailure("timeout", "ffmpeg", None, time.monotonic() - start)
                if exit_code != 0:
                    raise ToolFailure("exit", "ffmpeg", exit_code, time.monotonic() - start)
            finally:
                timer.cancel()
                if proc.poll() is None:
                    _kill_group(proc)
                    proc.wait()
                if proc.stdout is not None:
                    proc.stdout.close()
        finally:
            log.close()


def _read_full(stream: IO[bytes], buf: bytearray) -> int:
    """`readinto` until `buf` is full or the stream ends. Returns the number of bytes read."""
    view = memoryview(buf)
    filled = 0
    while filled < len(buf):
        n = stream.readinto(view[filled:])  # type: ignore[attr-defined]
        if not n:
            break
        filled += n
    return filled


class ColmapCli:
    simulated = False

    def __init__(self, binary: str = "colmap") -> None:
        self.binary = binary

    def version(self) -> str | None:
        """The version from the first line of `colmap -h`; the first line itself when it does not
        match `^COLMAP x.y.z`; None when the binary is not found or prints nothing."""
        try:
            _, timed_out, text = _program_output([self.binary, "-h"])
        except ToolFailure:
            return None
        if timed_out:
            return None
        return parse_colmap_version(text)

    def run(
        self,
        command: str,
        options: Sequence[tuple[str, str]],
        *,
        timeout_s: float,
        log_path: Path,
    ) -> CommandResult:
        args = [self.binary, command]
        for key, value in options:
            args += [f"--{key}", str(value)]
        log_path = Path(log_path)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with open(log_path, "wb") as log:
            try:
                exit_code, seconds, timed_out = _run_program(args, timeout_s=timeout_s, stdout=log, stderr=log)
            except ToolFailure as exc:
                raise ToolFailure("missing", command, None, exc.seconds) from exc
        return CommandResult(
            command=command,
            args=tuple(args),
            exit_code=exit_code,
            seconds=seconds,
            timed_out=timed_out,
            log_path=log_path,
        )


def parse_colmap_version(text: str) -> str | None:
    """`COLMAP 4.2.1 (Commit Unknown ...)` on the first line -> `4.2.1`; another first line is
    returned stripped, so an error can name it; empty output gives None."""
    lines = text.splitlines()
    if not lines or not lines[0].strip():
        return None
    match = _COLMAP_VERSION.match(lines[0])
    return match.group(1) if match else lines[0].strip()


class SubprocessChildRunner:
    """Runs `python -m pipeline.child <step> <run_root> [--simulated]` and returns its exit code.

    The child writes its own Step_Report. Its stdout and stderr go to `log_dir/<step>.log`
    when a folder is given, else to the parent's own streams.
    """

    simulated = False

    def __init__(self, log_dir: Path | None = None) -> None:
        self.log_dir = log_dir

    def command(self, step: Literal["clean", "check"], run_root: Path, simulated: bool) -> list[str]:
        args = [sys.executable, "-m", "pipeline.child", step, str(run_root)]
        if simulated:
            args.append("--simulated")
        return args

    def run(self, step: Literal["clean", "check"], run_root: Path, simulated: bool) -> int:
        if step not in ("clean", "check"):
            raise ValueError(f"step must be 'clean' or 'check', got {step!r}")
        args = self.command(step, run_root, simulated)
        if self.log_dir is None:
            exit_code, _, _ = _run_program(args, timeout_s=None, stdout=None, stderr=None)
        else:
            self.log_dir.mkdir(parents=True, exist_ok=True)
            with open(self.log_dir / f"{step}.log", "wb") as log:
                exit_code, _, _ = _run_program(args, timeout_s=None, stdout=log, stderr=log)
        assert exit_code is not None
        return exit_code
