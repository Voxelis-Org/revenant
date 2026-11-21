"""Select the sharpest frame of each Window and save it (Requirements 4.1-4.11).

Pure functions on numpy arrays, following the design's Key Algorithms: integer Window bounds,
the valid-region Laplacian variance, BT.601 grey and global histogram equalisation.
`select_and_save` runs the two decode passes through the injected DecodeTool. Pillow is
imported inside the function that encodes JPEGs.
"""

from __future__ import annotations

import contextlib
import math
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

import numpy as np

from pipeline.errors import StageError, ToolFailure
from pipeline.fsutil import atomic_open, reset_dir
from pipeline.paths import RunPaths
from pipeline.probe import VideoInfo, probe_counts
from pipeline.settings import FrameSettings
from pipeline.tools import DecodeTool

ADVICE_DECODE = "re-export the video from the phone as a standard video file and try again"
ADVICE_TOO_FEW = "film a longer, slower walk"


def upright_size(info: VideoInfo) -> tuple[int, int]:
    """(w, h) after the frame is turned upright: swapped for 90 and 270 degrees."""
    if info.rotation in (0, 180):
        return info.width, info.height
    return info.height, info.width


def _stored(info: VideoInfo, upright_wh: tuple[int, int]) -> tuple[int, int]:
    """An upright (w, h) turned back to the stored orientation."""
    w, h = upright_wh
    return (w, h) if info.rotation in (0, 180) else (h, w)


def scoring_request(info: VideoInfo, scoring_width: int) -> tuple[int, int]:
    """The stored (w, h) to ask ffmpeg for, so the upright frame is `scoring_width` wide."""
    wu, hu = upright_size(info)
    sh = max(1, round(scoring_width * hu / wu))
    return _stored(info, (scoring_width, sh))


def saved_size(info: VideoInfo, max_edge: int) -> tuple[int, int]:
    """Upright (w, h) of a saved frame: the long edge capped at `max_edge`, never enlarged."""
    wu, hu = upright_size(info)
    long_edge = max(wu, hu)
    if long_edge <= max_edge:
        return wu, hu
    scale = max_edge / long_edge
    if wu >= hu:
        return max_edge, max(1, round(hu * scale))
    return max(1, round(wu * scale)), max_edge


def saved_request(info: VideoInfo, max_edge: int) -> tuple[int, int]:
    """The stored (w, h) to ask ffmpeg for in pass 2."""
    return _stored(info, saved_size(info, max_edge))


def upright(frame: np.ndarray, rotation: int) -> np.ndarray:
    """Turn a stored frame upright: `rotation` counter-clockwise degrees (0, 90, 180, 270)."""
    if rotation % 90 != 0:
        raise ValueError(f"rotation must be a multiple of 90, got {rotation}")
    return np.rot90(frame, k=(rotation // 90) % 4)


def laplacian_variance(gray: np.ndarray) -> float:
    """Population variance of the 4-neighbour Laplacian over the valid region; 0.0 below 3x3."""
    if gray.ndim != 2:
        raise ValueError(f"expected a 2-D grey frame, got shape {gray.shape}")
    h, w = gray.shape
    if h < 3 or w < 3:
        return 0.0
    g = gray.astype(np.float64)
    lap = g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:] - 4.0 * g[1:-1, 1:-1]
    return float(lap.var())


def window_count(duration_s: float, frame_cap: int, per_second: int) -> int:
    """W = min(frame_cap, floor(duration_s * per_second)); 0 for a non-finite or tiny clip."""
    if not math.isfinite(duration_s) or duration_s <= 0:
        return 0
    return max(0, min(frame_cap, math.floor(duration_s * per_second)))


def window_bounds(n_frames: int, windows: int) -> np.ndarray:
    """bounds[k] = (k * N) // W for k = 0..W, in integer maths; shape (windows + 1,)."""
    if n_frames < 0 or windows < 0:
        raise ValueError(f"n_frames and windows must be >= 0, got {n_frames}, {windows}")
    if windows == 0:
        return np.zeros(1, dtype=np.int64)
    return np.arange(windows + 1, dtype=np.int64) * n_frames // windows


def select_frames(scores: np.ndarray, windows: int) -> np.ndarray:
    """One index per non-empty Window: the highest score, the lowest index on ties. Increasing."""
    scores = np.asarray(scores, dtype=np.float64)
    if scores.ndim != 1:
        raise ValueError(f"scores must be 1-D, got shape {scores.shape}")
    bounds = window_bounds(len(scores), windows)
    picks = [int(lo) + int(np.argmax(scores[lo:hi])) for lo, hi in zip(bounds[:-1], bounds[1:], strict=True) if lo < hi]
    return np.asarray(picks, dtype=np.int64)


def to_grey(rgb: np.ndarray) -> np.ndarray:
    """BT.601 luma, round(0.299 R + 0.587 G + 0.114 B), as uint8."""
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError(f"expected an (h, w, 3) frame, got shape {rgb.shape}")
    c = rgb.astype(np.float64)
    grey = 0.299 * c[..., 0] + 0.587 * c[..., 1] + 0.114 * c[..., 2]
    return np.clip(np.rint(grey), 0, 255).astype(np.uint8)


def equalize(gray: np.ndarray) -> np.ndarray:
    """Global histogram equalisation of a uint8 image; same shape and dtype, order kept."""
    gray = np.asarray(gray, dtype=np.uint8)
    n = gray.size
    if n == 0:
        return gray.copy()
    cdf = np.cumsum(np.bincount(gray.ravel(), minlength=256)).astype(np.int64)
    cmin = int(cdf[np.flatnonzero(cdf)[0]])
    if n == cmin:  # one value only
        return gray.copy()
    lut = np.clip(np.rint((cdf - cmin) * 255.0 / (n - cmin)), 0, 255).astype(np.uint8)
    return lut[gray]


def frame_name(index: int) -> str:
    """The file name of a selected frame: its Decoded_Frame_Index zero-padded to six digits."""
    if index < 0:
        raise ValueError(f"frame index must be >= 0, got {index}")
    return f"{index:06d}.jpg"


# --- Selecting and saving --------------------------------------------------------------------


@dataclass(frozen=True)
class FrameSelection:
    decoded: int  # frames received from the pass-1 pipe (N)
    windows: int  # W
    indices: tuple[int, ...]  # selected Decoded_Frame_Indices, increasing
    scores: tuple[float, ...]  # Blur_Score of each selected frame
    names: tuple[str, ...]  # file names in frames/ and match/
    saved_size: tuple[int, int]  # upright (w, h) of every saved frame


def _decode_failed(which: str) -> StageError:
    return StageError("frames", f"decoding failed: {which}", ADVICE_DECODE)


def _failure_text(failure: ToolFailure, timeout_s: float) -> str:
    if failure.kind == "timeout":
        return f"ffmpeg ran past the {timeout_s:g} s limit"
    if failure.kind == "exit":
        return f"ffmpeg exited with code {failure.exit_code}"
    if failure.kind == "missing":
        return "ffmpeg was not found"
    return "ffmpeg cut a frame short"


ZERO_FRAMES = "ffmpeg gave zero frames"


def _write_jpeg(f: BinaryIO, pixels: np.ndarray, quality: int) -> None:
    from PIL import Image

    Image.fromarray(np.ascontiguousarray(pixels)).save(f, format="JPEG", quality=quality)


def _score_frames(video: Path, info: VideoInfo, decoder: DecodeTool, s: FrameSettings) -> list[float]:
    """Pass 1: one Blur_Score per decoded frame, from upright grey frames `scoring_width` wide."""
    width, height = scoring_request(info, s.scoring_width)
    frames = decoder.decode(video, width=width, height=height, pix_fmt="gray", select=None, timeout_s=s.tool_timeout_s)
    scores: list[float] = []
    with contextlib.closing(frames) if hasattr(frames, "close") else contextlib.nullcontext():
        for frame in frames:
            scores.append(laplacian_variance(upright(frame, info.rotation)))
    return scores


def _save_frames(
    video: Path, info: VideoInfo, paths: RunPaths, decoder: DecodeTool, s: FrameSettings, indices: list[int]
) -> int:
    """Pass 2: decode only the selected frames and write each to frames/ and match/.

    Returns the number of frames received; stops at the first frame past the selection.
    """
    width, height = saved_request(info, s.max_saved_edge)
    frames = decoder.decode(
        video, width=width, height=height, pix_fmt="rgb24", select=indices, timeout_s=s.tool_timeout_s
    )
    received = 0
    with contextlib.closing(frames) if hasattr(frames, "close") else contextlib.nullcontext():
        for frame in frames:
            if received == len(indices):
                return received + 1
            name = frame_name(indices[received])
            rgb = upright(frame, info.rotation)
            with atomic_open(paths.frames / name) as f:
                _write_jpeg(f, rgb, s.jpeg_quality)
            with atomic_open(paths.match / name) as f:
                _write_jpeg(f, equalize(to_grey(rgb)), s.jpeg_quality)
            received += 1
    return received


def select_and_save(
    video: Path, info: VideoInfo, paths: RunPaths, decoder: DecodeTool, s: FrameSettings
) -> FrameSelection:
    """Score every frame, pick one per Window, save the picks upright to frames/ and match/.

    frames/ and match/ are emptied first, and emptied again on any failure, so a failed step
    leaves no partial or stray file there (Requirements 4.1-4.11).
    """
    video = Path(video)
    for folder in (paths.frames, paths.match):
        reset_dir(paths.root, folder)
    try:
        try:
            scores = _score_frames(video, info, decoder, s)
        except ToolFailure as exc:
            raise _decode_failed(_failure_text(exc, s.tool_timeout_s)) from exc
        if not scores:
            raise _decode_failed(ZERO_FRAMES)

        windows = window_count(info.duration_s, s.frame_cap, s.windows_per_second)
        indices = select_frames(np.asarray(scores, dtype=np.float64), windows).tolist()
        if len(indices) < s.min_selected:
            raise StageError(
                "frames",
                f"only {len(indices)} frames were selected; at least {s.min_selected} are needed",
                ADVICE_TOO_FEW,
            )

        try:
            received = _save_frames(video, info, paths, decoder, s, indices)
        except ToolFailure as exc:
            raise _decode_failed(_failure_text(exc, s.tool_timeout_s)) from exc
        if received == 0:
            raise _decode_failed(ZERO_FRAMES)
        if received != len(indices):
            raise StageError("frames", f"decoding gave {received} of {len(indices)} selected frames", ADVICE_DECODE)
    except BaseException:
        for folder in (paths.frames, paths.match):
            reset_dir(paths.root, folder)
        raise

    return FrameSelection(
        decoded=len(scores),
        windows=windows,
        indices=tuple(indices),
        scores=tuple(scores[i] for i in indices),
        names=tuple(frame_name(i) for i in indices),
        saved_size=saved_size(info, s.max_saved_edge),
    )


def frames_counts(info: VideoInfo, selection: FrameSelection) -> dict:
    """The `counts` of the frames Step_Report (Requirements 3.1, 4.10). The frame cap, scoring
    width and longest saved edge are recorded under `settings` with `settings_dict(s)`."""
    return {
        "probe": probe_counts(info),
        "decoded": selection.decoded,
        "windows": selection.windows,
        "selected": len(selection.indices),
        "saved_size": list(selection.saved_size),
        "picks": [
            {"index": index, "name": name, "blur_score": score}
            for index, name, score in zip(selection.indices, selection.names, selection.scores, strict=True)
        ],
    }
