"""Web_Splat: a Splat_PLY as the antimatter15 `.splat` file that browsers load (the public demo's 3D view).

The format has no header: 32 bytes per Gaussian, little-endian,

    position  float32 x 3
    scale     float32 x 3   exp of the PLY's log scales
    colour    uint8 x 4     rgb = clip(0.5 + SH_C0 * f_dc, 0, 1) * 255, alpha = sigmoid(opacity) * 255
    rotation  uint8 x 4     the unit quaternion (w, x, y, z) mapped by q * 128 + 128, clipped to 0..255

as written by antimatter15/splat's convert.py and read by GaussianSplats3D's SplatParser (which
decodes (v - 128) / 128 and normalises). View-dependent colour (f_rest) is dropped: the format
holds one colour per Gaussian. Values are rounded to the nearest step, not truncated.

A splat is cut to a budget for the web: rows are ranked by `importance` and the top ones kept,
except that rows of a `keep` mask always stay (a diff's tinted Gaussians survive any cut). The
file lists the written rows by descending importance, as convert.py does. Pure numpy.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from pipeline.diff import ADDED, APPEARANCE, REMOVED, SH_C0, UNFILMED, sigmoid
from pipeline.fsutil import atomic_write_bytes
from pipeline.splat_ply import GaussianArrays

ROW_DTYPE = np.dtype(
    [("position", "<f4", (3,)), ("scale", "<f4", (3,)), ("rgba", "u1", (4,)), ("rotation", "u1", (4,))]
)
ROW_BYTES = 32  # antimatter15 .splat row: 12 + 12 + 4 + 4 bytes
assert ROW_DTYPE.itemsize == ROW_BYTES
CHANGE_COLUMN = "change"  # the label column pipeline.diff.concat writes into diff.ply


@dataclass(frozen=True)
class WebSplatSettings:
    """Budgets of the public demo's `.splat` files."""

    # Gaussians per file. Three files (diff, before, after) of 250,000 x 32 B = 8 MB each stay
    # within the demo's ~24 MB download budget (the public demo's target); the
    # desk splats hold 841,571 to 864,312 Gaussians (outputs/_diffs/test2-a__test2-b/diff.json).
    budget: int = 250_000
    # diff.ply labels (pipeline.diff) written whatever the budget: added (green), removed (red),
    # changed appearance (amber) and unfilmed (grey). 22,245 Gaussians in the test2-a -> test2-b
    # diff (diff.json counts; that run had no colour check).
    keep_labels: tuple[int, ...] = (ADDED, REMOVED, APPEARANCE, UNFILMED)


@dataclass(frozen=True)
class WebSplatResult:
    """One encoded file and where its rows came from."""

    data: bytes
    rows: np.ndarray  # (M,) int64: the input row of each written Gaussian, in file order
    input_gaussians: int
    invalid: int  # rows left out because they cannot be drawn (non-finite value or zero quaternion)
    kept: int  # rows of the keep mask written (every valid one)

    @property
    def gaussians(self) -> int:
        return len(self.rows)

    def counts(self) -> dict:
        """Plain-JSON counts for reports."""
        return {
            "input_gaussians": self.input_gaussians,
            "invalid": self.invalid,
            "kept": self.kept,
            "gaussians": self.gaussians,
            "bytes": len(self.data),
        }


@dataclass(frozen=True)
class WebSplat:
    """A decoded `.splat` file (tests and checks)."""

    positions: np.ndarray  # (N, 3) float32
    scales: np.ndarray  # (N, 3) float32, linear
    rgba: np.ndarray  # (N, 4) uint8
    rotations: np.ndarray  # (N, 4) float64 (w, x, y, z), normalised as GaussianSplats3D does


def importance(g: GaussianArrays) -> np.ndarray:
    """(N,) float64: opacity times the footprint of the two largest axes, exp(log s_a + log s_b).

    antimatter15's convert.py ranks by volume (all three axes) times opacity; that puts round fuzz
    ahead of the flat discs that make up a trained surface, so the footprint is used instead.
    """
    log_scales = np.sort(np.asarray(g.scales, dtype=np.float64), axis=1)
    with np.errstate(over="ignore", invalid="ignore"):
        return sigmoid(g.opacity) * np.exp(log_scales[:, 1] + log_scales[:, 2])


def diff_keep_mask(g: GaussianArrays, labels: tuple[int, ...] = WebSplatSettings.keep_labels) -> np.ndarray:
    """(N,) bool: the Gaussians whose `change` label (pipeline.diff) is one of `labels`."""
    change = g.extras.get(CHANGE_COLUMN)
    if change is None:
        raise ValueError(f"the splat has no {CHANGE_COLUMN!r} column; only a diff.ply written by pipeline.diff has one")
    return np.isin(np.asarray(change).round().astype(np.int64), np.asarray(labels, dtype=np.int64))


def _valid_rows(g: GaussianArrays) -> np.ndarray:
    """Rows a browser can draw: every value finite, scales finite as float32 after exp, quaternion
    not zero."""
    with np.errstate(over="ignore", invalid="ignore"):
        ok = np.isfinite(g.positions).all(axis=1) & np.isfinite(g.f_dc).all(axis=1) & np.isfinite(g.opacity)
        linear = np.exp(np.asarray(g.scales, dtype=np.float64)).astype(np.float32)
        ok &= np.isfinite(linear).all(axis=1)
        rot = np.asarray(g.rotations, dtype=np.float64)
        ok &= np.isfinite(rot).all(axis=1) & (np.linalg.norm(np.nan_to_num(rot), axis=1) > 0)
    return ok


def select_rows(score: np.ndarray, keep: np.ndarray, budget: int) -> np.ndarray:
    """Rows to write, by descending `score` (ties in row order): every `keep` row, then the
    highest-scoring others until `budget` rows are chosen. Pure."""
    forced = np.flatnonzero(keep)
    others = np.flatnonzero(~keep)
    room = max(0, budget - len(forced))
    if room < len(others):
        others = others[np.argsort(-score[others], kind="stable")[:room]]
    chosen = np.sort(np.concatenate([forced, others]))
    return chosen[np.argsort(-score[chosen], kind="stable")]


def _encode_rows(g: GaussianArrays, rows: np.ndarray) -> bytes:
    out = np.zeros(len(rows), dtype=ROW_DTYPE)
    out["position"] = g.positions[rows]
    out["scale"] = np.exp(np.asarray(g.scales[rows], dtype=np.float64))
    rgb = np.clip(0.5 + SH_C0 * np.asarray(g.f_dc[rows], dtype=np.float64), 0.0, 1.0)
    alpha = sigmoid(g.opacity[rows])[:, None]
    out["rgba"] = np.round(np.concatenate([rgb, alpha], axis=1) * 255.0).astype(np.uint8)
    q = np.asarray(g.rotations[rows], dtype=np.float64)
    q = q / np.linalg.norm(q, axis=1, keepdims=True)
    out["rotation"] = np.clip(np.round(q * 128.0 + 128.0), 0, 255).astype(np.uint8)
    return out.tobytes()


def to_web_splat(g: GaussianArrays, budget: int, keep: np.ndarray | None = None) -> WebSplatResult:
    """`g` as `.splat` bytes, cut to `budget` Gaussians; every valid row of `keep` is written even
    when they alone exceed the budget. Raises ValueError on an empty splat or a bad argument."""
    n = len(g.positions)
    if n == 0:
        raise ValueError("the splat has no Gaussians to export")
    if isinstance(budget, bool) or not isinstance(budget, int | np.integer) or budget < 1:
        raise ValueError(f"budget must be a whole number of at least 1, got {budget!r}")
    keep = np.zeros(n, dtype=bool) if keep is None else np.asarray(keep)
    if keep.shape != (n,) or keep.dtype != bool:
        raise ValueError(f"keep must be a ({n},) bool mask, got shape {keep.shape} and dtype {keep.dtype}")
    valid = _valid_rows(g)
    if not valid.any():
        raise ValueError(f"none of the {n} Gaussians can be drawn (non-finite values or zero quaternions)")
    index = np.flatnonzero(valid)
    picked = select_rows(importance(g)[index], keep[index], int(budget))
    rows = index[picked].astype(np.int64)
    return WebSplatResult(
        data=_encode_rows(g, rows),
        rows=rows,
        input_gaussians=n,
        invalid=int(n - len(index)),
        kept=int((keep & valid).sum()),
    )


def write_web_splat(path: Path, g: GaussianArrays, budget: int, keep: np.ndarray | None = None) -> WebSplatResult:
    """`to_web_splat`, written to `path` atomically."""
    result = to_web_splat(g, budget, keep)
    atomic_write_bytes(Path(path), result.data)
    return result


def decode_web_splat(data: bytes) -> WebSplat:
    """Read `.splat` bytes back; ValueError unless the length is a whole number of rows."""
    if len(data) % ROW_BYTES:
        raise ValueError(f"{len(data)} bytes is not a whole number of {ROW_BYTES}-byte .splat rows")
    rec = np.frombuffer(data, dtype=ROW_DTYPE)
    q = (rec["rotation"].astype(np.float64) - 128.0) / 128.0
    norm = np.linalg.norm(q, axis=1, keepdims=True)
    return WebSplat(
        positions=rec["position"].astype(np.float32),
        scales=rec["scale"].astype(np.float32),
        rgba=rec["rgba"].copy(),
        rotations=np.divide(q, norm, out=np.zeros_like(q), where=norm > 0),
    )
