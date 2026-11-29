"""Cleaner: remove non-finite, faint, isolated and unsupported Gaussians (Requirement 13).

Two streaming passes over `splat/trained.ply` (design: "Cleanup"). Pass A keeps, for the
whole splat, only positions, opacities and per-Gaussian flags (13.12). The k-nearest
queries go to an injected KD-tree in chunks (13.13). Pass B copies the kept rows of each
chunk, in order, through `write_rows` (13.7, 13.14). The rules use positions, opacities,
global scene statistics and training cameras, so the output does not depend on chunk size (13.15).
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from pipeline.errors import ColmapFormatError, PlyFormatError, StageError
from pipeline.scene import TrainingScene, read_scene
from pipeline.settings import CleanSettings
from pipeline.splat_ply import SplatLayout, iter_rows, parse_header, read_layout, write_rows
from pipeline.tools import KDTree, KDTreeFactory

ADVICE_RETRAIN = "re-run the train step"
ADVICE_MORE_VIEW = "film again with more of the place in view"
ADVICE_STEADIER = "film again with steadier motion"


@dataclass(frozen=True)
class CleanCounts:
    input: int
    nonfinite: int  # removed by criterion 1
    faint: int  # removed by criterion 2
    isolated: int  # removed by criterion 3
    guard_kept: int  # faint Gaussians that survive every rule thanks to the guard
    kept: int
    removed_share: float
    cell_edge: float
    median_mean_distance: float
    outside_capture: int = 0  # removed after the other criteria


@dataclass(frozen=True)
class CleanMasks:
    """Per finite Gaussian, in the order of the finite subset."""

    mean_distance: np.ndarray  # (F,) float64, mean distance to the k nearest others
    faint: np.ndarray  # (F,) bool, alpha strictly below the cut (13.2)
    isolated: np.ndarray  # (F,) bool, mean distance strictly above factor x median (13.3)
    guarded: np.ndarray  # (F,) bool, faint and in a guarded Cell (13.4)
    median_mean_distance: float
    cell_edge: float


def _sigmoid(x: np.ndarray) -> np.ndarray:
    """Sigmoid in float64 without overflow."""
    x = np.asarray(x, dtype=np.float64)
    out = np.empty_like(x)
    pos = x >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    e = np.exp(x[~pos])
    out[~pos] = e / (1.0 + e)
    return out


def mean_neighbour_distance(positions: np.ndarray, tree: KDTree, k: int, chunk: int) -> np.ndarray:
    """Mean distance from each position to its `k` nearest other positions.

    Queries `k + 1` neighbours (the point itself is at distance 0) with at most `chunk`
    positions per call. `sum / k` is exact with duplicates too: if the point itself is not
    among the results, at least k + 1 points sit at distance 0 and every distance is 0.
    """
    if chunk < 1:
        raise ValueError(f"chunk must be at least 1, got {chunk}")
    n = len(positions)
    out = np.empty(n, dtype=np.float64)
    for start in range(0, n, chunk):
        stop = min(start + chunk, n)
        d, _ = tree.query(positions[start:stop], k=k + 1)
        out[start:stop] = np.asarray(d, dtype=np.float64).reshape(stop - start, k + 1).sum(axis=1) / k
    return out


def cell_guard(
    positions: np.ndarray,
    alpha: np.ndarray,
    faint: np.ndarray,
    edge: float,
    min_count: int,
    share: float,
) -> np.ndarray:
    """Faint Gaussians whose Cell holds >= `min_count` centres and where faint Gaussians hold
    strictly more than `share` of the Cell's Paint (13.4). Bool per finite Gaussian.

    Cells form a grid of edge `edge` anchored at the origin. Floored coordinates stay float64
    (not int64) so that no huge position can overflow; equal floors mean the same Cell. When
    `edge` is 0 a Cell is one exact position.
    """
    n = len(positions)
    if n == 0:
        return np.zeros(0, dtype=bool)
    pos = np.asarray(positions, dtype=np.float64)
    if edge > 0:
        cell = np.floor(pos / edge)
    else:
        cell = pos + 0.0  # -0.0 and 0.0 are the same position
    _, inverse = np.unique(cell, axis=0, return_inverse=True)
    inverse = np.asarray(inverse).reshape(-1)
    del cell
    alpha = np.asarray(alpha, dtype=np.float64)
    count = np.bincount(inverse)
    paint = np.bincount(inverse, weights=alpha)
    faint_paint = np.bincount(inverse, weights=alpha * faint)
    guarded_cell = (count >= min_count) & (faint_paint > share * paint)
    return np.asarray(faint, dtype=bool) & guarded_cell[inverse]


def clean_masks(
    positions: np.ndarray, alpha: np.ndarray, s: CleanSettings, kdtree_factory: KDTreeFactory
) -> CleanMasks:
    """Criteria 2 to 4 on the finite subset: positions (F, 3) and sigmoid opacities (F,)."""
    tree = kdtree_factory(positions)
    mean_d = mean_neighbour_distance(positions, tree, s.neighbours, s.chunk)
    del tree
    med = float(np.median(mean_d))
    isolated = mean_d > s.isolation_factor * med
    faint = alpha < s.opacity_cut
    edge = s.cell_edge_factor * med
    guarded = cell_guard(positions, alpha, faint, edge, s.guard_min_count, s.guard_share)
    return CleanMasks(
        mean_distance=mean_d,
        faint=faint,
        isolated=isolated,
        guarded=guarded,
        median_mean_distance=med,
        cell_edge=float(edge),
    )


def _unreadable(problem: str) -> StageError:
    return StageError("clean", f"splat/trained.ply could not be read: {problem}", ADVICE_RETRAIN)


def _read_layout(trained: Path, cap: int) -> SplatLayout:
    """The layout, with the cap checked before any vertex data is read (13.17, 13.9)."""
    try:
        header = parse_header(trained)
    except PlyFormatError as exc:
        raise _unreadable(exc.message) from exc
    except OSError as exc:
        raise _unreadable(f"{type(exc).__name__}: {exc.strerror or exc}") from exc
    count = header.elements[0][1]
    if count > cap:
        raise StageError("clean", f"the trained splat has {count:,} Gaussians; the cap is {cap:,}", ADVICE_RETRAIN)
    try:
        return read_layout(trained)
    except PlyFormatError as exc:
        raise _unreadable(exc.message) from exc
    except OSError as exc:
        raise _unreadable(f"{type(exc).__name__}: {exc.strerror or exc}") from exc


def _rows(trained: Path, layout: SplatLayout, chunk: int) -> Iterator[tuple[int, np.ndarray]]:
    try:
        yield from iter_rows(trained, layout, chunk)
    except PlyFormatError as exc:
        raise _unreadable(exc.message) from exc


def _drop_outside_capture(positions: np.ndarray, keep: np.ndarray, scene: TrainingScene, s: CleanSettings) -> int:
    """Update kept centres by projecting them into the training cameras in bounded batches."""
    matrices = scene.world_to_cam
    sizes = scene.sizes
    intrinsics = scene.K
    usable = (
        np.isfinite(matrices).all(axis=(1, 2))
        & np.isfinite(intrinsics).all(axis=(1, 2))
        & (intrinsics[:, 0, 0] > 0)
        & (intrinsics[:, 1, 1] > 0)
        & (sizes > 0).all(axis=1)
    )
    views = np.flatnonzero(usable)
    if len(views) < s.min_camera_views:
        raise StageError("clean", "too few valid training cameras to check capture coverage", ADVICE_MORE_VIEW)

    removed = 0
    for start in range(0, len(positions), s.chunk):
        mask = keep[start : start + s.chunk]
        candidates = np.flatnonzero(mask)
        xyz = positions[start : start + s.chunk][candidates]
        hits = np.zeros(len(candidates), dtype=np.int32)
        pending = np.arange(len(candidates))
        for view in views:
            if not pending.size:
                break
            pose, k = matrices[view], intrinsics[view]
            width, height = sizes[view]
            x, y, z = (np.einsum("ij,kj->ik", xyz[pending], pose[:3, :3]) + pose[:3, 3]).T
            # Compare homogeneous pixel coordinates to the frame edges before dividing by depth.
            u, v = k[0, 0] * x + k[0, 2] * z, k[1, 1] * y + k[1, 2] * z
            inside = (z > 0) & (u >= 0) & (u < width * z) & (v >= 0) & (v < height * z)
            hits[pending[inside]] += 1
            pending = pending[hits[pending] < s.min_camera_views]
        mask[candidates[pending]] = False
        removed += len(pending)
    return removed


def clean_splat(
    trained: Path, out: Path, s: CleanSettings, kdtree_factory: KDTreeFactory, *, scene_dir: Path | None = None
) -> CleanCounts:
    """Clean `trained` into `out` (atomic). Raises a clean Stage_Error and writes nothing on
    a refused input (13.6, 13.9, 13.10, 13.17). Never writes to `trained`.
    Pass the training scene to apply camera coverage. Standalone PLY cleanup can omit it."""
    trained, out = Path(trained), Path(out)
    layout = _read_layout(trained, s.gaussian_cap)
    n = layout.vertex_count
    cx, cy, cz = (layout.column(a) for a in ("x", "y", "z"))
    co = layout.column("opacity")

    # Pass A: finite flags, positions and opacities of the finite rows.
    finite = np.zeros(n, dtype=bool)
    positions = np.empty((n, 3), dtype=np.float32)
    opacity = np.empty(n, dtype=np.float32)
    f = 0
    for start, rows in _rows(trained, layout, s.chunk):
        ok = np.isfinite(rows).all(axis=1)
        finite[start : start + len(rows)] = ok
        good = rows[ok]
        positions[f : f + len(good)] = good[:, [cx, cy, cz]]
        opacity[f : f + len(good)] = good[:, co]
        f += len(good)
        del good
    positions = positions[:f]
    alpha = _sigmoid(opacity[:f])
    del opacity

    if f < s.neighbours + 1:
        raise StageError("clean", f"only {f} Gaussians have finite values", ADVICE_MORE_VIEW)

    m = clean_masks(positions, alpha, s, kdtree_factory)
    del alpha
    r2 = m.faint & ~m.guarded
    r3 = ~r2 & m.isolated
    keep_finite = ~(r2 | r3)
    outside_capture = 0
    if scene_dir is not None and s.min_camera_views > 0:
        try:
            scene = read_scene(scene_dir)
        except (ColmapFormatError, OSError) as exc:
            raise StageError(
                "clean", f"the training cameras could not be read: {exc}", "re-run the camera solve"
            ) from exc
        outside_capture = _drop_outside_capture(positions, keep_finite, scene, s)
    del positions

    keep = finite.copy()
    keep[finite] = keep_finite
    kept = int(keep.sum())
    removed_share = (n - kept) / n
    counts = CleanCounts(
        input=n,
        nonfinite=n - f,
        faint=int(r2.sum()),
        isolated=int(r3.sum()),
        guard_kept=int((m.guarded & keep_finite).sum()),
        kept=kept,
        removed_share=removed_share,
        cell_edge=m.cell_edge,
        median_mean_distance=m.median_mean_distance,
        outside_capture=outside_capture,
    )
    if removed_share > s.max_removed_share:
        raise StageError(
            "clean",
            f"cleanup would remove {100 * removed_share:.2f} % of the Gaussians; "
            f"the limit is {100 * s.max_removed_share:g} %",
            ADVICE_STEADIER,
        )

    # Pass B: copy the kept rows of each chunk, in order.
    def kept_chunks() -> Iterator[np.ndarray]:
        for start, rows in _rows(trained, layout, s.chunk):
            yield rows[keep[start : start + len(rows)]]

    write_rows(out, layout.names, kept, kept_chunks())
    return counts
