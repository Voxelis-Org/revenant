"""Solve_Check: keep only the Largest_Group of images tied by shared 3D points.

Requirements 7.1-7.8 (design: "Groups by union-find", "Model rewrite after dropping images").
Everything here is pure on ColmapModel arrays, apart from `apply_solve_check`, which reads the
mapper's model, writes `colmap/solved/` and deletes the dropped images' files.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from pipeline.colmap_io import (
    INVALID_POINT3D,
    SENSOR_CAMERA,
    ColmapModel,
    Frames,
    Images,
    Points3D,
    read_model,
    validate_links,
    write_model,
)
from pipeline.errors import StageError
from pipeline.fsutil import inside, reset_dir
from pipeline.paths import RunPaths
from pipeline.settings import CameraSettings

ADVICE_PATH = "film one slow, continuous path without quick turns, keeping part of the previous view in each new view"


@dataclass(frozen=True)
class SolveCheckResult:
    groups: int
    sizes: tuple[int, ...]  # descending
    kept: tuple[str, ...]  # ascending
    dropped: tuple[str, ...]  # ascending

    def counts(self) -> dict:
        """The `solve_check` entry of the cameras Step_Report (Requirement 7.8)."""
        return {
            "groups": self.groups,
            "sizes": list(self.sizes),
            "kept": len(self.kept),
            "dropped": len(self.dropped),
            "dropped_names": list(self.dropped),
        }


class SolveCheckError(StageError):
    """Requirement 7.7: too few images kept. Carries the result so the Step_Report can hold it."""

    def __init__(self, result: SolveCheckResult, selected: int) -> None:
        super().__init__("cameras", f"the camera solve kept {len(result.kept)} of {selected} frames", ADVICE_PATH)
        self.result = result
        self.selected = selected


# --- Groups ----------------------------------------------------------------------------------


def _observations(model: ColmapModel) -> tuple[np.ndarray, np.ndarray]:
    """Unique (3D point row, image row) pairs over all tracks, sorted by point row then image
    row. Several observations of one point in one image count once. Track elements naming an
    image that is not in the model are ignored."""
    im, pts = model.images, model.points3d
    ni = len(im.ids)
    if ni == 0 or len(pts.track_image) == 0:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
    tcounts = np.diff(pts.track_offsets).astype(np.int64)
    point_row = np.repeat(np.arange(len(pts.ids), dtype=np.int64), tcounts)
    order = np.argsort(im.ids, kind="stable")
    pos = np.minimum(np.searchsorted(im.ids[order], pts.track_image), ni - 1)
    found = im.ids[order][pos] == pts.track_image
    image_row = order[pos].astype(np.int64)
    codes = np.unique(point_row[found] * ni + image_row[found])
    return codes // ni, codes % ni


def shared_point_counts(model: ColmapModel) -> np.ndarray:
    """(I, I) int32: how many distinct 3D points each pair of images shares. Symmetric, zero
    diagonal. Cost is the sum over points of (images in its track) squared."""
    ni = len(model.images.ids)
    point, image = _observations(model)
    if len(point) == 0:
        return np.zeros((ni, ni), dtype=np.int32)
    starts = np.flatnonzero(np.r_[True, point[1:] != point[:-1]])
    lengths = np.diff(np.r_[starts, len(point)])
    codes = []
    for length in np.unique(lengths):
        if length < 2:
            continue
        rows = starts[lengths == length][:, None] + np.arange(length)[None, :]
        imgs = image[rows]  # (n_L, L), each row ascending
        a, b = np.triu_indices(int(length), 1)
        codes.append((imgs[:, a] * ni + imgs[:, b]).ravel())
    if not codes:
        return np.zeros((ni, ni), dtype=np.int32)
    shared = np.bincount(np.concatenate(codes), minlength=ni * ni).reshape(ni, ni)
    shared = shared + shared.T
    return shared.astype(np.int32)


def find_groups(model: ColmapModel, tie: int) -> list[np.ndarray]:
    """Groups of image rows joined by Ties (>= `tie` shared points), by union-find with path
    halving and union by size. Every image is in exactly one Group; each Group's rows are
    ascending, and Groups are ordered by their lowest row."""
    ni = len(model.images.ids)
    shared = shared_point_counts(model)
    parent = list(range(ni))
    size = [1] * ni

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    a_rows, b_rows = np.nonzero(np.triu(shared >= tie, 1))
    for a, b in zip(a_rows.tolist(), b_rows.tolist(), strict=True):
        ra, rb = find(a), find(b)
        if ra == rb:
            continue
        if size[ra] < size[rb]:
            ra, rb = rb, ra
        parent[rb] = ra
        size[ra] += size[rb]

    roots = np.array([find(i) for i in range(ni)], dtype=np.int64)
    groups: dict[int, list[int]] = {}
    for row, root in enumerate(roots.tolist()):
        groups.setdefault(root, []).append(row)
    return [np.array(rows, dtype=np.int64) for rows in sorted(groups.values(), key=lambda r: r[0])]


def largest_group(model: ColmapModel, groups: list[np.ndarray]) -> int:
    """Index into `groups` of the Largest_Group: most images, then most distinct 3D points
    observed by the Group, then the lowest image id in the Group. ValueError on no Group."""
    if not groups:
        raise ValueError("a model with no image has no Largest_Group")
    ni = len(model.images.ids)
    label = np.full(ni, -1, dtype=np.int64)
    for g, rows in enumerate(groups):
        label[rows] = g
    point, image = _observations(model)
    pair = np.unique(point * len(groups) + label[image])
    observed = np.bincount(pair % len(groups), minlength=len(groups))
    ids = model.images.ids.astype(np.int64)
    return min(
        range(len(groups)),
        key=lambda g: (-len(groups[g]), -int(observed[g]), int(ids[groups[g]].min())),
    )


# --- Rewrite ---------------------------------------------------------------------------------


def _member(values: np.ndarray, ids: np.ndarray) -> np.ndarray:
    return np.isin(values, ids)


def _slice_ragged(offsets: np.ndarray, keep_rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(element mask, new offsets) for keeping the rows `keep_rows` (bool) of a ragged array."""
    counts = np.diff(offsets).astype(np.int64)
    element = np.repeat(keep_rows, counts)
    new_offsets = np.zeros(int(keep_rows.sum()) + 1, dtype=np.int64)
    np.cumsum(counts[keep_rows], out=new_offsets[1:])
    return element, new_offsets


def drop_images(model: ColmapModel, keep_ids: np.ndarray) -> ColmapModel:
    """The model without the images whose ids are not in `keep_ids` (Requirements 7.4, 7.5).

    1. Images: kept records in their original order. 2. Tracks: elements of dropped images
    removed, keeping order; points left with no element deleted; the others unchanged.
    3. 2D links of kept images to deleted points become INVALID_POINT3D. 4. Frames: camera data
    of dropped images removed; frames left with no data deleted; rigs unchanged.
    5. validate_links. Returns `model` itself when every image is kept (7.6).
    """
    im, pts = model.images, model.points3d
    keep_ids = np.asarray(keep_ids).astype(np.uint32)
    keep_img = _member(im.ids, keep_ids)
    if keep_img.all():
        return model
    dropped_ids = im.ids[~keep_img]

    # 3D points and tracks.
    keep_elem = ~_member(pts.track_image, dropped_ids)
    tcounts = np.diff(pts.track_offsets).astype(np.int64)
    point_row = np.repeat(np.arange(len(pts.ids), dtype=np.int64), tcounts)
    new_tcounts = np.bincount(point_row[keep_elem], minlength=len(pts.ids))
    keep_pt = new_tcounts > 0
    t_offsets = np.zeros(int(keep_pt.sum()) + 1, dtype=np.int64)
    np.cumsum(new_tcounts[keep_pt], out=t_offsets[1:])
    points = Points3D(
        ids=pts.ids[keep_pt].copy(),
        xyz=pts.xyz[keep_pt].copy(),
        rgb=pts.rgb[keep_pt].copy(),
        error=pts.error[keep_pt].copy(),
        track_offsets=t_offsets,
        track_image=pts.track_image[keep_elem].copy(),
        track_p2d=pts.track_p2d[keep_elem].copy(),
    )

    # Images and their 2D points.
    p2d_keep, p_offsets = _slice_ragged(im.p2d_offsets, keep_img)
    p2d_point3d = im.p2d_point3d[p2d_keep].copy()
    deleted = pts.ids[~keep_pt]
    p2d_point3d[_member(p2d_point3d, deleted)] = np.uint64(INVALID_POINT3D)
    rows = np.flatnonzero(keep_img)
    images = Images(
        ids=im.ids[keep_img].copy(),
        qvec=im.qvec[keep_img].copy(),
        tvec=im.tvec[keep_img].copy(),
        camera_ids=im.camera_ids[keep_img].copy(),
        names=[im.names[r] for r in rows.tolist()],
        p2d_offsets=p_offsets,
        p2d_xy=im.p2d_xy[p2d_keep].copy(),
        p2d_point3d=p2d_point3d,
    )

    frames = model.frames
    if frames is not None:
        frames = _drop_frame_data(frames, dropped_ids)

    out = ColmapModel(cameras=model.cameras, images=images, points3d=points, rigs=model.rigs, frames=frames)
    validate_links(out)
    return out


def _drop_frame_data(f: Frames, dropped_ids: np.ndarray) -> Frames:
    dropped_data = (f.data_sensor_type == SENSOR_CAMERA) & _member(f.data_id, dropped_ids.astype(np.uint64))
    counts = np.diff(f.data_offsets).astype(np.int64)
    frame_row = np.repeat(np.arange(len(f.ids), dtype=np.int64), counts)
    removed = np.bincount(frame_row[dropped_data], minlength=len(f.ids))
    left = counts - removed
    keep_frame = ~((removed > 0) & (left == 0))
    keep_data = ~dropped_data & keep_frame[frame_row]
    offsets = np.zeros(int(keep_frame.sum()) + 1, dtype=np.int64)
    np.cumsum(left[keep_frame], out=offsets[1:])
    return Frames(
        ids=f.ids[keep_frame].copy(),
        rig_ids=f.rig_ids[keep_frame].copy(),
        rig_from_world=f.rig_from_world[keep_frame].copy(),
        data_offsets=offsets,
        data_sensor_type=f.data_sensor_type[keep_data].copy(),
        data_sensor_id=f.data_sensor_id[keep_data].copy(),
        data_id=f.data_id[keep_data].copy(),
    )


# --- The check -------------------------------------------------------------------------------


def solve_check(model: ColmapModel, tie: int) -> tuple[ColmapModel, SolveCheckResult]:
    """Keep exactly the Largest_Group (Requirements 7.1-7.3, 7.6). A model with no image gives
    zero Groups and keeps nothing."""
    groups = find_groups(model, tie)
    sizes = tuple(sorted((len(g) for g in groups), reverse=True))
    if not groups:
        return model, SolveCheckResult(groups=0, sizes=(), kept=(), dropped=())
    best = largest_group(model, groups)
    keep_rows = groups[best]
    keep_mask = np.zeros(len(model.images.ids), dtype=bool)
    keep_mask[keep_rows] = True
    names = model.images.names
    kept = tuple(sorted(names[r] for r in np.flatnonzero(keep_mask).tolist()))
    dropped = tuple(sorted(names[r] for r in np.flatnonzero(~keep_mask).tolist()))
    checked = drop_images(model, model.images.ids[keep_mask])
    return checked, SolveCheckResult(groups=len(groups), sizes=sizes, kept=kept, dropped=dropped)


def too_few(kept: int, selected: int, s: CameraSettings) -> bool:
    """Requirement 7.7: fewer than `min_kept_share` of the selected frames, or fewer than `min_kept`."""
    return kept < s.min_kept or kept < s.min_kept_share * selected


def apply_solve_check(
    paths: RunPaths, model_dir: Path, selected: int, s: CameraSettings
) -> tuple[ColmapModel, SolveCheckResult]:
    """Run the Solve_Check on the mapper's model in `model_dir` (left unchanged).

    Too few kept images raise SolveCheckError (7.7) before anything is written or deleted.
    Otherwise the checked model goes to `colmap/solved/` and the dropped images' files are
    deleted from `frames/` and `match/` (7.4); the names are checked to stay in those folders.
    """
    model = read_model(model_dir)
    checked, result = solve_check(model, s.tie_points)
    if too_few(len(result.kept), selected, s):
        raise SolveCheckError(result, selected)
    reset_dir(paths.root, paths.solved)
    write_model(paths.solved, checked)
    for name in result.dropped:
        for folder in (paths.frames, paths.match):
            target = inside(folder, folder / name)
            if target.is_file():
                target.unlink()
    return checked, result
