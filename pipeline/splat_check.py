"""Splat_Checker: confirm the result is a valid trained splat (Requirements 14.1-14.9, 14.11).

One pass over `splat/clean.ply` hashes exactly the bytes it reads, so the SHA-256 and the
size describe the checked bytes (14.7). Every reason is collected before the decision
(design: "Splat check and the untrained-point-cloud test"). Rows are read in chunks and the
result positions are queried against a KD-tree of the scene's 3D points in chunks (14.11).
"""

from __future__ import annotations

import hashlib
import os
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

import numpy as np

from pipeline.colmap_io import read_model
from pipeline.errors import PlyFormatError, StageError
from pipeline.settings import CheckSettings
from pipeline.splat_ply import (
    HEADER_LIMIT,
    PlyHeader,
    SplatLayout,
    _layout_from_header,
    _parse_header_bytes,
    layout_problems,
    standard_names,
)
from pipeline.tools import KDTree, KDTreeFactory

ADVICE = "film again with steadier motion and more of the place in view"
_F_REST = re.compile(r"^f_rest_(\d+)$")
_HASH_BLOCK = 1 << 20
# Bytes per value of each PLY scalar type, to size the body of a header with faults.
_TYPE_BYTES = {
    **dict.fromkeys(("char", "uchar", "int8", "uint8"), 1),
    **dict.fromkeys(("short", "ushort", "int16", "uint16"), 2),
    **dict.fromkeys(("int", "uint", "int32", "uint32", "float", "float32"), 4),
    **dict.fromkeys(("double", "float64"), 8),
}


@dataclass(frozen=True)
class CheckResult:
    ok: bool
    reasons: tuple[str, ...]
    gaussians: int | None
    sh_degree: int | None
    sha256: str
    size_bytes: int
    missing: tuple[str, ...]  # required properties found missing (14.2)


def missing_properties(names: Sequence[str]) -> tuple[str, ...]:
    """Required properties absent from `names`, in standard order (14.2).

    The SH degree is the smallest valid f_rest count above the highest f_rest index present,
    so removing any one f_rest_j still yields the file's own degree.
    """
    present = set(names)
    idx = [int(m.group(1)) for n in present if (m := _F_REST.match(n))]
    if not idx:
        c = 0
    elif max(idx) >= 45:
        c = 45
    else:
        c = min(v for v in (9, 24, 45) if v > max(idx))
    d = {0: 0, 9: 1, 24: 2, 45: 3}[c]
    return tuple(n for n in standard_names(d, normals=False) if n not in present)


def check_error(result: CheckResult) -> StageError:
    """The Stage_Error for a rejected result, listing every reason (14.6)."""
    return StageError("check", "the result is not a valid trained splat: " + "; ".join(result.reasons), ADVICE)


def _hash_rest(f: BinaryIO, h: hashlib._Hash) -> int:
    """Hash every remaining byte; returns how many there were."""
    total = 0
    while block := f.read(_HASH_BLOCK):
        h.update(block)
        total += len(block)
    return total


def _row_bytes(header: PlyHeader) -> int | None:
    sizes = [_TYPE_BYTES.get(ptype) for ptype, _ in header.properties]
    return None if any(s is None for s in sizes) else sum(sizes)  # type: ignore[misc]


class _Untrained:
    """The untrained-point-cloud test, fed chunk by chunk (14.5, 14.9)."""

    def __init__(self, scene_sparse0: Path, s: CheckSettings, kdtree_factory: KDTreeFactory) -> None:
        self.tol = s.position_rel_tol
        self.error: str | None = None
        self.points: np.ndarray | None = None
        self.tree: KDTree | None = None
        self.trained = False  # a position with no scene point within tolerance was seen
        self.seen = 0
        try:
            xyz = read_model(Path(scene_sparse0)).points3d.xyz
        except Exception as exc:  # any failure to read the model means the check cannot run
            self.error = f"{type(exc).__name__}: {exc}"
            return
        self.points = np.asarray(xyz, dtype=np.float64).astype(np.float32).astype(np.float64)
        if len(self.points):
            self.tree = kdtree_factory(self.points)

    def feed(self, positions: np.ndarray) -> None:
        if self.error is not None or self.trained or len(positions) == 0:
            return
        self.seen += len(positions)
        r = np.asarray(positions, dtype=np.float64)
        if self.tree is None or not np.isfinite(r).all():
            self.trained = True
            return
        t = self.tol * np.maximum(1.0, np.abs(r))
        hits = self.tree.query_ball_point(r, t.max(axis=1), np.inf)
        lens = np.fromiter((len(c) for c in hits), dtype=np.int64, count=len(r))
        if (lens == 0).any():
            self.trained = True
            return
        cand = np.concatenate([np.asarray(c, dtype=np.int64) for c in hits])
        owner = np.repeat(np.arange(len(r)), lens)
        close = (np.abs(r[owner] - self.points[cand]) <= t[owner]).all(axis=1)  # type: ignore[index]
        if (np.bincount(owner, weights=close, minlength=len(r)) == 0).any():
            self.trained = True

    def reason(self) -> str | None:
        if self.error is not None:
            return f"the untrained-point-cloud check could not run: {self.error}"
        if self.seen and not self.trained:
            return "untrained point cloud: every position matches a 3D point of the scene"
        return None


def check_splat(clean: Path, scene_sparse0: Path, s: CheckSettings, kdtree_factory: KDTreeFactory) -> CheckResult:
    """Check `clean` against the rules of Requirement 14 in one hashing pass."""
    clean = Path(clean)
    label = clean.name
    h = hashlib.sha256()
    reasons: list[str] = []
    missing: tuple[str, ...] = ()
    gaussians: int | None = None
    sh_degree: int | None = None
    size = 0
    try:
        f = open(clean, "rb")  # noqa: SIM115 - closed in the finally below
    except FileNotFoundError:
        return CheckResult(False, (f"{label} is missing",), None, None, "", 0, ())
    try:
        head = f.read(HEADER_LIMIT)
        if not head:
            return CheckResult(False, (f"{label} is 0 bytes",), None, None, h.hexdigest(), 0, ())
        try:
            header = _parse_header_bytes(head, clean)
        except PlyFormatError as exc:
            if exc.message.startswith("format "):
                reasons.append(f"{label} is not binary little-endian ({exc.message})")
            else:
                reasons.append(f"{label} does not read as a Splat_PLY: {exc.message}")
            f.seek(0)
            size = _hash_rest(f, h)
            return CheckResult(False, tuple(reasons), None, None, h.hexdigest(), size, ())

        h.update(head[: header.body_offset])
        size = header.body_offset
        f.seek(header.body_offset)
        body = os.fstat(f.fileno()).st_size - header.body_offset
        n = header.elements[0][1]
        gaussians = n

        names = [name for _, name in header.properties]
        missing = missing_properties(names)
        problems = layout_problems(header)
        layout: SplatLayout | None = None
        if missing:
            reasons.append("missing required properties: " + ", ".join(missing))
        reasons += [p for p in problems if not p.startswith("missing property ")]
        if not problems:
            layout = _layout_from_header(header)
            sh_degree = layout.sh_degree

        row_bytes = layout.row_bytes if layout else _row_bytes(header)
        if row_bytes is not None and body != n * row_bytes:
            reasons.append(
                f"{label} holds {body} bytes of vertex data; the header declares "
                f"{n} x {row_bytes} = {n * row_bytes} bytes"
            )

        values_reason: str | None = None
        untrained: _Untrained | None = None
        if layout is None:
            why = "a required property is missing" if missing else "the layout is not a Splat_PLY layout"
            values_reason = f"value and untrained-point-cloud checks were skipped because {why}"
        elif body < n * layout.row_bytes:
            values_reason = "value and untrained-point-cloud checks were skipped because the vertex data is short"
        else:
            untrained = _Untrained(scene_sparse0, s, kdtree_factory)
            values_reason, read = _check_values(f, h, layout, s, untrained)
            size += read
        if values_reason:
            reasons.append(values_reason)
        if n < s.min_gaussians:
            reasons.append(f"the result has {n} Gaussians; the minimum is {s.min_gaussians}")
        if untrained is not None and (r := untrained.reason()):
            reasons.append(r)
        size += _hash_rest(f, h)
    finally:
        f.close()
    return CheckResult(
        ok=not reasons,
        reasons=tuple(reasons),
        gaussians=gaussians,
        sh_degree=sh_degree,
        sha256=h.hexdigest(),
        size_bytes=size,
        missing=missing,
    )


def _check_values(
    f: BinaryIO, h: hashlib._Hash, layout: SplatLayout, s: CheckSettings, untrained: _Untrained
) -> str | None:
    """Read and hash the declared rows in chunks; the 14.3 reason, if any. Feeds `untrained`."""
    n, p = layout.vertex_count, len(layout.names)
    required = [layout.column(name) for name in standard_names(layout.sh_degree, normals=False)]
    rot = [layout.column(f"rot_{i}") for i in range(4)]
    xyz = [layout.column(a) for a in ("x", "y", "z")]
    chunk = max(1, s.chunk)
    buf = np.empty((min(chunk, max(n, 1)), p), dtype="<f4")
    view = memoryview(buf).cast("B")
    bad_count, first_bad, read = 0, None, 0
    for start in range(0, n, chunk):
        rows_n = min(chunk, n - start)
        want = rows_n * p * 4
        got = f.readinto(view[:want])
        h.update(view[:got])
        read += got
        if got < want:  # the file shrank after fstat
            return "the vertex data ended early while it was read", read
        rows = buf[:rows_n]
        with np.errstate(over="ignore", invalid="ignore"):
            norm = np.linalg.norm(rows[:, rot].astype(np.float64), axis=1)
        bad = ~np.isfinite(rows[:, required]).all(axis=1) | ~(norm >= s.rot_zero_norm)
        if bad.any():
            if first_bad is None:
                first_bad = start + int(np.argmax(bad))
            bad_count += int(bad.sum())
        untrained.feed(rows[:, xyz])
    if bad_count:
        return (
            f"{bad_count} Gaussians have a NaN or infinite required property or a rotation with norm "
            f"below {s.rot_zero_norm:g}; the first is index {first_bad}"
        ), read
    return None, read
