"""PLY_IO: read and write Splat_PLY files, the standard 3DGS layout (Requirements 12.1-12.7).

A faithful serialiser: values move as raw little-endian float32, so NaN payloads and
infinities survive (12.3). Reading streams through one reused buffer with `readinto`, never
np.memmap, because mapped pages count toward the child process's RSS (design: "Splat_PLY
header and chunked IO"). Writing streams through `atomic_open` (12.7).
"""

from __future__ import annotations

import os
import re
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from pipeline.errors import PlyFormatError
from pipeline.fsutil import atomic_open

HEADER_LIMIT = 64 * 1024  # bytes read at most while looking for end_header (design)
FORMAT = "binary_little_endian 1.0"
FLOAT_TYPES = ("float", "float32")
F_REST_COUNTS = {0: 0, 9: 1, 24: 2, 45: 3}  # number of f_rest_* properties -> SH degree
RESERVED = re.compile(r"^(f_dc|f_rest|scale|rot)_\d+$")
_EXTRA_NAME = re.compile(r"^[!-~]+$")  # printable ASCII without spaces: one PLY header token
_WRITE_CHUNK = 65_536  # rows per chunk when write_splat streams (about 16 MB at SH 3)


@dataclass(frozen=True)
class PlyHeader:
    """What the header says, before layout validation."""

    path: Path
    fmt: str
    elements: tuple[tuple[str, int], ...]
    properties: tuple[tuple[str, str], ...]  # (type, name) of the vertex element
    body_offset: int


@dataclass(frozen=True)
class SplatLayout:
    """A validated Splat_PLY vertex layout."""

    names: tuple[str, ...]
    sh_degree: int
    has_normals: bool
    extras: tuple[str, ...]
    vertex_count: int
    body_offset: int

    @property
    def row_bytes(self) -> int:
        return 4 * len(self.names)

    def column(self, name: str) -> int:
        return self.names.index(name)


@dataclass
class GaussianArrays:
    sh_degree: int  # 0..3
    positions: np.ndarray  # (N, 3) float32  x y z
    normals: np.ndarray | None  # (N, 3) float32  nx ny nz, or None
    f_dc: np.ndarray  # (N, 3) float32
    f_rest: np.ndarray  # (N, 3, K) float32, K = (d+1)^2 - 1; [:, c, :] is channel c
    opacity: np.ndarray  # (N,) float32, logit
    scales: np.ndarray  # (N, 3) float32, log
    rotations: np.ndarray  # (N, 4) float32, (w, x, y, z), not normalised by PLY_IO
    extras: dict[str, np.ndarray]  # name -> (N,) float32, in file order


def _rest_count(sh_degree: int) -> int:
    return 3 * ((sh_degree + 1) ** 2 - 1)


def standard_names(sh_degree: int, normals: bool) -> tuple[str, ...]:
    """The required properties in the order of Requirement 12.1."""
    if sh_degree not in (0, 1, 2, 3):
        raise ValueError(f"SH degree {sh_degree} is outside 0 to 3")
    names = ["x", "y", "z"]
    if normals:
        names += ["nx", "ny", "nz"]
    names += [f"f_dc_{i}" for i in range(3)]
    names += [f"f_rest_{i}" for i in range(_rest_count(sh_degree))]
    names += ["opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]
    return tuple(names)


_ALL_STANDARD = frozenset(standard_names(3, True))


# --- header ----------------------------------------------------------------------------------


def _parse_header_bytes(head: bytes, path: Path) -> PlyHeader:
    # end_header as a line of its own: a comment or a property name may contain the word
    end = head.find(b"\nend_header\n") + 1
    if not head.startswith(b"ply\n") and not head.startswith(b"ply\r\n"):
        raise PlyFormatError(path, "not a PLY header")
    if end < 1:
        raise PlyFormatError(path, f"not a PLY header (no end_header in the first {HEADER_LIMIT} bytes)")
    body_offset = end + len(b"end_header\n")
    try:
        text = head[:end].decode("ascii")
    except UnicodeDecodeError as exc:
        raise PlyFormatError(path, "not a PLY header (the header is not ASCII)") from exc
    lines = [line.rstrip("\r") for line in text.split("\n")][1:]
    fmt: str | None = None
    elements: list[tuple[str, int]] = []
    vertex_props: list[tuple[str, str]] = []
    for line in lines:
        words = line.split()
        if not words or words[0] in ("comment", "obj_info"):
            continue
        key = words[0]
        if key == "format":
            fmt = " ".join(words[1:])
            if fmt != FORMAT:
                raise PlyFormatError(path, f"format {fmt} is not binary_little_endian")
        elif fmt is None:
            raise PlyFormatError(path, "format (none) is not binary_little_endian")
        elif key == "element":
            if len(words) != 3 or not words[2].isdigit():
                raise PlyFormatError(path, f"not a PLY header (bad element line '{line}')")
            if words[1] != "vertex":
                raise PlyFormatError(
                    path, f"element {words[1]} is not supported; a Splat_PLY holds only a vertex element"
                )
            if elements:
                raise PlyFormatError(path, "not a PLY header (a second vertex element)")
            elements.append((words[1], int(words[2])))
        elif key == "property":
            if not elements or len(words) < 3:
                raise PlyFormatError(path, f"not a PLY header (bad property line '{line}')")
            vertex_props.append((" ".join(words[1:-1]), words[-1]))
        else:
            raise PlyFormatError(path, f"not a PLY header (unknown line '{line}')")
    if fmt is None:
        raise PlyFormatError(path, "format (none) is not binary_little_endian")
    if not elements:
        raise PlyFormatError(path, "no vertex element")
    return PlyHeader(
        path=path, fmt=fmt, elements=tuple(elements), properties=tuple(vertex_props), body_offset=body_offset
    )


def parse_header(path: Path) -> PlyHeader:
    """Read at most 64 KiB and parse the header (Requirement 12.4)."""
    path = Path(path)
    try:
        with open(path, "rb") as f:
            head = f.read(HEADER_LIMIT)
    except FileNotFoundError as exc:
        raise PlyFormatError(path, "file is missing") from exc
    return _parse_header_bytes(head, path)


def layout_problems(h: PlyHeader) -> list[str]:
    """Every Requirement 12.5 fault, ordered by the file position it is found at.

    Each message names a property, except the f_rest count fault, which follows the
    property fault it explains. A missing property is placed where it should have been,
    so a dropped property is reported ahead of everything after it.
    """
    props = list(h.properties)
    names = [name for _, name in props]
    faults: list[tuple[int, int, str]] = []  # (position, tie-break, message)

    rest_positions = [i for i, n in enumerate(names) if n.startswith("f_rest_") and RESERVED.match(n)]
    k = len(rest_positions)
    # The f_rest sequence expected: the smallest valid count that covers the highest index
    # present (as in splat_check's missing_properties), so one dropped f_rest_j is named.
    top = max((int(names[i][len("f_rest_") :]) for i in rest_positions), default=-1)
    c = 45 if top >= 45 else min(v for v in F_REST_COUNTS if v > top)
    has_normals = any(n in ("nx", "ny", "nz") for n in names)
    expected = ["x", "y", "z"] + (["nx", "ny", "nz"] if has_normals else []) + [f"f_dc_{i}" for i in range(3)]
    expected += [f"f_rest_{i}" for i in range(c)]
    expected += ["opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]
    exp_index = {n: i for i, n in enumerate(expected)}

    for i, (ptype, name) in enumerate(props):
        if ptype not in FLOAT_TYPES:
            faults.append((i, 1, f"property {name} has type {ptype}; Splat_PLY properties are float32"))

    seen: set[str] = set()
    first_pos: dict[str, int] = {}
    for i, name in enumerate(names):
        if name in seen:
            faults.append((i, 2, f"property {name} appears twice"))
            continue
        seen.add(name)
        first_pos[name] = i
        if name not in exp_index and (name in _ALL_STANDARD or RESERVED.match(name)):
            faults.append((i, 2, f"property {name} is not part of this Splat_PLY layout"))

    # Missing: placed before the first present property that is expected after it.
    for j, name in enumerate(expected):
        if name in first_pos:
            continue
        later = [first_pos[n] for n in expected[j + 1 :] if n in first_pos]
        faults.append((min(later) if later else len(names), 3, f"missing property {name}"))

    # Order: present standard names in file order against the expected order; first mismatch only.
    present = sorted((first_pos[n], n) for n in expected if n in first_pos)
    wanted = [n for n in expected if n in first_pos]
    for (pos, got), want in zip(present, wanted, strict=True):
        if got != want:
            faults.append((pos, 4, f"property {got} is out of order; expected {want} here"))
            break

    # Extras come after every standard property.
    last_standard = max((first_pos[n] for n in expected if n in first_pos), default=-1)
    for i, name in enumerate(names):
        if name not in exp_index and name not in _ALL_STANDARD and not RESERVED.match(name) and i < last_standard:
            faults.append((i, 5, f"property {name} is an extra before {names[last_standard]}; extras come last"))

    if k not in F_REST_COUNTS:
        # Placed with the first missing or unexpected f_rest property, else at the first one.
        rest_faults = [f[0] for f in faults if "f_rest_" in f[2] and f[1] in (2, 3)]
        pos = min(rest_faults) if rest_faults else rest_positions[0]
        faults.append((pos, 6, f"{k} f_rest properties; a Splat_PLY has 0, 9, 24 or 45"))

    faults.sort(key=lambda f: (f[0], f[1]))
    return [msg for _, _, msg in faults]


def _layout_from_header(h: PlyHeader) -> SplatLayout:
    problems = layout_problems(h)
    if problems:
        raise PlyFormatError(h.path, problems[0])
    names = tuple(name for _, name in h.properties)
    k = sum(1 for n in names if n.startswith("f_rest_"))
    has_normals = "nx" in names
    n_std = len(standard_names(F_REST_COUNTS[k], has_normals))
    return SplatLayout(
        names=names,
        sh_degree=F_REST_COUNTS[k],
        has_normals=has_normals,
        extras=names[n_std:],
        vertex_count=h.elements[0][1],
        body_offset=h.body_offset,
    )


def _check_body(path: Path, layout: SplatLayout, file_size: int) -> None:
    expected = layout.vertex_count * layout.row_bytes
    actual = file_size - layout.body_offset
    if actual != expected:
        raise PlyFormatError(path, f"expected {expected} bytes after the header, got {actual}")


def read_layout(path: Path) -> SplatLayout:
    """The validated layout; raises at the first fault (Requirements 12.4-12.6)."""
    path = Path(path)
    layout = _layout_from_header(parse_header(path))
    _check_body(path, layout, os.stat(path).st_size)
    return layout


# --- rows ------------------------------------------------------------------------------------


def iter_rows(path: Path, layout: SplatLayout, chunk: int) -> Iterator[tuple[int, np.ndarray]]:
    """Yield (start index, (n, P) float32 rows) with n <= chunk.

    The rows are a view of one reused buffer: copy what you keep before the next step.
    """
    if chunk < 1:
        raise ValueError(f"chunk must be at least 1, got {chunk}")
    path = Path(path)
    n_rows, p = layout.vertex_count, len(layout.names)
    expected = n_rows * p * 4
    with open(path, "rb") as f:
        size = os.fstat(f.fileno()).st_size
        if size - layout.body_offset < expected:
            raise PlyFormatError(path, f"expected {expected} bytes after the header, got {size - layout.body_offset}")
        f.seek(layout.body_offset)
        buf = np.empty((min(chunk, max(n_rows, 1)), p), dtype="<f4")
        view = memoryview(buf).cast("B")
        done = 0
        for start in range(0, n_rows, chunk):
            n = min(chunk, n_rows - start)
            want = n * p * 4
            got = f.readinto(view[:want])
            if got < want:
                raise PlyFormatError(path, f"expected {expected} bytes after the header, got {done + got}")
            done += got
            yield start, buf[:n]


def read_splat(path: Path) -> GaussianArrays:
    """The whole file as arrays; for tests and small files. Never returns partial arrays."""
    path = Path(path)
    layout = read_layout(path)
    n, p = layout.vertex_count, len(layout.names)
    rows = np.empty((n, p), dtype="<f4")
    for start, chunk in iter_rows(path, layout, max(n, 1)):
        rows[start : start + len(chunk)] = chunk
    rows = rows.astype(np.float32, copy=False)

    def cols(*names: str) -> np.ndarray:
        idx = [layout.column(name) for name in names]
        return np.ascontiguousarray(rows[:, idx])

    k = _rest_count(layout.sh_degree) // 3
    rest = cols(*(f"f_rest_{i}" for i in range(3 * k))).reshape(n, 3, k)
    return GaussianArrays(
        sh_degree=layout.sh_degree,
        positions=cols("x", "y", "z"),
        normals=cols("nx", "ny", "nz") if layout.has_normals else None,
        f_dc=cols("f_dc_0", "f_dc_1", "f_dc_2"),
        f_rest=rest,
        opacity=np.ascontiguousarray(rows[:, layout.column("opacity")]),
        scales=cols("scale_0", "scale_1", "scale_2"),
        rotations=cols("rot_0", "rot_1", "rot_2", "rot_3"),
        extras={name: np.ascontiguousarray(rows[:, layout.column(name)]) for name in layout.extras},
    )


# --- writing ---------------------------------------------------------------------------------


def _header_bytes(names: Sequence[str], count: int) -> bytes:
    lines = ["ply", f"format {FORMAT}", f"element vertex {count}"]
    lines += [f"property float {name}" for name in names]
    lines.append("end_header")
    return ("\n".join(lines) + "\n").encode("ascii")


def _check_names(path: Path, names: Sequence[str]) -> None:
    for name in names:
        if not name:
            raise PlyFormatError(path, "a property name is empty")
        if not _EXTRA_NAME.match(name):
            raise PlyFormatError(path, f"property name {name!r} is not one printable ASCII word")
    h = PlyHeader(
        path=path,
        fmt=FORMAT,
        elements=(("vertex", 0),),
        properties=tuple(("float", n) for n in names),
        body_offset=0,
    )
    problems = layout_problems(h)
    if problems:
        raise PlyFormatError(path, problems[0])


def write_rows(path: Path, names: Sequence[str], count: int, chunks: Iterable[np.ndarray]) -> None:
    """Stream a header and float32 rows through `atomic_open`; checks the row total.

    Any fault (bad names, a wrong chunk shape or dtype, a row total other than `count`, an
    exception from `chunks`) leaves no file at `path` and an existing file unchanged.
    """
    path = Path(path)
    names = tuple(names)
    if count < 0:
        raise PlyFormatError(path, f"row count {count} is negative")
    _check_names(path, names)
    p = len(names)
    with atomic_open(path) as f:
        f.write(_header_bytes(names, count))
        total = 0
        for chunk in chunks:
            if chunk.ndim != 2 or chunk.shape[1] != p or chunk.dtype != np.float32:
                raise PlyFormatError(
                    path, f"a chunk of shape {chunk.shape} and dtype {chunk.dtype} is not (n, {p}) float32"
                )
            total += chunk.shape[0]
            if total > count:
                raise PlyFormatError(path, f"got more than the {count} rows the header declares")
            f.write(np.ascontiguousarray(chunk, dtype="<f4").tobytes())
        if total != count:
            raise PlyFormatError(path, f"got {total} rows; the header declares {count}")


def _gaussian_columns(path: Path, g: GaussianArrays) -> tuple[tuple[str, ...], list[np.ndarray]]:
    """Names and (N, w) float32 column blocks in Requirement 12.1 order; raises on any fault."""
    if not isinstance(g.sh_degree, int) or isinstance(g.sh_degree, bool) or g.sh_degree not in (0, 1, 2, 3):
        raise PlyFormatError(path, f"SH degree {g.sh_degree!r} is outside 0 to 3")
    n = np.shape(g.positions)[0] if np.ndim(g.positions) >= 1 else -1
    k = (g.sh_degree + 1) ** 2 - 1
    fields: list[tuple[str, np.ndarray | None, tuple[int, ...]]] = [
        ("positions", g.positions, (n, 3)),
        ("normals", g.normals, (n, 3)),
        ("f_dc", g.f_dc, (n, 3)),
        ("f_rest", g.f_rest, (n, 3, k)),
        ("opacity", g.opacity, (n,)),
        ("scales", g.scales, (n, 3)),
        ("rotations", g.rotations, (n, 4)),
    ]
    fields += [(f"extra {name!r}", value, (n,)) for name, value in g.extras.items()]
    for label, value, shape in fields:
        if value is None and label == "normals":
            continue
        arr = np.asarray(value)
        if arr.shape != shape:
            raise PlyFormatError(path, f"{label} has shape {arr.shape}; expected {shape}")
        if arr.dtype != np.float32:
            raise PlyFormatError(path, f"{label} has dtype {arr.dtype}; expected float32")
    for name in g.extras:
        if not name:
            raise PlyFormatError(path, "an extra property name is empty")
        if name in _ALL_STANDARD or RESERVED.match(name):
            raise PlyFormatError(path, f"extra property {name} repeats a standard Splat_PLY name")
    names = standard_names(g.sh_degree, g.normals is not None) + tuple(g.extras)
    blocks = [g.positions]
    if g.normals is not None:
        blocks.append(g.normals)
    blocks += [g.f_dc, np.asarray(g.f_rest).reshape(n, 3 * k), np.asarray(g.opacity).reshape(n, 1)]
    blocks += [g.scales, g.rotations]
    blocks += [np.asarray(v).reshape(n, 1) for v in g.extras.values()]
    return names, blocks


def write_splat(path: Path, g: GaussianArrays) -> None:
    """Write `g` as a Splat_PLY, atomically (Requirements 12.1, 12.7)."""
    path = Path(path)
    names, blocks = _gaussian_columns(path, g)
    n = blocks[0].shape[0]

    def chunks() -> Iterator[np.ndarray]:
        for start in range(0, n, _WRITE_CHUNK):
            stop = min(start + _WRITE_CHUNK, n)
            yield np.concatenate([b[start:stop] for b in blocks], axis=1)

    write_rows(path, names, n, chunks())
