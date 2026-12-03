"""Model_IO: read and write COLMAP 4.2.1 binary models (Requirements 6.1-6.7).

Layouts (design: "COLMAP 4.2.1 binary layouts"), little-endian, no padding, checked against
https://raw.githubusercontent.com/colmap/colmap/bd1fcf654d2dd8fefa1466999c190a246f83f4b9/src/colmap/scene/reconstruction_io_binary.cc

SensorType: the design points at `src/colmap/sensor/rig.h`; at commit bd1fcf6 that header only
includes `colmap/util/types.h`, which defines
`MAKE_ENUM_CLASS_OVERLOAD_STREAM(SensorType, -1, INVALID, CAMERA, IMU)`, so CAMERA = 0
(checked 2026-11-19):
https://raw.githubusercontent.com/colmap/colmap/bd1fcf654d2dd8fefa1466999c190a246f83f4b9/src/colmap/sensor/rig.h
https://raw.githubusercontent.com/colmap/colmap/bd1fcf654d2dd8fefa1466999c190a246f83f4b9/src/colmap/util/types.h

Every float moves as raw bytes (never through a Python float), so NaN payloads and -0.0
survive a round trip bit for bit.
"""

from __future__ import annotations

import struct
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from pipeline.errors import ColmapFormatError
from pipeline.fsutil import atomic_write_bytes

# model id -> (name, number of params); COLMAP's CameraModelId values.
CAMERA_MODELS: dict[int, tuple[str, int]] = {1: ("PINHOLE", 4), 4: ("OPENCV", 8), 5: ("OPENCV_FISHEYE", 8)}
INVALID_POINT3D = 2**64 - 1  # kInvalidPoint3DId in util/types.h
SENSOR_CAMERA = 0  # SensorType::CAMERA in util/types.h at bd1fcf6 (see the module docstring)

CAMERAS_BIN = "cameras.bin"
IMAGES_BIN = "images.bin"
POINTS3D_BIN = "points3D.bin"
RIGS_BIN = "rigs.bin"
FRAMES_BIN = "frames.bin"
REQUIRED_FILES = (CAMERAS_BIN, IMAGES_BIN, POINTS3D_BIN)
OPTIONAL_FILES = (RIGS_BIN, FRAMES_BIN)

# Fixed-size record parts as packed structured dtypes.
_CAM_HEAD = struct.Struct("<IiQQ")  # camera_id, model_id, width, height
_IMG_FIXED = np.dtype([("id", "<u4"), ("q", "<f8", 4), ("t", "<f8", 3), ("cam", "<u4")])  # 64 bytes
_P2D = np.dtype([("x", "<f8"), ("y", "<f8"), ("id", "<u8")])  # 24 bytes
_PT_FIXED = np.dtype([("id", "<u8"), ("xyz", "<f8", 3), ("rgb", "u1", 3), ("err", "<f8")])  # 43 bytes
_TRACK = np.dtype([("image", "<u4"), ("p2d", "<u4")])  # 8 bytes
_FRAME_FIXED = np.dtype([("id", "<u4"), ("rig", "<u4"), ("pose", "<f8", 7)])  # 64 bytes
_FRAME_DATA = np.dtype([("type", "<i4"), ("sensor", "<u4"), ("data", "<u8")])  # 16 bytes
_U64 = struct.Struct("<Q")
_U32 = struct.Struct("<I")


@dataclass
class Cameras:
    ids: np.ndarray  # (C,) uint32
    model_ids: np.ndarray  # (C,) int32
    widths: np.ndarray  # (C,) uint64
    heights: np.ndarray  # (C,) uint64
    params: list[np.ndarray]  # C arrays of float64, length fixed by the model id


@dataclass
class Images:
    ids: np.ndarray  # (I,) uint32
    qvec: np.ndarray  # (I, 4) float64, cam_from_world rotation (w, x, y, z)
    tvec: np.ndarray  # (I, 3) float64
    camera_ids: np.ndarray  # (I,) uint32
    names: list[str]  # UTF-8, no NUL
    p2d_offsets: np.ndarray  # (I + 1,) int64 into the flat 2D point arrays
    p2d_xy: np.ndarray  # (M, 2) float64
    p2d_point3d: np.ndarray  # (M,) uint64, INVALID_POINT3D = no 3D point


@dataclass
class Points3D:
    ids: np.ndarray  # (P,) uint64
    xyz: np.ndarray  # (P, 3) float64
    rgb: np.ndarray  # (P, 3) uint8
    error: np.ndarray  # (P,) float64
    track_offsets: np.ndarray  # (P + 1,) int64
    track_image: np.ndarray  # (T,) uint32
    track_p2d: np.ndarray  # (T,) uint32


@dataclass
class Rig:
    rig_id: int  # uint32
    ref_sensor: tuple[int, int] | None  # (type int32, id uint32)
    sensors: list[tuple[int, int, np.ndarray | None]]  # (type, id, 7 float64 pose or None)


@dataclass
class Frames:
    ids: np.ndarray  # (F,) uint32
    rig_ids: np.ndarray  # (F,) uint32
    rig_from_world: np.ndarray  # (F, 7) float64 (qw, qx, qy, qz, tx, ty, tz)
    data_offsets: np.ndarray  # (F + 1,) int64
    data_sensor_type: np.ndarray  # (D,) int32
    data_sensor_id: np.ndarray  # (D,) uint32
    data_id: np.ndarray  # (D,) uint64 (the image id for camera sensors)


@dataclass
class ColmapModel:
    cameras: Cameras
    images: Images
    points3d: Points3D
    rigs: list[Rig] | None  # None when rigs.bin is absent
    frames: Frames | None  # None when frames.bin is absent


@dataclass(frozen=True)
class ModelCounts:
    images: int
    points3d: int


# --- reading ---------------------------------------------------------------------------------


class _Cursor:
    """Bounds-checked reads over one file's bytes; every fault names the file."""

    def __init__(self, data: bytes, path: Path) -> None:
        self.data = data
        self.path = path
        self.pos = 0

    def need(self, n: int) -> None:
        if self.pos + n > len(self.data):
            raise ColmapFormatError(self.path, f"expected at least {self.pos + n} bytes, file has {len(self.data)}")

    def take(self, n: int) -> bytes:
        self.need(n)
        out = self.data[self.pos : self.pos + n]
        self.pos += n
        return out

    def unpack(self, s: struct.Struct) -> tuple:
        self.need(s.size)
        out = s.unpack_from(self.data, self.pos)
        self.pos += s.size
        return out

    def u64(self) -> int:
        return self.unpack(_U64)[0]

    def u32(self) -> int:
        return self.unpack(_U32)[0]

    def cstring(self) -> bytes:
        end = self.data.find(b"\0", self.pos)
        if end < 0:
            raise ColmapFormatError(
                self.path, f"expected at least {len(self.data) + 1} bytes, file has {len(self.data)}"
            )
        out = self.data[self.pos : end]
        self.pos = end + 1
        return out

    def finish(self) -> None:
        if self.pos != len(self.data):
            raise ColmapFormatError(self.path, f"expected {self.pos} bytes, file has {len(self.data)}")


def _records(chunks: list[bytes], dtype: np.dtype) -> np.ndarray:
    """Join raw record bytes into a writable structured array."""
    return np.frombuffer(b"".join(chunks), dtype=dtype).copy()


def _offsets(lengths: list[int]) -> np.ndarray:
    out = np.zeros(len(lengths) + 1, dtype=np.int64)
    if lengths:
        np.cumsum(np.asarray(lengths, dtype=np.int64), out=out[1:])
    return out


def _decode_cameras(data: bytes, path: Path) -> Cameras:
    cur = _Cursor(data, path)
    n = cur.u64()
    heads: list[tuple[int, int, int, int]] = []
    params: list[np.ndarray] = []
    for _ in range(n):
        cam_id, model_id, width, height = cur.unpack(_CAM_HEAD)
        if model_id not in CAMERA_MODELS:
            raise ColmapFormatError(
                path, f"camera {cam_id} has model id {model_id}; supported: PINHOLE (1), OPENCV (4), OPENCV_FISHEYE (5)"
            )
        k = CAMERA_MODELS[model_id][1]
        params.append(np.frombuffer(cur.take(8 * k), dtype="<f8").astype(np.float64))
        heads.append((cam_id, model_id, width, height))
    cur.finish()
    return Cameras(
        ids=np.array([h[0] for h in heads], dtype=np.uint32),
        model_ids=np.array([h[1] for h in heads], dtype=np.int32),
        widths=np.array([h[2] for h in heads], dtype=np.uint64),
        heights=np.array([h[3] for h in heads], dtype=np.uint64),
        params=params,
    )


def _decode_images(data: bytes, path: Path) -> Images:
    cur = _Cursor(data, path)
    n = cur.u64()
    fixed: list[bytes] = []
    names: list[str] = []
    lengths: list[int] = []
    p2d: list[bytes] = []
    for _ in range(n):
        fixed.append(cur.take(_IMG_FIXED.itemsize))
        raw = cur.cstring()
        try:
            names.append(raw.decode("utf-8"))
        except UnicodeDecodeError as exc:
            raise ColmapFormatError(path, f"image name at byte {cur.pos - len(raw) - 1} is not UTF-8") from exc
        m = cur.u64()
        p2d.append(cur.take(m * _P2D.itemsize))
        lengths.append(m)
    cur.finish()
    head = _records(fixed, _IMG_FIXED)
    pts = _records(p2d, _P2D)
    return Images(
        ids=head["id"].astype(np.uint32),
        qvec=np.ascontiguousarray(head["q"], dtype=np.float64).reshape(-1, 4),
        tvec=np.ascontiguousarray(head["t"], dtype=np.float64).reshape(-1, 3),
        camera_ids=head["cam"].astype(np.uint32),
        names=names,
        p2d_offsets=_offsets(lengths),
        p2d_xy=np.stack([pts["x"], pts["y"]], axis=1).astype(np.float64).reshape(-1, 2),
        p2d_point3d=pts["id"].astype(np.uint64),
    )


def _decode_points(data: bytes, path: Path) -> Points3D:
    cur = _Cursor(data, path)
    n = cur.u64()
    fixed: list[bytes] = []
    lengths: list[int] = []
    tracks: list[bytes] = []
    for _ in range(n):
        fixed.append(cur.take(_PT_FIXED.itemsize))
        t = cur.u64()
        tracks.append(cur.take(t * _TRACK.itemsize))
        lengths.append(t)
    cur.finish()
    head = _records(fixed, _PT_FIXED)
    tr = _records(tracks, _TRACK)
    return Points3D(
        ids=head["id"].astype(np.uint64),
        xyz=np.ascontiguousarray(head["xyz"], dtype=np.float64).reshape(-1, 3),
        rgb=np.ascontiguousarray(head["rgb"], dtype=np.uint8).reshape(-1, 3),
        error=head["err"].astype(np.float64),
        track_offsets=_offsets(lengths),
        track_image=tr["image"].astype(np.uint32),
        track_p2d=tr["p2d"].astype(np.uint32),
    )


_SENSOR = struct.Struct("<iI")


def _decode_rigs(data: bytes, path: Path) -> list[Rig]:
    cur = _Cursor(data, path)
    n = cur.u64()
    rigs: list[Rig] = []
    for _ in range(n):
        rig_id = cur.u32()
        num_sensors = cur.u32()
        ref = cur.unpack(_SENSOR) if num_sensors > 0 else None
        sensors: list[tuple[int, int, np.ndarray | None]] = []
        for _ in range(max(num_sensors - 1, 0)):
            stype, sid = cur.unpack(_SENSOR)
            has_pose = cur.take(1)[0]
            if has_pose not in (0, 1):
                raise ColmapFormatError(path, f"rig {rig_id} sensor ({stype}, {sid}) has pose flag {has_pose}")
            pose = np.frombuffer(cur.take(56), dtype="<f8").astype(np.float64) if has_pose else None
            sensors.append((stype, sid, pose))
        rigs.append(Rig(rig_id=rig_id, ref_sensor=None if ref is None else (ref[0], ref[1]), sensors=sensors))
    cur.finish()
    return rigs


def _decode_frames(data: bytes, path: Path) -> Frames:
    cur = _Cursor(data, path)
    n = cur.u64()
    fixed: list[bytes] = []
    lengths: list[int] = []
    items: list[bytes] = []
    for _ in range(n):
        fixed.append(cur.take(_FRAME_FIXED.itemsize))
        d = cur.u32()
        items.append(cur.take(d * _FRAME_DATA.itemsize))
        lengths.append(d)
    cur.finish()
    head = _records(fixed, _FRAME_FIXED)
    dat = _records(items, _FRAME_DATA)
    return Frames(
        ids=head["id"].astype(np.uint32),
        rig_ids=head["rig"].astype(np.uint32),
        rig_from_world=np.ascontiguousarray(head["pose"], dtype=np.float64).reshape(-1, 7),
        data_offsets=_offsets(lengths),
        data_sensor_type=dat["type"].astype(np.int32),
        data_sensor_id=dat["sensor"].astype(np.uint32),
        data_id=dat["data"].astype(np.uint64),
    )


def decode_model(files: Mapping[str, bytes], folder: Path) -> ColmapModel:
    """Decode a model from file name -> bytes. Pure; `folder` is only used to name files in errors."""
    folder = Path(folder)
    for name in REQUIRED_FILES:
        if name not in files:
            raise ColmapFormatError(folder / name, "file is missing")
    cameras = _decode_cameras(files[CAMERAS_BIN], folder / CAMERAS_BIN)
    images = _decode_images(files[IMAGES_BIN], folder / IMAGES_BIN)
    points = _decode_points(files[POINTS3D_BIN], folder / POINTS3D_BIN)
    rigs = _decode_rigs(files[RIGS_BIN], folder / RIGS_BIN) if RIGS_BIN in files else None
    frames = _decode_frames(files[FRAMES_BIN], folder / FRAMES_BIN) if FRAMES_BIN in files else None
    return ColmapModel(cameras=cameras, images=images, points3d=points, rigs=rigs, frames=frames)


def read_model(folder: Path) -> ColmapModel:
    """Read cameras, images and 3D points (and rigs and frames when present). No partial model."""
    folder = Path(folder)
    files: dict[str, bytes] = {}
    for name in REQUIRED_FILES:
        path = folder / name
        if not path.is_file():
            raise ColmapFormatError(path, "file is missing")
        files[name] = path.read_bytes()
    for name in OPTIONAL_FILES:
        path = folder / name
        if path.is_file():
            files[name] = path.read_bytes()
    return decode_model(files, folder)


def read_cameras(folder: Path) -> Cameras:
    """Only `cameras.bin` of a model folder (for fingerprints that need no 3D points)."""
    path = Path(folder) / CAMERAS_BIN
    if not path.is_file():
        raise ColmapFormatError(path, "file is missing")
    return _decode_cameras(path.read_bytes(), path)


def read_images(folder: Path) -> Images:
    """Only `images.bin` of a model folder: names and poses in file order."""
    path = Path(folder) / IMAGES_BIN
    if not path.is_file():
        raise ColmapFormatError(path, "file is missing")
    return _decode_images(path.read_bytes(), path)


def read_counts(folder: Path) -> ModelCounts:
    """Image and 3D point counts from the 8-byte headers of images.bin and points3D.bin."""
    counts = []
    for name in (IMAGES_BIN, POINTS3D_BIN):
        path = Path(folder) / name
        if not path.is_file():
            raise ColmapFormatError(path, "file is missing")
        with open(path, "rb") as f:
            head = f.read(8)
        if len(head) < 8:
            raise ColmapFormatError(path, f"expected at least 8 bytes, file has {len(head)}")
        counts.append(_U64.unpack(head)[0])
    return ModelCounts(images=counts[0], points3d=counts[1])


# --- checking --------------------------------------------------------------------------------


def _fault(folder: Path | None, name: str, message: str) -> ColmapFormatError:
    return ColmapFormatError(Path(name) if folder is None else Path(folder) / name, message)


def _check_offsets(offsets: np.ndarray, rows: int, total: int, what: str, folder: Path | None, name: str) -> None:
    o = np.asarray(offsets)
    if o.shape != (rows + 1,) or o[0] != 0 or o[-1] != total or np.any(np.diff(o) < 0):
        raise _fault(folder, name, f"{what} offsets do not match {rows} records and {total} entries")


def _check_shapes(model: ColmapModel, folder: Path | None) -> None:
    """Array lengths that must agree before encoding; raises naming the file they belong to."""
    c = model.cameras
    nc = len(c.ids)
    if not (len(c.model_ids) == len(c.widths) == len(c.heights) == len(c.params) == nc):
        raise _fault(folder, CAMERAS_BIN, "camera arrays have different lengths")
    for cam_id, model_id, params in zip(c.ids.tolist(), c.model_ids.tolist(), c.params, strict=True):
        if model_id not in CAMERA_MODELS:
            raise _fault(folder, CAMERAS_BIN, f"camera {cam_id} has model id {model_id}")
        if np.asarray(params).shape != (CAMERA_MODELS[model_id][1],):
            raise _fault(folder, CAMERAS_BIN, f"camera {cam_id} has {np.size(params)} params for model {model_id}")
    im = model.images
    ni = len(im.ids)
    if not (im.qvec.shape == (ni, 4) and im.tvec.shape == (ni, 3) and len(im.camera_ids) == len(im.names) == ni):
        raise _fault(folder, IMAGES_BIN, "image arrays have different lengths")
    m = len(im.p2d_point3d)
    if im.p2d_xy.shape != (m, 2):
        raise _fault(folder, IMAGES_BIN, "2D point arrays have different lengths")
    _check_offsets(im.p2d_offsets, ni, m, "2D point", folder, IMAGES_BIN)
    for name in im.names:
        if "\0" in name:
            raise _fault(folder, IMAGES_BIN, f"image name {name!r} holds a NUL byte")
    p = model.points3d
    npt = len(p.ids)
    if not (p.xyz.shape == (npt, 3) and p.rgb.shape == (npt, 3) and len(p.error) == npt):
        raise _fault(folder, POINTS3D_BIN, "3D point arrays have different lengths")
    t = len(p.track_image)
    if len(p.track_p2d) != t:
        raise _fault(folder, POINTS3D_BIN, "track arrays have different lengths")
    _check_offsets(p.track_offsets, npt, t, "track", folder, POINTS3D_BIN)
    if model.rigs is not None:
        for rig in model.rigs:
            if rig.ref_sensor is None and rig.sensors:
                raise _fault(folder, RIGS_BIN, f"rig {rig.rig_id} has sensors but no reference sensor")
            for stype, sid, pose in rig.sensors:
                if pose is not None and np.asarray(pose).shape != (7,):
                    raise _fault(folder, RIGS_BIN, f"rig {rig.rig_id} sensor ({stype}, {sid}) pose is not 7 values")
    f = model.frames
    if f is not None:
        nf = len(f.ids)
        if not (len(f.rig_ids) == nf and f.rig_from_world.shape == (nf, 7)):
            raise _fault(folder, FRAMES_BIN, "frame arrays have different lengths")
        d = len(f.data_id)
        if not (len(f.data_sensor_type) == len(f.data_sensor_id) == d):
            raise _fault(folder, FRAMES_BIN, "frame data arrays have different lengths")
        _check_offsets(f.data_offsets, nf, d, "frame data", folder, FRAMES_BIN)


def _first_duplicate(ids: np.ndarray) -> int | None:
    seen: set[int] = set()
    for v in ids.tolist():
        if v in seen:
            return v
        seen.add(v)
    return None


def _member(values: np.ndarray, ids: np.ndarray) -> np.ndarray:
    """Boolean mask: which `values` occur in `ids`."""
    if len(ids) == 0:
        return np.zeros(len(values), dtype=bool)
    ordered = np.sort(ids)
    pos = np.minimum(np.searchsorted(ordered, values), len(ordered) - 1)
    return ordered[pos] == values


def validate_links(model: ColmapModel, folder: Path | None = None) -> None:
    """Raise ColmapFormatError at the first bad reference (Requirement 6.7).

    Checked in this order: array shapes, duplicate ids, image -> camera, 2D point -> missing
    3D point, track element -> missing image or 2D point index, then agreement between 2D
    links and tracks. `folder`, when given, prefixes the file named in the error.
    Frames and rigs are checked for shape only.
    """
    _check_shapes(model, folder)
    cams, im, pts = model.cameras, model.images, model.points3d
    for ids, name, what in (
        (cams.ids, CAMERAS_BIN, "camera"),
        (im.ids, IMAGES_BIN, "image"),
        (pts.ids, POINTS3D_BIN, "3D point"),
    ):
        dup = _first_duplicate(np.asarray(ids))
        if dup is not None:
            raise _fault(folder, name, f"{what} id {dup} appears twice")
    if np.any(pts.ids == np.uint64(INVALID_POINT3D)):
        raise _fault(folder, POINTS3D_BIN, f"3D point id {INVALID_POINT3D} is the invalid id")

    cam_set = set(cams.ids.tolist())
    for img_id, cam_id in zip(im.ids.tolist(), im.camera_ids.tolist(), strict=True):
        if cam_id not in cam_set:
            raise _fault(folder, IMAGES_BIN, f"image {img_id} refers to missing camera {cam_id}")

    ni = len(im.ids)
    counts = np.diff(im.p2d_offsets).astype(np.int64)
    p2d_image_row = np.repeat(np.arange(ni, dtype=np.int64), counts)
    p2d_local = np.arange(len(im.p2d_point3d), dtype=np.int64) - np.repeat(im.p2d_offsets[:-1], counts)

    # 2D point -> missing 3D point.
    linked = im.p2d_point3d != np.uint64(INVALID_POINT3D)
    found = _member(im.p2d_point3d, pts.ids)
    bad = np.flatnonzero(linked & ~found)
    if len(bad):
        j = bad[0]
        raise _fault(
            folder,
            IMAGES_BIN,
            f"image {int(im.ids[p2d_image_row[j]])} point2D {int(p2d_local[j])} refers to missing 3D point "
            f"{int(im.p2d_point3d[j])}",
        )

    # Track element -> missing image or 2D point index.
    tcounts = np.diff(pts.track_offsets).astype(np.int64)
    t_point_row = np.repeat(np.arange(len(pts.ids), dtype=np.int64), tcounts)
    t_local = np.arange(len(pts.track_image), dtype=np.int64) - np.repeat(pts.track_offsets[:-1], tcounts)
    ihit = _member(pts.track_image, im.ids)
    t_image_row = np.zeros(len(pts.track_image), dtype=np.int64)
    if ni:
        order = np.argsort(im.ids, kind="stable")
        ipos = np.minimum(np.searchsorted(im.ids[order], pts.track_image), ni - 1)
        t_image_row = order[ipos]
    row_counts = counts[t_image_row] if ni else np.zeros(len(pts.track_image), dtype=np.int64)
    in_range = ihit & (pts.track_p2d.astype(np.int64) < row_counts)
    bad = np.flatnonzero(~in_range)
    if len(bad):
        k = bad[0]
        pid, iid, idx = int(pts.ids[t_point_row[k]]), int(pts.track_image[k]), int(pts.track_p2d[k])
        if not ihit[k]:
            msg = f"3D point {pid} track element {int(t_local[k])} refers to missing image {iid}"
        else:
            msg = (
                f"3D point {pid} track element {int(t_local[k])} refers to point2D {idx} of image {iid}, "
                f"which has {int(counts[t_image_row[k]])} 2D points"
            )
        raise _fault(folder, POINTS3D_BIN, msg)

    # Agreement: each track element is a 2D point linked to that 3D point, exactly once, and
    # each linked 2D point appears in its 3D point's track.
    target = im.p2d_offsets[t_image_row] + pts.track_p2d.astype(np.int64)
    disagree = np.flatnonzero(im.p2d_point3d[target] != pts.ids[t_point_row])
    if len(disagree):
        k = disagree[0]
        j = target[k]
        link = int(im.p2d_point3d[j])
        held = "no 3D point" if link == INVALID_POINT3D else f"3D point {link}"
        raise _fault(
            folder,
            POINTS3D_BIN,
            f"3D point {int(pts.ids[t_point_row[k]])} track element {int(t_local[k])} holds image "
            f"{int(pts.track_image[k])} point2D {int(pts.track_p2d[k])}, which is linked to {held}",
        )
    cover = np.bincount(target, minlength=len(im.p2d_point3d))
    twice = np.flatnonzero(cover > 1)
    if len(twice):
        j = twice[0]
        raise _fault(
            folder,
            POINTS3D_BIN,
            f"image {int(im.ids[p2d_image_row[j]])} point2D {int(p2d_local[j])} appears more than once in the track "
            f"of 3D point {int(im.p2d_point3d[j])}",
        )
    missing = np.flatnonzero(linked & (cover == 0))
    if len(missing):
        j = missing[0]
        raise _fault(
            folder,
            IMAGES_BIN,
            f"image {int(im.ids[p2d_image_row[j]])} point2D {int(p2d_local[j])} is linked to 3D point "
            f"{int(im.p2d_point3d[j])}, whose track does not hold it",
        )


# --- writing ---------------------------------------------------------------------------------


def _encode_cameras(c: Cameras) -> bytes:
    out = [_U64.pack(len(c.ids))]
    for cam_id, model_id, w, h, params in zip(
        c.ids.tolist(), c.model_ids.tolist(), c.widths.tolist(), c.heights.tolist(), c.params, strict=True
    ):
        out.append(_CAM_HEAD.pack(cam_id, model_id, w, h))
        out.append(np.asarray(params, dtype="<f8").tobytes())
    return b"".join(out)


def _encode_images(im: Images) -> bytes:
    n = len(im.ids)
    head = np.zeros(n, dtype=_IMG_FIXED)
    head["id"] = im.ids
    head["q"] = im.qvec
    head["t"] = im.tvec
    head["cam"] = im.camera_ids
    head_bytes = head.tobytes()
    pts = np.zeros(len(im.p2d_point3d), dtype=_P2D)
    pts["x"] = im.p2d_xy[:, 0]
    pts["y"] = im.p2d_xy[:, 1]
    pts["id"] = im.p2d_point3d
    pts_bytes = pts.tobytes()
    size, p = _IMG_FIXED.itemsize, _P2D.itemsize
    offs = im.p2d_offsets.tolist()
    out = [_U64.pack(n)]
    for i, name in enumerate(im.names):
        out.append(head_bytes[i * size : (i + 1) * size])
        out.append(name.encode("utf-8") + b"\0")
        out.append(_U64.pack(offs[i + 1] - offs[i]))
        out.append(pts_bytes[offs[i] * p : offs[i + 1] * p])
    return b"".join(out)


def _encode_points(pt: Points3D) -> bytes:
    n = len(pt.ids)
    head = np.zeros(n, dtype=_PT_FIXED)
    head["id"] = pt.ids
    head["xyz"] = pt.xyz
    head["rgb"] = pt.rgb
    head["err"] = pt.error
    head_bytes = head.tobytes()
    tr = np.zeros(len(pt.track_image), dtype=_TRACK)
    tr["image"] = pt.track_image
    tr["p2d"] = pt.track_p2d
    tr_bytes = tr.tobytes()
    size, t = _PT_FIXED.itemsize, _TRACK.itemsize
    offs = pt.track_offsets.tolist()
    out = [_U64.pack(n)]
    for i in range(n):
        out.append(head_bytes[i * size : (i + 1) * size])
        out.append(_U64.pack(offs[i + 1] - offs[i]))
        out.append(tr_bytes[offs[i] * t : offs[i + 1] * t])
    return b"".join(out)


def _encode_rigs(rigs: list[Rig]) -> bytes:
    out = [_U64.pack(len(rigs))]
    for rig in rigs:
        num = (0 if rig.ref_sensor is None else 1) + len(rig.sensors)
        out.append(_U32.pack(rig.rig_id))
        out.append(_U32.pack(num))
        if rig.ref_sensor is not None:
            out.append(_SENSOR.pack(*rig.ref_sensor))
        for stype, sid, pose in rig.sensors:
            out.append(_SENSOR.pack(stype, sid))
            out.append(b"\x00" if pose is None else b"\x01" + np.asarray(pose, dtype="<f8").tobytes())
    return b"".join(out)


def _encode_frames(f: Frames) -> bytes:
    n = len(f.ids)
    head = np.zeros(n, dtype=_FRAME_FIXED)
    head["id"] = f.ids
    head["rig"] = f.rig_ids
    head["pose"] = f.rig_from_world
    head_bytes = head.tobytes()
    dat = np.zeros(len(f.data_id), dtype=_FRAME_DATA)
    dat["type"] = f.data_sensor_type
    dat["sensor"] = f.data_sensor_id
    dat["data"] = f.data_id
    dat_bytes = dat.tobytes()
    size, d = _FRAME_FIXED.itemsize, _FRAME_DATA.itemsize
    offs = f.data_offsets.tolist()
    out = [_U64.pack(n)]
    for i in range(n):
        out.append(head_bytes[i * size : (i + 1) * size])
        out.append(_U32.pack(offs[i + 1] - offs[i]))
        out.append(dat_bytes[offs[i] * d : offs[i + 1] * d])
    return b"".join(out)


def encode_model(model: ColmapModel) -> dict[str, bytes]:
    """File name -> bytes, in COLMAP 4.2.1's layout and the arrays' stored order. Pure.

    Shapes are checked (ColmapFormatError); links are not, see `validate_links`.
    """
    _check_shapes(model, None)
    files = {
        CAMERAS_BIN: _encode_cameras(model.cameras),
        IMAGES_BIN: _encode_images(model.images),
        POINTS3D_BIN: _encode_points(model.points3d),
    }
    if model.rigs is not None:
        files[RIGS_BIN] = _encode_rigs(model.rigs)
    if model.frames is not None:
        files[FRAMES_BIN] = _encode_frames(model.frames)
    return files


def write_model(folder: Path, model: ColmapModel) -> None:
    """Validate and encode every file in memory, then write each atomically (Requirement 6.7).

    rigs.bin and frames.bin are written only when the model holds them.
    """
    folder = Path(folder)
    validate_links(model, folder)
    files = encode_model(model)
    for name, data in files.items():
        atomic_write_bytes(folder / name, data)
