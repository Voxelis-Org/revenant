"""Hypothesis strategies shared by the property tests (design: Testing Strategy, strategy table).

Sizes follow the table but stay small enough for the 8 GB M1.
"""

from __future__ import annotations

import numpy as np
from hypothesis import strategies as st
from hypothesis.extra import numpy as hnp

from pipeline.colmap_io import (
    CAMERA_MODELS,
    INVALID_POINT3D,
    SENSOR_CAMERA,
    Cameras,
    ColmapModel,
    Frames,
    Images,
    Points3D,
    Rig,
)
from pipeline.splat_ply import RESERVED, GaussianArrays, standard_names

# --- COLMAP models (Properties 11-14) ------------------------------------------------------------

ANY_F64 = st.floats(allow_nan=True, allow_infinity=True, width=64)
_NAME_CHARS = st.characters(blacklist_characters="\0", blacklist_categories=("Cs",))


def _f64(shape: tuple[int, ...]) -> st.SearchStrategy[np.ndarray]:
    return hnp.arrays(np.float64, shape, elements=ANY_F64)


@st.composite
def colmap_models(
    draw: st.DrawFn,
    *,
    max_images: int = 50,
    max_points: int = 500,
    max_p2d: int = 30,
    min_points: int = 0,
) -> ColmapModel:
    """A valid model: 1-3 cameras (PINHOLE, OPENCV, OPENCV_FISHEYE), 0-50 images with unique
    ids and unique non-empty NUL-free names, 0-30 2D points each, 0-500 3D points. Each 2D point
    is unlinked or linked to one 3D point; tracks are derived from the links. Rigs and frames are
    optional (one rig per camera with its camera as the reference sensor, one frame per image)."""
    # Cameras.
    n_cam = draw(st.integers(1, 3))
    cam_ids = draw(st.lists(st.integers(1, 2**32 - 1), min_size=n_cam, max_size=n_cam, unique=True))
    model_ids = draw(st.lists(st.sampled_from(sorted(CAMERA_MODELS)), min_size=n_cam, max_size=n_cam))
    sizes = draw(st.lists(st.integers(0, 2**64 - 1), min_size=2 * n_cam, max_size=2 * n_cam))
    params = [draw(_f64((CAMERA_MODELS[m][1],))) for m in model_ids]
    cameras = Cameras(
        ids=np.array(cam_ids, dtype=np.uint32),
        model_ids=np.array(model_ids, dtype=np.int32),
        widths=np.array(sizes[:n_cam], dtype=np.uint64),
        heights=np.array(sizes[n_cam:], dtype=np.uint64),
        params=params,
    )

    # 3D points.
    n_pt = draw(st.integers(min_points, max_points))
    point_ids = draw(
        st.lists(st.integers(0, INVALID_POINT3D - 1), min_size=n_pt, max_size=n_pt, unique=True).map(
            lambda v: np.array(v, dtype=np.uint64)
        )
    )

    # Images and their 2D points.
    n_img = draw(st.integers(0, max_images))
    img_ids = draw(st.lists(st.integers(0, 2**32 - 1), min_size=n_img, max_size=n_img, unique=True))
    names = draw(st.lists(st.text(_NAME_CHARS, min_size=1, max_size=12), min_size=n_img, max_size=n_img, unique=True))
    counts = draw(hnp.arrays(np.int64, (n_img,), elements=st.integers(0, max_p2d)))
    offsets = np.zeros(n_img + 1, dtype=np.int64)
    np.cumsum(counts, out=offsets[1:])
    m = int(offsets[-1])
    # -1 = unlinked, otherwise the row of the linked 3D point.
    links = draw(hnp.arrays(np.int64, (m,), elements=st.integers(-1, n_pt - 1)))
    p2d_point3d = np.full(m, INVALID_POINT3D, dtype=np.uint64)
    linked = links >= 0
    p2d_point3d[linked] = point_ids[links[linked]]
    images = Images(
        ids=np.array(img_ids, dtype=np.uint32),
        qvec=draw(_f64((n_img, 4))),
        tvec=draw(_f64((n_img, 3))),
        camera_ids=np.array([draw(st.sampled_from(cam_ids)) for _ in range(n_img)], dtype=np.uint32),
        names=names,
        p2d_offsets=offsets,
        p2d_xy=draw(_f64((m, 2))),
        p2d_point3d=p2d_point3d,
    )

    # Tracks derived from the links, optionally reversed so order is exercised.
    image_row = np.repeat(np.arange(n_img), counts)
    local = np.arange(m) - np.repeat(offsets[:-1], counts)
    order = np.argsort(links, kind="stable")
    order = order[links[order] >= 0]
    if draw(st.booleans()):
        order = order[::-1]
        order = order[np.argsort(links[order], kind="stable")]
    t_counts = np.bincount(links[order], minlength=n_pt) if n_pt else np.zeros(0, dtype=np.int64)
    t_offsets = np.zeros(n_pt + 1, dtype=np.int64)
    np.cumsum(t_counts, out=t_offsets[1:])
    points = Points3D(
        ids=point_ids,
        xyz=draw(_f64((n_pt, 3))),
        rgb=draw(hnp.arrays(np.uint8, (n_pt, 3))),
        error=draw(_f64((n_pt,))),
        track_offsets=t_offsets,
        track_image=images.ids[image_row[order]].astype(np.uint32),
        track_p2d=local[order].astype(np.uint32),
    )

    rigs = frames = None
    if draw(st.booleans()):
        rigs = []
        for cam_id in cam_ids:
            extra: list[tuple[int, int, np.ndarray | None]] = []
            if draw(st.booleans()):
                pose = draw(st.none() | _f64((7,)))
                extra.append((1, draw(st.integers(0, 2**32 - 1)), pose))  # an IMU sensor, pose optional
            rigs.append(Rig(rig_id=cam_id, ref_sensor=(SENSOR_CAMERA, cam_id), sensors=extra))
        frames = Frames(
            ids=images.ids.copy(),
            rig_ids=images.camera_ids.copy(),
            rig_from_world=draw(_f64((n_img, 7))),
            data_offsets=np.arange(n_img + 1, dtype=np.int64),
            data_sensor_type=np.full(n_img, SENSOR_CAMERA, dtype=np.int32),
            data_sensor_id=images.camera_ids.copy(),
            data_id=images.ids.astype(np.uint64),
        )
    return ColmapModel(cameras=cameras, images=images, points3d=points, rigs=rigs, frames=frames)


def _same_array(a: np.ndarray | None, b: np.ndarray | None, what: str) -> None:
    if a is None or b is None:
        assert a is None and b is None, what
        return
    a, b = np.asarray(a), np.asarray(b)
    assert a.dtype == b.dtype, f"{what}: dtype {a.dtype} != {b.dtype}"
    assert a.shape == b.shape, f"{what}: shape {a.shape} != {b.shape}"
    if a.dtype.kind == "f":
        width = {2: np.uint16, 4: np.uint32, 8: np.uint64}[a.dtype.itemsize]
        a, b = np.ascontiguousarray(a).view(width), np.ascontiguousarray(b).view(width)
    assert np.array_equal(a, b), f"{what}: values differ"


def assert_models_equal(a: ColmapModel, b: ColmapModel) -> None:
    """Same ids in the same order, same names, every number bit-identical (floats via .view)."""
    for part in ("cameras", "images", "points3d", "frames"):
        x, y = getattr(a, part), getattr(b, part)
        if x is None or y is None:
            assert x is None and y is None, part
            continue
        for field, value in vars(x).items():
            other = getattr(y, field)
            if field == "names":
                assert value == other, f"{part}.names differ"
            elif field == "params":
                assert len(value) == len(other), "cameras.params length"
                for i, (p, q) in enumerate(zip(value, other, strict=True)):
                    _same_array(p, q, f"cameras.params[{i}]")
            else:
                _same_array(value, other, f"{part}.{field}")
    if a.rigs is None or b.rigs is None:
        assert a.rigs is None and b.rigs is None, "rigs"
        return
    assert len(a.rigs) == len(b.rigs), "rig count"
    for r, s in zip(a.rigs, b.rigs, strict=True):
        assert (r.rig_id, r.ref_sensor) == (s.rig_id, s.ref_sensor), "rig ids"
        assert len(r.sensors) == len(s.sensors), "rig sensor count"
        for (t1, i1, p1), (t2, i2, p2) in zip(r.sensors, s.sensors, strict=True):
            assert (t1, i1) == (t2, i2), "rig sensor ids"
            _same_array(p1, p2, f"rig {r.rig_id} sensor pose")


# --- Gaussian sets (Properties 26-29) ------------------------------------------------------------

_STANDARD_NAMES = frozenset(standard_names(3, True))
EXTRA_NAMES = st.from_regex(r"[a-z_]{1,8}", fullmatch=True).filter(
    lambda n: n not in _STANDARD_NAMES and not RESERVED.match(n)
)


def _bits_f32(shape: tuple[int, ...]) -> st.SearchStrategy[np.ndarray]:
    """float32 arrays drawn as uint32 bit patterns, so every NaN payload and infinity can occur."""
    return hnp.arrays(np.uint32, shape, elements=st.integers(0, 2**32 - 1)).map(lambda a: a.view(np.float32))


@st.composite
def gaussian_sets(draw: st.DrawFn, *, min_n: int = 0, max_n: int = 64) -> GaussianArrays:
    """SH degree 0-3, N rows, normals or not, 0-3 extras named from [a-z_]{1,8} minus reserved names."""
    d = draw(st.integers(0, 3))
    n = draw(st.integers(min_n, max_n))
    k = (d + 1) ** 2 - 1
    extra_names = draw(st.lists(EXTRA_NAMES, max_size=3, unique=True))
    return GaussianArrays(
        sh_degree=d,
        positions=draw(_bits_f32((n, 3))),
        normals=draw(st.none() | _bits_f32((n, 3))),
        f_dc=draw(_bits_f32((n, 3))),
        f_rest=draw(_bits_f32((n, 3, k))),
        opacity=draw(_bits_f32((n,))),
        scales=draw(_bits_f32((n, 3))),
        rotations=draw(_bits_f32((n, 4))),
        extras={name: draw(_bits_f32((n,))) for name in extra_names},
    )


def assert_gaussians_equal(a: GaussianArrays, b: GaussianArrays) -> None:
    """Same SH degree, normals indication, extras order, and every float32 bit-identical."""
    assert a.sh_degree == b.sh_degree, "sh_degree"
    assert (a.normals is None) == (b.normals is None), "normals indication"
    assert list(a.extras) == list(b.extras), "extra names or order"
    for field in ("positions", "normals", "f_dc", "f_rest", "opacity", "scales", "rotations"):
        _same_array(getattr(a, field), getattr(b, field), field)
    for name in a.extras:
        _same_array(a.extras[name], b.extras[name], f"extra {name}")


# --- Tied models (Properties 15-17) --------------------------------------------------------------


def model_from_tracks(
    image_ids: list[int],
    tracks: list[list[int]],
    *,
    unlinked: list[int],
    with_frames: bool,
    seed: int,
) -> ColmapModel:
    """A valid model with one OPENCV camera. `tracks[k]` lists the image rows that observe 3D
    point k (one 2D point per observation, in that order); `unlinked[i]` extra 2D points of image
    row i have no 3D point. Names are `<id>.jpg`. Coordinates come from `seed`."""
    rng = np.random.default_rng(seed)
    n_img, n_pt = len(image_ids), len(tracks)
    per_image: list[list[int]] = [[] for _ in range(n_img)]  # point row or -1, in 2D point order
    track_image: list[int] = []
    track_p2d: list[int] = []
    t_offsets = [0]
    for k, rows in enumerate(tracks):
        for row in rows:
            track_image.append(image_ids[row])
            track_p2d.append(len(per_image[row]))
            per_image[row].append(k)
        t_offsets.append(len(track_image))
    for row in range(n_img):
        per_image[row].extend([-1] * unlinked[row])
    point_ids = np.arange(1, n_pt + 1, dtype=np.uint64) * np.uint64(3)
    flat = [k for links in per_image for k in links]
    links = np.array(flat, dtype=np.int64)
    p2d_point3d = np.full(len(flat), INVALID_POINT3D, dtype=np.uint64)
    p2d_point3d[links >= 0] = point_ids[links[links >= 0]]
    offsets = np.zeros(n_img + 1, dtype=np.int64)
    np.cumsum([len(x) for x in per_image], out=offsets[1:])
    ids = np.array(image_ids, dtype=np.uint32)
    images = Images(
        ids=ids,
        qvec=rng.normal(size=(n_img, 4)),
        tvec=rng.normal(size=(n_img, 3)),
        camera_ids=np.ones(n_img, dtype=np.uint32),
        names=[f"{i:010d}.jpg" for i in image_ids],
        p2d_offsets=offsets,
        p2d_xy=rng.uniform(0, 64, size=(len(flat), 2)),
        p2d_point3d=p2d_point3d,
    )
    points = Points3D(
        ids=point_ids,
        xyz=rng.normal(size=(n_pt, 3)),
        rgb=rng.integers(0, 256, size=(n_pt, 3), dtype=np.uint8),
        error=rng.uniform(0, 2, size=n_pt),
        track_offsets=np.array(t_offsets, dtype=np.int64),
        track_image=np.array(track_image, dtype=np.uint32),
        track_p2d=np.array(track_p2d, dtype=np.uint32),
    )
    cameras = Cameras(
        ids=np.array([1], dtype=np.uint32),
        model_ids=np.array([4], dtype=np.int32),
        widths=np.array([64], dtype=np.uint64),
        heights=np.array([48], dtype=np.uint64),
        params=[np.array([50.0, 50.0, 32.0, 24.0, 0.0, 0.0, 0.0, 0.0])],
    )
    rigs = frames = None
    if with_frames:
        rigs = [Rig(rig_id=1, ref_sensor=(SENSOR_CAMERA, 1), sensors=[])]
        frames = Frames(
            ids=ids.copy(),
            rig_ids=np.ones(n_img, dtype=np.uint32),
            rig_from_world=np.hstack([images.qvec, images.tvec]),
            data_offsets=np.arange(n_img + 1, dtype=np.int64),
            data_sensor_type=np.full(n_img, SENSOR_CAMERA, dtype=np.int32),
            data_sensor_id=np.ones(n_img, dtype=np.uint32),
            data_id=ids.astype(np.uint64),
        )
    return ColmapModel(cameras=cameras, images=images, points3d=points, rigs=rigs, frames=frames)


@st.composite
def tied_models(draw: st.DrawFn, *, one_group: bool = False, max_images: int = 30) -> ColmapModel:
    """1-30 images split into 1-5 clusters. Each cluster gets 30-60 points seen by random
    subsets of 2-6 of its images (one image when the cluster has one), plus 0-40 bridge points
    seen across clusters and a few single-observation points. With `one_group`, each pair of
    consecutive images also shares 30 points, so all images form one Group."""
    n_img = draw(st.integers(1, max_images))
    image_ids = draw(st.lists(st.integers(1, 2**32 - 1), min_size=n_img, max_size=n_img, unique=True))
    n_clusters = draw(st.integers(1, min(5, n_img)))
    # Cluster of each image row: a shuffled assignment where every cluster has at least one image.
    labels = list(range(n_clusters)) + draw(
        st.lists(st.integers(0, n_clusters - 1), min_size=n_img - n_clusters, max_size=n_img - n_clusters)
    )
    labels = draw(st.permutations(labels))
    members = [[row for row in range(n_img) if labels[row] == c] for c in range(n_clusters)]

    tracks: list[list[int]] = []
    for rows in members:
        for _ in range(draw(st.integers(30, 60))):
            size = draw(st.integers(min(2, len(rows)), min(6, len(rows))))
            tracks.append(sorted(draw(st.permutations(rows))[:size]))
    if n_clusters > 1:
        for _ in range(draw(st.integers(0, 40))):
            a, b = draw(st.lists(st.integers(0, n_clusters - 1), min_size=2, max_size=2, unique=True))
            tracks.append([draw(st.sampled_from(members[a])), draw(st.sampled_from(members[b]))])
    for _ in range(draw(st.integers(0, 5))):
        tracks.append([draw(st.integers(0, n_img - 1))])
    if one_group:
        for row in range(n_img - 1):
            tracks.extend([[row, row + 1]] * 30)
    tracks = draw(st.permutations(tracks))
    # Some observation orders reversed, so track order is exercised.
    tracks = [t[::-1] if i % 3 == 0 else t for i, t in enumerate(tracks)]
    unlinked = draw(st.lists(st.integers(0, 2), min_size=n_img, max_size=n_img))
    return model_from_tracks(
        image_ids,
        tracks,
        unlinked=unlinked,
        with_frames=draw(st.booleans()),
        seed=draw(st.integers(0, 2**16)),
    )


# --- Messy splats (Properties 30 and 32) ---------------------------------------------------------

LOGIT_005 = np.float32(np.log(0.005 / 0.995))  # the exact cleanup cut as a float32 logit
_OPACITY = st.floats(-12, 6, width=32) | st.just(float(LOGIT_005))
_BAD = st.sampled_from([np.nan, np.inf, -np.inf])


@st.composite
def messy_splats(draw: st.DrawFn, *, min_n: int = 9, max_n: int = 400) -> GaussianArrays:
    """9-400 Gaussians at SH degree 0 or 1: 1-4 clusters, 0-10 far outliers, duplicated rows,
    opacity logits from [-12, 6] with the exact float32 logit(0.005) mixed in, and NaN or
    infinity in a random property (normals and extras included) of 0-20 rows.

    Bulk values come from a drawn numpy seed so that examples stay cheap; the structure
    (sizes, cluster centres, outliers, duplicates, faults, opacities) is drawn directly.
    """
    d = draw(st.integers(0, 1))
    n = draw(st.integers(min_n, max_n))
    k = (d + 1) ** 2 - 1
    rng = np.random.default_rng(draw(st.integers(0, 2**32 - 1)))

    centres = draw(
        st.lists(st.tuples(*[st.floats(-50, 50)] * 3), min_size=1, max_size=4).map(lambda c: np.array(c, np.float64))
    )
    spreads = rng.uniform(0.05, 2.0, len(centres))
    which = rng.integers(0, len(centres), n)
    pos = centres[which] + rng.normal(size=(n, 3)) * spreads[which, None]
    n_out = draw(st.integers(0, min(10, n)))
    out_rows = rng.choice(n, n_out, replace=False)
    pos[out_rows] = rng.choice([-1, 1], (n_out, 3)) * rng.uniform(1e3, 1e5, (n_out, 3))

    names = ("extra_a",) if draw(st.booleans()) else ()
    g = GaussianArrays(
        sh_degree=d,
        positions=pos.astype(np.float32),
        normals=rng.normal(size=(n, 3)).astype(np.float32) if draw(st.booleans()) else None,
        f_dc=rng.normal(size=(n, 3)).astype(np.float32),
        f_rest=rng.normal(size=(n, 3, k)).astype(np.float32),
        opacity=draw(hnp.arrays(np.float32, n, elements=_OPACITY)),
        scales=rng.normal(-3, 1, (n, 3)).astype(np.float32),
        rotations=rng.normal(size=(n, 4)).astype(np.float32),
        extras={name: rng.normal(size=n).astype(np.float32) for name in names},
    )
    blocks = [g.positions, g.f_dc, g.f_rest, g.opacity, g.scales, g.rotations, *g.extras.values()]
    if g.normals is not None:
        blocks.append(g.normals)

    # Duplicated rows: every property copied from another row.
    for _ in range(draw(st.integers(0, 5))):
        src, dst = rng.integers(0, n, 2)
        for b in blocks:
            b[dst] = b[src]

    # Non-finite values in a random property of 0-20 rows.
    for row in draw(st.lists(st.integers(0, n - 1), max_size=20)):
        b = blocks[draw(st.integers(0, len(blocks) - 1))]
        flat = b[row].reshape(-1) if b.ndim > 1 else None
        if flat is not None and flat.size:
            flat[draw(st.integers(0, flat.size - 1))] = draw(_BAD)
        elif flat is None:
            b[row] = draw(_BAD)
    return g
