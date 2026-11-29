"""PLY_IO tests (Requirements 12.1-12.7)."""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from pipeline.errors import PlyFormatError
from pipeline.splat_ply import GaussianArrays, parse_header, read_layout, read_splat, standard_names, write_splat
from tests.strategies import assert_gaussians_equal, gaussian_sets


def _requirement_order(g: GaussianArrays) -> tuple[str, ...]:
    """Property order written out from Requirement 12.1."""
    k = (g.sh_degree + 1) ** 2 - 1
    names = ["x", "y", "z"]
    if g.normals is not None:
        names += ["nx", "ny", "nz"]
    names += ["f_dc_0", "f_dc_1", "f_dc_2"]
    names += [f"f_rest_{i}" for i in range(3 * k)]
    names += ["opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]
    return (*names, *g.extras)


# Feature: commit-pipeline, Property 26: Splat_PLY round trip is bit-exact
@given(g=gaussian_sets())
def test_round_trip_is_bit_exact(g: GaussianArrays) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "splat.ply"
        write_splat(path, g)
        header = parse_header(path)
        expected = _requirement_order(g)
        assert header.elements == (("vertex", len(g.positions)),)
        assert header.properties == tuple(("float", name) for name in expected)
        assert_gaussians_equal(read_splat(path), g)
        # Channel-major f_rest: file column f_rest_{c*K + j} holds f_rest[:, c, j].
        k = (g.sh_degree + 1) ** 2 - 1
        if k and len(g.positions):
            raw = path.read_bytes()[header.body_offset :]
            row0 = np.frombuffer(raw, dtype="<f4", count=len(expected)).view(np.uint32)
            first_rest = expected.index("f_rest_0")
            assert np.array_equal(row0[first_rest : first_rest + 3 * k], g.f_rest[0].reshape(-1).view(np.uint32))


# --- Properties 27, 28 and 29 (tasks 7.4, 7.5, 7.6) -------------------------------------------

NON_FLOAT32 = ("char", "uchar", "short", "ushort", "int", "uint", "double", "int8", "uint8", "int32", "float64")


def _write_raw(path: Path, props: list[tuple[str, str]], count: int, body: bytes) -> None:
    lines = ["ply", "format binary_little_endian 1.0", f"element vertex {count}"]
    lines += [f"property {t} {n}" for t, n in props]
    lines.append("end_header")
    path.write_bytes(("\n".join(lines) + "\n").encode("ascii") + body)


@st.composite
def layout_mutations(draw: st.DrawFn) -> tuple[list[tuple[str, str]], str]:
    """A valid property list with one mutation, and the text naming the first fault."""
    d = draw(st.integers(0, 3))
    normals = draw(st.booleans())
    required = list(standard_names(d, normals))
    extras = draw(st.lists(st.sampled_from(["extra_a", "seg", "label_1"]), max_size=2, unique=True))
    names = required + extras
    props = [("float", n) for n in names]
    kind = draw(st.sampled_from(["drop", "type", "swap", "rest_count"]))
    if kind == "drop":
        i = draw(st.integers(0, len(required) - 1))
        dropped = props.pop(i)[1]
        return props, f"missing property {dropped}"
    if kind == "type":
        i = draw(st.integers(0, len(names) - 1))
        ptype = draw(st.sampled_from(NON_FLOAT32))
        props[i] = (ptype, names[i])
        return props, f"property {names[i]} has type {ptype}"
    if kind == "swap":
        i, j = draw(st.lists(st.integers(0, len(required) - 1), min_size=2, max_size=2, unique=True).map(sorted))
        props[i], props[j] = props[j], props[i]
        return props, f"property {props[i][1]} is out of order"
    k = 3 * ((d + 1) ** 2 - 1)
    new_k = draw(st.integers(1, 60).filter(lambda v: v not in (0, 9, 24, 45)))
    first_rest = 6 + (3 if normals else 0)
    rest = [("float", f"f_rest_{i}") for i in range(new_k)]
    props = props[:first_rest] + rest + props[first_rest + k :]
    expected = f"missing property f_rest_{new_k}" if new_k < 45 else "property f_rest_45 is not part"
    return props, expected


# Feature: commit-pipeline, Property 27: Layout faults name the first wrong property
@given(case=layout_mutations(), count=st.integers(0, 3))
def test_layout_faults_name_the_first_wrong_property(case: tuple[list[tuple[str, str]], str], count: int) -> None:
    props, expected = case
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "bad.ply"
        _write_raw(path, props, count, bytes(4 * len(props) * count))
        with pytest.raises(PlyFormatError) as info:
            read_layout(path)
        assert info.value.path == path
        assert str(path) in str(info.value)
        assert expected in str(info.value), str(info.value)


# Feature: commit-pipeline, Property 28: Short bodies are refused with byte counts
@given(g=gaussian_sets(min_n=1, max_n=16), data=st.data())
def test_short_bodies_are_refused_with_byte_counts(g: GaussianArrays, data: st.DataObject) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "splat.ply"
        write_splat(path, g)
        layout = read_layout(path)
        body = layout.vertex_count * layout.row_bytes
        k = data.draw(st.integers(1, body), label="k")
        raw = path.read_bytes()
        path.write_bytes(raw[:-k])
        expected = f"expected {body} bytes after the header, got {body - k}"
        for reader in (read_layout, read_splat):
            with pytest.raises(PlyFormatError) as info:
                reader(path)
            assert info.value.path == path
            assert expected in str(info.value), str(info.value)


class _ExplodingArray(np.ndarray):
    """Raises when sliced from a given row, to inject a failure in the middle of a write."""

    explode_at: int = 0

    def __getitem__(self, key: object) -> object:
        if isinstance(key, slice) and (key.start or 0) >= self.explode_at:
            raise RuntimeError("injected write failure")
        return super().__getitem__(key)


@st.composite
def faulty_writes(draw: st.DrawFn) -> tuple[GaussianArrays, str]:
    g = draw(gaussian_sets(min_n=2, max_n=12))
    kind = draw(st.sampled_from(["rows", "sh", "empty_extra", "standard_extra", "exception"]))
    n = len(g.positions)
    if kind == "rows":
        field = draw(st.sampled_from(["f_dc", "opacity", "scales", "rotations", "f_rest"]))
        setattr(g, field, getattr(g, field)[: draw(st.integers(0, n - 1))])
    elif kind == "sh":
        g.sh_degree = draw(st.sampled_from([-1, 4, 5, 100]))
    elif kind == "empty_extra":
        g.extras[""] = np.zeros(n, dtype=np.float32)
    elif kind == "standard_extra":
        name = draw(st.sampled_from(["x", "opacity", "nx", "f_dc_0", "f_rest_0", "scale_1", "rot_3"]))
        g.extras[name] = np.zeros(n, dtype=np.float32)
    else:
        arr = g.positions.view(_ExplodingArray)
        arr.explode_at = draw(st.integers(1, n - 1))
        g.positions = arr
    return g, kind


# Feature: commit-pipeline, Property 29: A refused write changes nothing
@given(case=faulty_writes(), existing=st.none() | st.binary(min_size=1, max_size=64))
def test_a_refused_write_changes_nothing(case: tuple[GaussianArrays, str], existing: bytes | None) -> None:
    g, kind = case
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        path = folder / "out.ply"
        if existing is not None:
            path.write_bytes(existing)
        if kind == "exception":
            import pipeline.splat_ply as splat_ply

            old = splat_ply._WRITE_CHUNK
            splat_ply._WRITE_CHUNK = 1
            try:
                with pytest.raises(RuntimeError, match="injected"):
                    write_splat(path, g)
            finally:
                splat_ply._WRITE_CHUNK = old
        else:
            with pytest.raises(PlyFormatError):
                write_splat(path, g)
        names = sorted(p.name for p in folder.iterdir())
        if existing is None:
            assert names == []
        else:
            assert names == ["out.ply"]
            assert path.read_bytes() == existing


# --- end_header only as a line of its own ------------------------------------------------------


@given(g=gaussian_sets(min_n=1, max_n=4), name=st.sampled_from(["end_header", "seen_end_header", "xend_header"]))
def test_an_extra_named_like_end_header_round_trips(g: GaussianArrays, name: str) -> None:
    # The writer accepts any printable one-word extra name; the reader took the first
    # "end_header\n" anywhere in the header (here inside a property line) as its end.
    g.extras = {name: np.arange(len(g.positions), dtype=np.float32)}
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "splat.ply"
        write_splat(path, g)
        assert_gaussians_equal(read_splat(path), g)


def test_a_comment_mentioning_end_header_is_not_the_end(tmp_path: Path) -> None:
    names = standard_names(0, False)
    lines = ["ply", "format binary_little_endian 1.0", "comment written before end_header", "element vertex 2"]
    lines += [f"property float {n}" for n in names] + ["end_header"]
    head = ("\n".join(lines) + "\n").encode("ascii")
    path = tmp_path / "commented.ply"
    path.write_bytes(head + np.zeros((2, len(names)), dtype="<f4").tobytes())
    header = parse_header(path)
    assert header.body_offset == len(head)
    assert header.elements == (("vertex", 2),)
    assert read_layout(path).vertex_count == 2
