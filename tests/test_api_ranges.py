"""Unit tests for api/ranges.py: Range, ETag, If-None-Match and If-Range (RFC 9110). CPU only."""

from __future__ import annotations

import io

import pytest
from hypothesis import given
from hypothesis import strategies as st

from api.ranges import (
    ByteRange,
    FileSlice,
    Unsatisfiable,
    cache_control,
    make_etag,
    not_modified,
    parse_etags,
    parse_range,
    plan,
    range_allowed,
)

sizes = st.integers(min_value=1, max_value=1 << 40)


# --- parse_range ---------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("header", "size", "expected"),
    [
        ("bytes=0-499", 1000, (0, 499)),
        ("bytes=500-999", 1000, (500, 999)),
        ("bytes=500-", 1000, (500, 999)),
        ("bytes=-500", 1000, (500, 999)),
        ("bytes=-5000", 1000, (0, 999)),  # a suffix longer than the file is the whole file
        ("bytes=0-0", 1000, (0, 0)),
        ("bytes=999-999", 1000, (999, 999)),
        ("bytes=900-5000", 1000, (900, 999)),  # end clamped to size - 1
        ("bytes=0-99999999999999999999999", 1000, (0, 999)),  # very long last-pos
        ("Bytes=1-2", 10, (1, 2)),  # the unit is case-insensitive
        (" bytes=1-2 ", 10, (1, 2)),
        ("bytes = 1 - 2", 10, (1, 2)),
        ("bytes=-1", 1, (0, 0)),
    ],
)
def test_satisfiable_ranges(header: str, size: int, expected: tuple[int, int]) -> None:
    got = parse_range(header, size)
    assert isinstance(got, ByteRange)
    assert (got.start, got.end) == expected
    assert got.content_range == f"bytes {expected[0]}-{expected[1]}/{size}"


@pytest.mark.parametrize(
    ("header", "size"),
    [
        ("bytes=1000-", 1000),
        ("bytes=1000-2000", 1000),
        ("bytes=-0", 1000),
        ("bytes=0-", 0),
        ("bytes=0-0", 0),
        ("bytes=99999999999999999999999-", 1000),
    ],
)
def test_unsatisfiable_ranges(header: str, size: int) -> None:
    got = parse_range(header, size)
    assert got == Unsatisfiable(size)
    assert got.content_range == f"bytes */{size}"


@pytest.mark.parametrize(
    "header",
    [
        None,
        "",
        "bytes=",
        "bytes=-",
        "bytes=5-1",  # last-pos before first-pos: invalid, ignored
        "bytes=0-1,5-6",  # several ranges: ignored (RFC 9110 14.2 allows it)
        "bytes=0-1, -5",
        "items=0-1",
        "0-1",
        "bytes 0-1",
        "bytes=a-b",
        "bytes=1-2-3",
        "bytes=+1-2",
        "bytes=0x1-2",
        "bytes=١-٢",  # non-ASCII digits are not DIGIT
    ],
)
def test_malformed_or_multiple_ranges_are_ignored(header: str | None) -> None:
    assert parse_range(header, 1000) is None


def test_a_suffix_of_an_empty_file_sends_it_all() -> None:
    assert parse_range("bytes=-5", 0) is None


@given(size=sizes, data=st.data())
def test_any_valid_range_lies_inside_the_file(size: int, data: st.DataObject) -> None:
    first = data.draw(st.integers(min_value=0, max_value=size - 1))
    last = data.draw(st.one_of(st.none(), st.integers(min_value=first, max_value=size * 2)))
    header = f"bytes={first}-" + ("" if last is None else str(last))
    got = parse_range(header, size)
    assert isinstance(got, ByteRange)
    assert 0 <= got.start <= got.end < size
    assert got.start == first
    assert got.end == (size - 1 if last is None else min(last, size - 1))
    assert got.length == got.end - got.start + 1
    assert 1 <= got.length <= size


@given(size=sizes, suffix=st.integers(min_value=1, max_value=1 << 42))
def test_any_suffix_range_is_the_last_bytes(size: int, suffix: int) -> None:
    got = parse_range(f"bytes=-{suffix}", size)
    assert isinstance(got, ByteRange)
    assert 0 <= got.start <= got.end == size - 1
    assert got.length == min(suffix, size)


@given(size=st.integers(min_value=0, max_value=1 << 40), extra=st.integers(min_value=0, max_value=1 << 40))
def test_any_range_from_the_end_on_is_unsatisfiable(size: int, extra: int) -> None:
    assert parse_range(f"bytes={size + extra}-", size) == Unsatisfiable(size)


# --- ETags ---------------------------------------------------------------------------------------


def test_make_etag_is_strong_and_changes_with_the_file() -> None:
    tag = make_etag(10, 123, 7)
    assert tag.startswith('"') and tag.endswith('"') and not tag.startswith("W/")
    assert parse_etags(tag) == [(False, tag)]
    assert tag != make_etag(11, 123, 7) != make_etag(10, 124, 7) != make_etag(10, 123, 8)
    assert tag == make_etag(10, 123, 7)


@pytest.mark.parametrize(
    ("header", "expected"),
    [
        ('"a"', [(False, '"a"')]),
        ('W/"a"', [(True, '"a"')]),
        ('"a", W/"b" ,"c"', [(False, '"a"'), (True, '"b"'), (False, '"c"')]),
        ('"a",,"b",', [(False, '"a"'), (False, '"b"')]),  # empty list elements are skipped
        ('""', [(False, '""')]),
        ("*", [(False, "*")]),
        ("", None),
        ("a", None),
        ('"a" "b"', None),
        ('"a', None),
        ('w/"a"', None),
    ],
)
def test_parse_etags(header: str, expected) -> None:
    assert parse_etags(header) == expected


def test_not_modified_uses_weak_comparison() -> None:
    tag = make_etag(10, 123, 7)
    assert not_modified(tag, tag)
    assert not_modified(f"W/{tag}", tag)
    assert not_modified(f'"other", {tag}', tag)
    assert not_modified("*", tag)
    assert not not_modified(None, tag)
    assert not not_modified('"other"', tag)
    assert not not_modified("garbage", tag)


def test_range_allowed_uses_strong_comparison() -> None:
    tag = make_etag(10, 123, 7)
    assert range_allowed(None, tag)
    assert range_allowed(tag, tag)
    assert range_allowed(f" {tag} ", tag)
    assert not range_allowed(f"W/{tag}", tag)  # a weak validator never allows a range
    assert not range_allowed('"other"', tag)
    assert not range_allowed("Sat, 29 Nov 2026 10:00:00 GMT", tag)  # no Last-Modified is sent


def test_cache_control() -> None:
    assert cache_control("train.json") == cache_control("REPORT.JSON") == "no-store"
    for name in ("clean.ply", "diff.ply", "3.png", "f_0001.jpg", "video.mp4", "index.html", "app.js"):
        assert cache_control(name) == "no-cache"


# --- plan ----------------------------------------------------------------------------------------

TAG = make_etag(1000, 5, 1)


def headers(p) -> dict[str, str]:
    return dict(p.headers)


def test_plan_full_file() -> None:
    p = plan(1000, TAG)
    assert (p.status, p.start, p.length) == (200, 0, 1000)
    assert headers(p) == {"Accept-Ranges": "bytes", "ETag": TAG, "Content-Length": "1000"}


def test_plan_partial() -> None:
    p = plan(1000, TAG, range_header="bytes=100-199")
    assert (p.status, p.start, p.length) == (206, 100, 100)
    assert headers(p) == {
        "Accept-Ranges": "bytes",
        "ETag": TAG,
        "Content-Range": "bytes 100-199/1000",
        "Content-Length": "100",
    }


def test_plan_unsatisfiable() -> None:
    p = plan(1000, TAG, range_header="bytes=1000-")
    assert p.status == 416 and p.length == 0
    assert headers(p)["Content-Range"] == "bytes */1000" and "Content-Length" not in headers(p)


def test_plan_not_modified_wins_over_range() -> None:
    p = plan(1000, TAG, range_header="bytes=0-1", if_none_match=TAG)
    assert (p.status, p.length) == (304, 0)
    assert "Content-Range" not in headers(p) and headers(p)["ETag"] == TAG
    assert plan(1000, TAG, range_header="bytes=5000-", if_none_match="*").status == 304


def test_plan_if_range() -> None:
    assert plan(1000, TAG, range_header="bytes=0-1", if_range=TAG).status == 206
    assert plan(1000, TAG, range_header="bytes=0-1", if_range='"stale"').status == 200
    assert plan(1000, TAG, range_header="bytes=5000-", if_range='"stale"').status == 200
    assert plan(1000, TAG, range_header="bytes=0-1", if_none_match='"stale"').status == 206


@given(size=sizes, data=st.data())
def test_plan_lengths_match_content_length(size: int, data: st.DataObject) -> None:
    first = data.draw(st.integers(min_value=0, max_value=size - 1))
    p = plan(size, TAG, range_header=f"bytes={first}-")
    assert p.status == 206 and p.start == first
    assert int(headers(p)["Content-Length"]) == p.length == size - first


# --- FileSlice -----------------------------------------------------------------------------------


class Tracked(io.BytesIO):
    reads: list[int]

    def read(self, size: int | None = -1) -> bytes:
        self.reads.append(-1 if size is None else size)
        return super().read(size)


@given(
    data=st.binary(min_size=1, max_size=300),
    chunk=st.integers(min_value=1, max_value=64),
    window=st.data(),
)
def test_file_slice_sends_exactly_the_window_in_chunks(data: bytes, chunk: int, window: st.DataObject) -> None:
    start = window.draw(st.integers(min_value=0, max_value=len(data) - 1))
    end = window.draw(st.integers(min_value=start, max_value=len(data) - 1))
    f = Tracked(data)
    f.reads = []
    body = FileSlice(f, start, end - start + 1, chunk)
    pieces = list(body)
    assert b"".join(pieces) == data[start : end + 1]
    assert all(0 < len(p) <= chunk for p in pieces)
    assert all(0 < n <= chunk for n in f.reads)  # never one read of the whole file
    body.close()
    assert f.closed


def test_file_slice_stops_short_when_the_file_shrank() -> None:
    body = FileSlice(io.BytesIO(b"abc"), 1, 10, 4)
    assert b"".join(body) == b"bc"
