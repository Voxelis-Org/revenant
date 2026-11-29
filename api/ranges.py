"""Byte ranges, ETags and conditional requests for the files the API sends (docs/api.md "Files").

Pure functions, stdlib only, following RFC 9110:

- `parse_range(header, size)`: one `bytes=` range (`a-b`, `a-`, suffix `-n`) as a `ByteRange`
  with its end clamped to size - 1; `Unsatisfiable` (416) when it starts at or past the end or
  is `-0`; None (send the whole file, 200) when the header is absent, malformed, in another unit
  or asks for several ranges, which RFC 9110 14.2 allows a server to ignore.
- `make_etag(size, mtime_ns, ino)`: a strong ETag from the file's metadata. Outputs are written
  atomically (temp file, then `os.replace`), so new content always means a new inode and mtime.
- `not_modified(if_none_match, etag)`: If-None-Match with weak comparison (13.1.2) -> 304.
- `range_allowed(if_range, etag)`: If-Range with strong comparison (13.1.5); a date never
  matches, because no Last-Modified is sent.
- `plan(...)`: all of the above in the order of RFC 9110 13.2.2, as the status, the byte
  window and the headers of the answer.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import dataclass
from typing import BinaryIO

CHUNK = 1 << 20  # a partial body is read and sent in 1 MiB pieces
_BIG = 1 << 62  # a position with more than 18 digits is past every real file
_RANGE = re.compile(r"bytes[ \t]*=[ \t]*([0-9]*)[ \t]*-[ \t]*([0-9]*)[ \t]*", re.IGNORECASE)
_ETAG = re.compile(r'(W/)?("[\x21\x23-\x7e\x80-\xff]*")')
_SEPARATORS = " \t,"

Headers = list[tuple[str, str]]


@dataclass(frozen=True)
class ByteRange:
    """Bytes `start` to `end` of a file of `size` bytes, both ends included."""

    start: int
    end: int
    size: int

    @property
    def length(self) -> int:
        return self.end - self.start + 1

    @property
    def content_range(self) -> str:
        return f"bytes {self.start}-{self.end}/{self.size}"


@dataclass(frozen=True)
class Unsatisfiable:
    """No byte of the asked range exists in a file of `size` bytes (416)."""

    size: int

    @property
    def content_range(self) -> str:
        return f"bytes */{self.size}"


def _position(digits: str) -> int:
    return _BIG if len(digits) > 18 else int(digits)


def parse_range(header: str | None, size: int) -> ByteRange | Unsatisfiable | None:
    """The single byte range `header` asks of a file of `size` bytes (module docstring)."""
    if header is None:
        return None
    match = _RANGE.fullmatch(header.strip())
    if match is None:  # absent unit, another unit, several ranges, or not a range at all
        return None
    first, last = match[1], match[2]
    if first:
        start = _position(first)
        if last and _position(last) < start:  # an invalid range-spec: the header is ignored
            return None
        if start >= size:
            return Unsatisfiable(size)
        end = min(_position(last), size - 1) if last else size - 1
        return ByteRange(start, end, size)
    if not last:  # "bytes=-"
        return None
    suffix = _position(last)
    if suffix == 0:
        return Unsatisfiable(size)
    if size == 0:  # a suffix of an empty file is empty: no Content-Range can say so, send it all
        return None
    return ByteRange(max(0, size - suffix), size - 1, size)


def make_etag(size: int, mtime_ns: int, ino: int = 0) -> str:
    """A strong ETag, `"<ino>-<size>-<mtime_ns>"` in hex."""
    return f'"{ino:x}-{size:x}-{mtime_ns:x}"'


def parse_etags(header: str) -> list[tuple[bool, str]] | None:
    """The entity tags of an If-None-Match list as (weak, tag with its quotes); `*` gives
    [(False, "*")]. Empty list elements are skipped (RFC 9110 5.6.1); None when malformed."""
    if header.strip() == "*":
        return [(False, "*")]
    tags: list[tuple[bool, str]] = []
    pos, end = 0, len(header)
    while True:
        while pos < end and header[pos] in _SEPARATORS:
            pos += 1
        if pos == end:
            return tags or None
        match = _ETAG.match(header, pos)
        if match is None:
            return None
        tags.append((match[1] is not None, match[2]))
        pos = match.end()
        while pos < end and header[pos] in " \t":
            pos += 1
        if pos < end and header[pos] != ",":
            return None


def not_modified(if_none_match: str | None, etag: str) -> bool:
    """True when If-None-Match names `etag` (weak comparison) or is `*`: answer 304."""
    if if_none_match is None:
        return False
    tags = parse_etags(if_none_match)
    if tags is None:
        return False
    return any(tag == "*" or tag == etag for _, tag in tags)


def range_allowed(if_range: str | None, etag: str) -> bool:
    """True when there is no If-Range or it is `etag` exactly and strong; a date never matches."""
    if if_range is None:
        return True
    text = if_range.strip()
    return not text.startswith("W/") and text == etag


def cache_control(name: str) -> str:
    """`no-store` for JSON (reports change while a job runs), `no-cache` for the rest: the
    browser keeps the file and revalidates it with its ETag, a cheap 304 when unchanged."""
    return "no-store" if name.lower().endswith(".json") else "no-cache"


@dataclass(frozen=True)
class Plan:
    """What to answer: `status` (200, 206, 304 or 416), `length` bytes from `start`, and
    `headers` (no Content-Type, Cache-Control or nosniff: the caller adds those)."""

    status: int
    start: int
    length: int
    headers: Headers


def plan(
    size: int,
    etag: str,
    *,
    range_header: str | None = None,
    if_none_match: str | None = None,
    if_range: str | None = None,
) -> Plan:
    """The answer to a GET or HEAD of a file of `size` bytes with ETag `etag` (RFC 9110 13.2.2:
    If-None-Match first, then Range when If-Range allows it)."""
    base = [("Accept-Ranges", "bytes"), ("ETag", etag)]
    if not_modified(if_none_match, etag):
        return Plan(304, 0, 0, [*base, ("Content-Length", str(size))])
    asked = parse_range(range_header, size) if range_allowed(if_range, etag) else None
    if isinstance(asked, Unsatisfiable):
        return Plan(416, 0, 0, [*base, ("Content-Range", asked.content_range)])
    if isinstance(asked, ByteRange):
        headers = [*base, ("Content-Range", asked.content_range), ("Content-Length", str(asked.length))]
        return Plan(206, asked.start, asked.length, headers)
    return Plan(200, 0, size, [*base, ("Content-Length", str(size))])


class FileSlice:
    """`length` bytes of `f` from `start`, sent in 1 MiB pieces; the server calls `close` (WSGI)."""

    def __init__(self, f: BinaryIO, start: int, length: int, chunk: int = CHUNK) -> None:
        self._f, self._start, self._length, self._chunk = f, start, length, chunk

    def __iter__(self) -> Iterator[bytes]:
        self._f.seek(self._start)
        left = self._length
        while left > 0:
            data = self._f.read(min(left, self._chunk))
            if not data:  # the file shrank: stop short, the server closes the connection
                return
            left -= len(data)
            yield data

    def close(self) -> None:
        self._f.close()
