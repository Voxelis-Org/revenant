"""The WSGI application of the API (docs/api.md): guards, routes, uploads and file sending.

Stdlib only. `make_app(root, jobs)` answers every endpoint under /api/v1 from `api.store`
(outputs/) and the JobQueue `jobs`; with `web_dir` other GET paths serve the web app's files.

Every request passes the guards first: the Host header must name this machine (127.0.0.1,
localhost or [::1], any port) and POST, PUT and DELETE need `X-Revenant: 1`. Errors are JSON
`{"error": {"code", "message"}}`; an unexpected exception answers 500 with a generic message
and its traceback goes to `wsgi.errors`, never into the body. An upload is refused (404, 400,
409, 403, 429, 413) before a single byte of its body is read.
"""

from __future__ import annotations

import json
import mimetypes
import os
import re
import stat
import sys
import threading
import traceback
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import ExitStack, contextmanager, suppress
from dataclasses import dataclass
from http import HTTPStatus
from pathlib import Path
from typing import Any, BinaryIO
from urllib.parse import parse_qs, unquote

from api import ranges, store
from api.common import (
    JOB_ID,
    VIDEO_EXTENSIONS,
    ApiError,
    BadRequest,
    Conflict,
    Forbidden,
    NotFound,
    RepeatIneligible,
    TooLarge,
    check_name,
)
from pipeline.fsutil import atomic_open, file_lock, inside
from pipeline.paths import diff_dir
from pipeline.repeat import RepeatRefused, repeat_candidates, repeat_placement
from pipeline.settings import PRIOR_MODES

API_PREFIX = ("api", "v1")
CHUNK = 1 << 20  # uploads are read and files sent in 1 MiB pieces
MAX_JSON_BYTES = 64 << 10
ALLOWED_HOSTS = ("127.0.0.1", "localhost", "[::1]")
WRITE_METHODS = ("POST", "PUT", "DELETE")
VIDEO_TYPES = {
    "video/mp4": ".mp4",
    "video/quicktime": ".mov",
    "video/x-m4v": ".m4v",
    "video/webm": ".webm",
    "video/x-matroska": ".mkv",
}
_HOST = re.compile(r"(?P<host>\[[^\]]*\]|[^:\[\]]*)(?::[0-9]*)?")
_DIGITS = re.compile(r"[0-9]+")

StartResponse = Callable[..., Any]
Headers = list[tuple[str, str]]


class MethodNotAllowed(ApiError):
    status, code = 405, "method_not_allowed"

    def __init__(self, allow: Sequence[str]) -> None:
        super().__init__(f"use {', '.join(allow)} on this path")
        self.allow = tuple(allow)


@dataclass
class Response:
    status: int
    headers: Headers
    body: Iterable[bytes]


@dataclass
class Request:
    environ: dict
    method: str
    query: dict[str, list[str]]


def json_response(obj: object, status: int = 200, extra: Headers | None = None) -> Response:
    body = json.dumps(obj, allow_nan=False, default=str).encode("utf-8")
    headers = [
        ("Content-Type", "application/json"),
        ("Content-Length", str(len(body))),
        ("Cache-Control", "no-store"),
        ("X-Content-Type-Options", "nosniff"),
        *(extra or []),
    ]
    return Response(status, headers, [body])


def error_response(exc: ApiError) -> Response:
    extra = [("Allow", ", ".join(exc.allow))] if isinstance(exc, MethodNotAllowed) else None
    return json_response({"error": {"code": exc.code, "message": exc.message}}, exc.status, extra)


def _status_line(status: int) -> str:
    try:
        return f"{status} {HTTPStatus(status).phrase}"
    except ValueError:
        return f"{status} Unknown"


# --- request parts -------------------------------------------------------------------------------


def host_allowed(environ: Mapping[str, Any]) -> bool:
    """The Host header (SERVER_NAME when absent) names 127.0.0.1, localhost or [::1], any port."""
    value = environ.get("HTTP_HOST")
    if value is None:
        value = environ.get("SERVER_NAME", "")
    match = _HOST.fullmatch(str(value).strip().lower())
    return match is not None and match["host"] in ALLOWED_HOSTS


def path_segments(environ: Mapping[str, Any]) -> list[str]:
    """PATH_INFO split on "/" and each segment percent-decoded. One leading and one trailing
    slash are dropped, so "/" gives [] and "/api/v1/places/" the same as "/api/v1/places"."""
    raw = environ.get("PATH_INFO") or "/"
    try:
        path = raw.encode("latin-1").decode("utf-8")  # PEP 3333: bytes carried as latin-1
        parts = path.split("/")
        if parts and parts[0] == "":
            parts = parts[1:]
        if parts and parts[-1] == "":
            parts = parts[:-1]
        return [unquote(p, errors="strict") for p in parts]
    except UnicodeError:
        raise BadRequest("the path is not valid UTF-8") from None


def safe_relative(segments: Sequence[str]) -> str:
    """The segments joined with "/"; BadRequest for an empty, ".", ".." or NUL segment or one
    holding "/" or "\\" after decoding."""
    for s in segments:
        if s in ("", ".", "..") or "/" in s or "\\" in s or "\x00" in s:
            raise BadRequest(f"bad path segment {s!r}")
    return "/".join(segments)


def content_length(environ: Mapping[str, Any]) -> int | None:
    """CONTENT_LENGTH as an int; None when absent or empty, BadRequest when not a whole number."""
    raw = str(environ.get("CONTENT_LENGTH") or "").strip()
    if not raw:
        return None
    if _DIGITS.fullmatch(raw) is None:
        raise BadRequest(f"Content-Length must be a whole number of bytes, got {raw!r}")
    if len(raw) > 18:  # past every limit here; int() refuses very long digit strings
        return 1 << 62
    return int(raw)


def read_exact(stream: BinaryIO, length: int) -> bytes:
    """Exactly `length` bytes of the request body; BadRequest when it ends early."""
    parts, left = [], length
    while left:
        chunk = _read_chunk(stream, min(left, CHUNK), length - left, length)
        parts.append(chunk)
        left -= len(chunk)
    return b"".join(parts)


def copy_exact(stream: BinaryIO, out: BinaryIO, length: int) -> None:
    """Copy exactly `length` bytes of the request body to `out`, 1 MiB at a time; BadRequest when
    it ends early or breaks off (raised inside `atomic_open`, so no file is left)."""
    left = length
    while left:
        chunk = _read_chunk(stream, min(left, CHUNK), length - left, length)
        out.write(chunk)
        left -= len(chunk)


def _read_chunk(stream: BinaryIO, size: int, got: int, length: int) -> bytes:
    try:
        chunk = stream.read(size)
    except OSError as exc:
        raise BadRequest(f"the body broke off after {got} of {length} bytes") from exc
    if not chunk:
        raise BadRequest(f"the body ended after {got} of {length} bytes")
    return chunk[:size]


def json_body(environ: Mapping[str, Any]) -> dict:
    """The request body as a JSON object of at most 64 KiB; BadRequest otherwise."""
    length = content_length(environ)
    if not length:
        raise BadRequest("send a JSON object as the body")
    if length > MAX_JSON_BYTES:
        raise BadRequest(f"the JSON body is over {MAX_JSON_BYTES} bytes")
    data = read_exact(environ["wsgi.input"], length)
    try:
        obj = json.loads(data.decode("utf-8"))
    except (ValueError, RecursionError):  # UnicodeDecodeError and JSONDecodeError are ValueErrors
        raise BadRequest("the body is not valid JSON") from None
    if not isinstance(obj, dict):
        raise BadRequest("the body must be a JSON object")
    return obj


def video_extension(environ: Mapping[str, Any]) -> str:
    """From Content-Type, else the X-Filename header's extension when allowed, else .mp4."""
    ctype = str(environ.get("CONTENT_TYPE") or "").split(";", 1)[0].strip().lower()
    if ctype in VIDEO_TYPES:
        return VIDEO_TYPES[ctype]
    ext = os.path.splitext(str(environ.get("HTTP_X_FILENAME") or ""))[1].lower()
    return ext if ext in VIDEO_EXTENSIONS else ".mp4"


def diff_wanted(query: Mapping[str, list[str]]) -> bool:
    """`?diff=0` turns the follow-up diff off; absent or `1` keeps it; anything else is a BadRequest."""
    values = query.get("diff", [])
    if not values:
        return True
    if values[-1] in ("0", "1"):
        return values[-1] == "1"
    raise BadRequest(f"diff must be 0 or 1, got {values[-1]!r}")


def content_type(name: str) -> str:
    if name.lower().endswith(".ply"):
        return "application/octet-stream"
    if name.lower().endswith(".sog"):  # a ZIP of meta.json and WebP images (pipeline/splat_view.py)
        return "application/zip"
    ctype = mimetypes.guess_type(name)[0] or "application/octet-stream"
    if ctype.startswith("text/") or ctype in ("application/javascript", "text/javascript"):
        ctype += "; charset=utf-8"
    return ctype


class FileChunks:
    """A file sent in 1 MiB pieces; the server calls `close` when done (WSGI)."""

    def __init__(self, f: BinaryIO) -> None:
        self._f = f

    def __iter__(self) -> Iterator[bytes]:
        while chunk := self._f.read(CHUNK):
            yield chunk

    def close(self) -> None:
        self._f.close()


def file_response(path: Path, environ: Mapping[str, Any]) -> Response:
    """A regular file with its Content-Length, sent in 1 MiB pieces, or the one byte range asked
    (api/ranges.py); NotFound when not a regular file."""
    try:
        f = open(path, "rb")  # closed by the WSGI server through the body's close()
    except OSError:
        raise NotFound(f"no file {path.name!r}") from None
    try:
        info = os.fstat(f.fileno())
        if not stat.S_ISREG(info.st_mode):
            raise NotFound(f"no file {path.name!r}")
    except BaseException:
        f.close()
        raise
    answer = ranges.plan(
        info.st_size,
        ranges.make_etag(info.st_size, info.st_mtime_ns, info.st_ino),
        range_header=environ.get("HTTP_RANGE"),
        if_none_match=environ.get("HTTP_IF_NONE_MATCH"),
        if_range=environ.get("HTTP_IF_RANGE"),
    )  # docs/api.md "Files": 200, 206, 304 or 416
    cache = [("Cache-Control", ranges.cache_control(path.name)), ("X-Content-Type-Options", "nosniff")]
    if answer.status in (304, 416):
        f.close()
        if answer.status == 304:
            return Response(304, [*answer.headers, *cache], [])
        message = f"{path.name} has {info.st_size} bytes; the range asked starts past its end"
        error = {"error": {"code": "range_not_satisfiable", "message": message}}
        return json_response(error, 416, answer.headers)
    headers = [("Content-Type", content_type(path.name)), *answer.headers, *cache]
    wrapper = environ.get("wsgi.file_wrapper")
    if answer.status == 206:
        body: Iterable[bytes] = ranges.FileSlice(f, answer.start, answer.length, CHUNK)
    else:
        body = wrapper(f, CHUNK) if wrapper is not None else FileChunks(f)
    return Response(answer.status, headers, body)


# --- the application -----------------------------------------------------------------------------

# (path under /api/v1, {method: handler name}). "{x}" matches one segment, "*" one or more.
ROUTES: tuple[tuple[str, dict[str, str]], ...] = (
    ("health", {"GET": "health"}),
    ("places", {"GET": "list_places", "POST": "create_place"}),
    ("places/{place}", {"GET": "get_place"}),
    ("places/{place}/commits/{commit}", {"PUT": "upload_commit", "DELETE": "remove_commit"}),
    ("commits", {"GET": "list_commits"}),
    ("commits/{commit}", {"GET": "commit_report"}),
    ("commits/{commit}/sparse", {"GET": "commit_sparse"}),
    ("commits/{commit}/files/*", {"GET": "commit_file"}),
    ("diffs", {"GET": "list_diffs", "POST": "create_diff"}),
    ("diffs/{older}/{newer}", {"GET": "diff_report"}),
    ("diffs/{older}/{newer}/files/*", {"GET": "diff_file"}),
    ("diffs/{older}/{newer}/repeat-candidates", {"GET": "repeat_candidates"}),
    ("jobs", {"GET": "list_jobs"}),
    ("jobs/{job_id}", {"GET": "get_job"}),
)


def match_route(pattern: str, segments: Sequence[str]) -> tuple[dict[str, str], list[str]] | None:
    """(named segments, the rest matched by "*") when `segments` fit `pattern`, else None."""
    params: dict[str, str] = {}
    parts = pattern.split("/")
    for i, part in enumerate(parts):
        if part == "*":
            rest = list(segments[i:])
            return (params, rest) if rest else None
        if i >= len(segments):
            return None
        if part.startswith("{"):
            params[part[1:-1]] = segments[i]
        elif part != segments[i]:
            return None
    return (params, []) if len(segments) == len(parts) else None


class App:
    """The WSGI callable. Thread-safe: store writes take the store's lock, the JobQueue its own,
    and the names of uploads in progress sit behind `_lock`."""

    def __init__(
        self,
        root: Path,
        jobs: Any,
        *,
        max_upload_bytes: int = 2 << 30,
        web_dir: Path | None = None,
        check_host: bool = True,
    ):
        self.root = Path(root)
        self.check_host = check_host  # False only behind the hosted site's sign-in (api/site.py)
        self.jobs = jobs
        self.max_upload_bytes = max_upload_bytes
        self.web_dir = Path(web_dir) if web_dir is not None else None
        self._lock = threading.Lock()
        self._uploading: set[str] = set()

    def __call__(self, environ: dict, start_response: StartResponse) -> Iterable[bytes]:
        try:
            response = self.handle(environ)
        except ApiError as exc:
            response = error_response(exc)
        except Exception:
            log_error(environ)
            response = error_response(ApiError("internal error; the server log has the details"))
        start_response(_status_line(response.status), response.headers)
        if str(environ.get("REQUEST_METHOD") or "").upper() == "HEAD":  # GET's headers, no body
            close = getattr(response.body, "close", None)
            if close is not None:
                close()
            return []
        return response.body

    def handle(self, environ: dict) -> Response:
        method = str(environ.get("REQUEST_METHOD") or "GET").upper()
        if self.check_host and not host_allowed(environ):
            raise Forbidden("the Host header must be 127.0.0.1, localhost or [::1]")
        if method in WRITE_METHODS and str(environ.get("HTTP_X_REVENANT") or "").strip() != "1":
            raise Forbidden(f"{method} requests need the header X-Revenant: 1")
        segments = path_segments(environ)
        query = parse_qs(str(environ.get("QUERY_STRING") or ""), keep_blank_values=True)
        req = Request(environ, method, query)
        if segments[:1] != ["api"]:
            return self.web(req, segments)
        if segments[:2] == list(API_PREFIX):
            for pattern, methods in ROUTES:
                matched = match_route(pattern, segments[2:])
                if matched is None:
                    continue
                verb = "GET" if method == "HEAD" and "GET" in methods else method
                if verb not in methods:
                    raise MethodNotAllowed(sorted(methods))
                return getattr(self, methods[verb])(req, *matched)
        raise NotFound(f"no endpoint {'/' + '/'.join(segments)}")

    # --- places ---

    def with_jobs(self, detail: dict) -> dict:
        """place_detail with each commit's latest job (or null) under "job"."""
        commits = [{**c, "job": self.jobs.latest_for(c["name"])} for c in detail.get("commits", [])]
        return {**detail, "commits": commits}

    def health(self, req: Request, p: dict, rest: list) -> Response:
        local = getattr(self.jobs, "local", False)
        return json_response(
            {
                "ok": True,
                "backend": "local" if local else "modal",
                "spend_approved": bool(self.jobs.approved),
                "jobs_left": self.jobs.jobs_left(),
                "max_upload_bytes": self.max_upload_bytes,
                **({"site": site} if (site := getattr(self.jobs, "site_info", None)) is not None else {}),
            }
        )

    def list_places(self, req: Request, p: dict, rest: list) -> Response:
        return json_response({"places": store.list_places(self.root)})

    def create_place(self, req: Request, p: dict, rest: list) -> Response:
        body = json_body(req.environ)
        commits = body.get("commits", [])
        if not isinstance(commits, list):
            raise BadRequest("commits must be a list of commit names")
        detail = store.create_place(self.root, check_name("place", body.get("place")), commits)
        return json_response(self.with_jobs(detail), 201)

    def get_place(self, req: Request, p: dict, rest: list) -> Response:
        return json_response(self.with_jobs(store.read_place(self.root, check_name("place", p["place"]))))

    def remove_commit(self, req: Request, p: dict, rest: list) -> Response:
        place, commit = check_name("place", p["place"]), check_name("commit", p["commit"])
        return json_response(self.with_jobs(store.remove_commit(self.root, place, commit)))

    def upload_commit(self, req: Request, p: dict, rest: list) -> Response:
        """docs/api.md "Upload rules": every refusal comes before the body is read."""
        place = check_name("place", p["place"])
        store.read_place(self.root, place)  # NotFound when the place does not exist
        commit = check_name("commit", p["commit"])
        if "__" in commit:  # outputs/_diffs/<older>__<newer> would be ambiguous (docs/api.md)
            raise BadRequest(f"a new commit name cannot contain '__' (diff folders join two names with it): {commit!r}")
        want_diff = diff_wanted(req.query)
        prior_values = req.query.get("priors", ["none"])
        if len(prior_values) != 1 or prior_values[0] not in PRIOR_MODES:
            raise BadRequest("priors must be none, depth or walls")
        geometry = {"priors": prior_values[0]} if prior_values[0] != "none" else {}
        if (self.root / commit).exists() or (self.root / commit).is_symlink():
            raise Conflict(f"commit name {commit!r} is already used by outputs/{commit}")
        taken = store.place_of(self.root, commit)
        if taken is not None:
            raise Conflict(f"commit {commit!r} already belongs to place {taken!r}")
        with self.reserve(commit):
            self.jobs.check_can_submit()
            length = content_length(req.environ)
            if length is None:
                raise BadRequest("Content-Length is required: send the video's bytes as the body")
            if length == 0:
                raise BadRequest("the body is empty: send the video's bytes")
            if length > self.max_upload_bytes:
                raise TooLarge(f"the video is {length} bytes; the limit is {self.max_upload_bytes}")
            video = store.upload_path(self.root, commit, video_extension(req.environ))
            try:
                with atomic_open(video) as f:  # a short body raises inside: the temp file goes, no video stays
                    copy_exact(req.environ["wsgi.input"], f, length)
            except BaseException:
                with suppress(OSError):
                    video.parent.rmdir()  # only when empty
                raise
            added = False
            try:
                detail = store.add_commit(self.root, place, commit)  # place_detail, commits in manifest order
                added = True
                names = [c["name"] for c in detail["commits"]]
                before = names[: names.index(commit)] if commit in names else []
                previous = before[-1] if before and want_diff else None
                job = self.jobs.submit_commit(commit, video, place=place, then_diff=previous, **geometry)
            except BaseException:
                self.undo_upload(place, commit, video, added=added)
                raise
        return json_response({"commit": store.commit_summary(self.root, commit), "job": job}, 202)

    @contextmanager
    def reserve(self, commit: str) -> Iterator[None]:
        """Hold `commit` for one upload at a time: a second upload of the same name gets 409."""
        with self._lock:
            if commit in self._uploading:
                raise Conflict(f"commit {commit!r} is being uploaded already")
            self._uploading.add(commit)
        try:
            with ExitStack() as stack:
                if getattr(self.jobs, "local", False) and os.name == "posix":
                    try:
                        stack.enter_context(file_lock(self.root / "_locks" / f"commit-{commit}", blocking=False))
                    except BlockingIOError as exc:
                        raise Conflict(f"commit {commit!r} already has a local job") from exc
                if (self.root / commit).exists() or (self.root / commit).is_symlink():
                    raise Conflict(f"commit name {commit!r} is already used by outputs/{commit}")
                yield
        finally:
            with self._lock:
                self._uploading.discard(commit)

    def undo_upload(self, place: str, commit: str, video: Path, *, added: bool) -> None:
        """A refused job (job limit reached meanwhile, say) leaves no commit and no video behind."""
        if added:
            with suppress(Exception):
                store.remove_commit(self.root, place, commit)
        with suppress(OSError):
            video.unlink()
        with suppress(OSError):
            video.parent.rmdir()  # only when empty

    # --- commits and diffs ---

    def list_commits(self, req: Request, p: dict, rest: list) -> Response:
        return json_response({"commits": store.list_commits(self.root)})

    def commit_report(self, req: Request, p: dict, rest: list) -> Response:
        return json_response(store.commit_report(self.root, check_name("commit", p["commit"])))

    def commit_sparse(self, req: Request, p: dict, rest: list) -> Response:
        return json_response(store.commit_sparse(self.root, check_name("commit", p["commit"])))

    def commit_file(self, req: Request, p: dict, rest: list) -> Response:
        commit = check_name("commit", p["commit"])
        return file_response(store.commit_file(self.root, commit, safe_relative(rest)), req.environ)

    def list_diffs(self, req: Request, p: dict, rest: list) -> Response:
        return json_response({"diffs": store.list_diffs(self.root)})

    def backend(self) -> str:
        return "local" if getattr(self.jobs, "local", False) else "modal"

    def create_diff(self, req: Request, p: dict, rest: list) -> Response:
        body = json_body(req.environ)
        older, newer = check_name("older", body.get("older")), check_name("newer", body.get("newer"))
        if older == newer:
            raise BadRequest("a diff needs two different commits")
        repeat = body.get("repeat_before")
        if repeat is not None:
            repeat = check_name("repeat_before", repeat)
            if repeat in (older, newer):
                raise BadRequest("repeat_before must be a third commit, not the older or newer one")
        for name in (older, newer):
            status = store.commit_summary(self.root, name)["status"]
            if status != "completed":
                raise Conflict(f"{name} is not a completed commit (status: {status})")
        if repeat is None:
            self.jobs.check_can_submit()
            return json_response(self.jobs.submit_diff(older, newer), 202)
        try:
            repeat_placement(self.root, older, newer, repeat, self.backend())
        except RepeatRefused as exc:
            raise RepeatIneligible(f"repeat capture {repeat} cannot be used ({exc.code}): {exc.message}") from None
        self.jobs.check_can_submit()
        return json_response(self.jobs.submit_diff(older, newer, repeat=repeat), 202)

    def repeat_candidates(self, req: Request, p: dict, rest: list) -> Response:
        older, newer = check_name("older", p["older"]), check_name("newer", p["newer"])
        try:
            diff_dir(self.root, older, newer)  # refuses the same name twice and names holding "__"
        except ValueError as exc:
            raise BadRequest(str(exc)) from None
        place = req.query.get("place", [None])[-1]
        if place is not None:
            names = store.read_place(self.root, check_name("place", place))["commits"]
            names = [c["name"] for c in names]
        else:
            names = [c["name"] for c in store.list_commits(self.root)]
        backend = self.backend()
        candidates = repeat_candidates(self.root, older, newer, names, backend)
        return json_response({"older": older, "newer": newer, "backend": backend, "candidates": candidates})

    def diff_report(self, req: Request, p: dict, rest: list) -> Response:
        older, newer = check_name("older", p["older"]), check_name("newer", p["newer"])
        return json_response(store.diff_report(self.root, older, newer))

    def diff_file(self, req: Request, p: dict, rest: list) -> Response:
        older, newer = check_name("older", p["older"]), check_name("newer", p["newer"])
        return file_response(store.diff_file(self.root, older, newer, safe_relative(rest)), req.environ)

    # --- jobs ---

    def list_jobs(self, req: Request, p: dict, rest: list) -> Response:
        return json_response({"jobs": self.jobs.list(limit=50)})

    def get_job(self, req: Request, p: dict, rest: list) -> Response:
        job_id = p["job_id"]
        if JOB_ID.fullmatch(job_id) is None:
            raise BadRequest(f"job id must match {JOB_ID.pattern}, got {job_id!r}")
        job = dict(self.jobs.get(job_id))
        job["log_tail"] = self.jobs.log_tail(job_id)
        return json_response(job)

    # --- everything outside /api ---

    def web(self, req: Request, segments: list[str]) -> Response:
        """The web app's files from `web_dir` (index.html for "/" and for a last segment without
        a dot), or `{"api": "/api/v1"}` at "/" when there is no web_dir."""
        if req.method not in ("GET", "HEAD"):
            raise MethodNotAllowed(["GET"])
        if self.web_dir is None:
            if segments:
                raise NotFound(f"no page {'/' + '/'.join(segments)}")
            return json_response({"api": "/" + "/".join(API_PREFIX)})
        rel = safe_relative(segments)
        target = self.web_dir / "index.html" if not segments or "." not in segments[-1] else self.web_dir / rel
        try:
            target = inside(self.web_dir, target)
        except ValueError:
            raise NotFound(f"no page /{rel}") from None
        if not target.is_file():
            raise NotFound(f"no page /{rel}")
        return file_response(target, req.environ)


def log_error(environ: Mapping[str, Any]) -> None:
    """The traceback of the exception being handled, to `wsgi.errors` (stderr as a fallback)."""
    stream = environ.get("wsgi.errors") or sys.stderr
    try:
        stream.write(f"{environ.get('REQUEST_METHOD')} {environ.get('PATH_INFO')}: unexpected error\n")
        traceback.print_exc(file=stream)
        stream.flush()
    except Exception:
        pass


def make_app(
    root: Path,
    jobs: Any,
    *,
    max_upload_bytes: int = 2 << 30,
    web_dir: Path | None = None,
    check_host: bool = True,
) -> App:
    """The WSGI callable serving docs/api.md over `root` (the outputs folder) and the JobQueue `jobs`.
    `check_host=False` is for the hosted site only, which signs every request in first."""
    return App(root, jobs, max_upload_bytes=max_upload_bytes, web_dir=web_dir, check_host=check_host)
