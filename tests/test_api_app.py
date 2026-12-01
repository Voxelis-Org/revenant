"""The API's WSGI app, server and `revenant serve` (docs/api.md).

The app is called directly with hand-built WSGI environs: no socket is ever connected. It runs
on the real `api.store` over `tmp_path`, with Reports written by hand, and a FakeJobs in place
of the JobQueue (one test uses the real JobQueue with a fake launcher). No test starts a child
process, reaches Modal or sets the Spend_Gate variable.
"""

from __future__ import annotations

import io
import json
import os
import signal
from dataclasses import dataclass, field
from pathlib import Path
from shutil import rmtree
from wsgiref.util import FileWrapper, setup_testing_defaults
from wsgiref.validate import validator

import pytest

import api.server
import pipeline.cli as cli
from api import store
from api.app import make_app
from api.common import JobLimit, NotFound, SpendRefused
from api.jobs import JobQueue
from api.server import make_server, serve
from tests.test_repeat import repeat_world

RUN_ID = "20261121-083315-a0a434"
JOB_FIELDS = (
    "id",
    "kind",
    "commit",
    "older",
    "newer",
    "place",
    "state",
    "exit_code",
    "error",
    "note",
    "created_at",
    "started_at",
    "finished_at",
    "args",
    "then_diff",
    "parent",
)
SPEND_HINT = "paid jobs are refused; to accept them: REVENANT_APPROVED_SPEND=1 uv run revenant serve"


# --- helpers -------------------------------------------------------------------------------------


class FakeJobs:
    """The JobQueue interface of docs/api.md, recording every submit."""

    def __init__(self, *, approved: bool = True, max_jobs: int = 5) -> None:
        self.approved = approved
        self.max_jobs = max_jobs
        self.records: dict[str, dict] = {}
        self.logs: dict[str, str] = {}
        self.commit_calls: list[dict] = []
        self.diff_calls: list[tuple[str, str, str | None]] = []

    def jobs_left(self) -> int:
        return max(0, self.max_jobs - len(self.records))

    def check_can_submit(self) -> None:
        if not self.approved:
            raise SpendRefused("spend is not approved")
        if self.jobs_left() <= 0:
            raise JobLimit("the job limit is reached")

    def _add(self, **fields: object) -> dict:
        n = len(self.records)
        job = dict.fromkeys(JOB_FIELDS)
        job.update(fields)
        job.update(id=f"j-20261123-120000-{n:06x}", state="queued", created_at=f"2026-11-23T12:00:{n:02d}Z")
        self.records[job["id"]] = job
        return dict(job)

    def submit_commit(
        self, commit: str, video: Path, *, place: str | None = None, then_diff: str | None = None, priors: str = "none"
    ):
        self.check_can_submit()
        video = Path(video)
        self.commit_calls.append(
            {"commit": commit, "video": video, "place": place, "then_diff": then_diff, "bytes": video.read_bytes()}
        )
        args = ["commit", str(video), "--name", commit]
        if priors != "none":
            args += ["--priors", priors]
        return self._add(kind="commit", commit=commit, place=place, then_diff=then_diff, args=args)

    def submit_diff(self, older: str, newer: str, *, parent: str | None = None, repeat: str | None = None) -> dict:
        self.check_can_submit()
        if repeat is None:
            self.diff_calls.append((older, newer, parent))
        else:
            self.diff_calls.append((older, newer, parent, repeat))
        args = ["diff", older, newer] + (["--repeat-before", repeat] if repeat else [])
        return self._add(kind="diff", older=older, newer=newer, parent=parent, repeat=repeat, args=args)

    def get(self, job_id: str) -> dict:
        if job_id not in self.records:
            raise NotFound(f"no job {job_id!r}")
        return dict(self.records[job_id])

    def list(self, limit: int = 50) -> list[dict]:
        return [dict(j) for j in reversed(self.records.values())][:limit]

    def latest_for(self, commit: str) -> dict | None:
        matches = [
            j
            for j in self.records.values()
            if (j["kind"] == "commit" and j["commit"] == commit) or (j["kind"] == "diff" and j["newer"] == commit)
        ]
        return dict(matches[-1]) if matches else None

    def log_tail(self, job_id: str, max_bytes: int = 8192) -> str:
        self.get(job_id)
        return self.logs.get(job_id, "")[-max_bytes:]


class NoRead:
    """A wsgi.input that fails the test when anything reads it."""

    def read(self, *args: object) -> bytes:
        pytest.fail("the request body was read")

    readline = readlines = read

    def __iter__(self):
        pytest.fail("the request body was read")


@dataclass
class Result:
    status: int
    headers: dict[str, str]
    body: bytes
    environ: dict = field(repr=False)

    def json(self) -> object:
        assert self.headers["Content-Type"] == "application/json"
        return json.loads(self.body)

    def error(self) -> str:
        data = self.json()
        assert set(data) == {"error"} and set(data["error"]) == {"code", "message"}
        assert isinstance(data["error"]["message"], str) and data["error"]["message"]
        return data["error"]["code"]


def call(
    app,
    method: str = "GET",
    path: str = "/",
    *,
    body: bytes | None = None,
    json_body: object = None,
    query: str = "",
    host: str | None = "127.0.0.1:8780",
    revenant: str | None = "1",
    content_type: str | None = None,
    content_length: str | None = None,
    stream: object = None,
    headers: dict[str, str] | None = None,
    file_wrapper: bool = True,
) -> Result:
    if json_body is not None:
        body = json.dumps(json_body).encode()
        content_type = content_type or "application/json"
    environ: dict = {"REQUEST_METHOD": method, "SCRIPT_NAME": "", "PATH_INFO": path, "QUERY_STRING": query}
    if host is not None:
        environ["HTTP_HOST"] = host
    if revenant is not None:
        environ["HTTP_X_REVENANT"] = revenant
    if content_type is not None:
        environ["CONTENT_TYPE"] = content_type
    if content_length is not None:
        environ["CONTENT_LENGTH"] = content_length
    elif body is not None:
        environ["CONTENT_LENGTH"] = str(len(body))
    environ["wsgi.input"] = stream if stream is not None else io.BytesIO(body or b"")
    environ["wsgi.errors"] = io.StringIO()
    if file_wrapper:
        environ["wsgi.file_wrapper"] = FileWrapper
    environ.update(headers or {})
    setup_testing_defaults(environ)
    if host is None:
        del environ["HTTP_HOST"]
    seen: dict = {}

    def start_response(status: str, response_headers: list[tuple[str, str]], exc_info: object = None) -> None:
        seen["status"], seen["headers"] = status, response_headers

    result = app(environ, start_response)
    try:
        data = b"".join(result)
    finally:
        if hasattr(result, "close"):
            result.close()
    names = [k.lower() for k, _ in seen["headers"]]
    assert len(names) == len(set(names)), seen["headers"]
    return Result(int(seen["status"].split()[0]), dict(seen["headers"]), data, environ)


def make_commit(root: Path, name: str, status: str = "completed", *, splat: bytes | None = None) -> Path:
    folder = root / name
    folder.mkdir(parents=True)
    report = {
        "commit_name": name,
        "video_name": f"{name}.mov",
        "video_sha256": "0" * 64,
        "status": status,
        "run_id": RUN_ID,
        "started_at": "2026-11-21T08:33:15Z",
        "finished_at": "2026-11-21T09:01:02Z",
        "cleaned_gaussians": 123456,
        "failure": None,
        "steps": {"frames": {"ran": True, "reused": False, "seconds": 4.5}},
    }
    (folder / "report.json").write_text(json.dumps(report))
    if splat is not None:
        (folder / "splat").mkdir()
        (folder / "splat" / "clean.ply").write_bytes(splat)
    return folder


def make_diff(root: Path, older: str, newer: str, status: str = "diff") -> Path:
    folder = root / "_diffs" / f"{older}__{newer}"
    folder.mkdir(parents=True)
    counts = {"added": 3, "removed": 1, "unfilmed": 2, "same_share": 0.9, "region_counts": {"added": 1}}
    report = {"older": older, "newer": newer, "status": status, "reason": None, "seconds": 12.5, "counts": counts}
    (folder / "report.json").write_text(json.dumps(report))
    return folder


def manifest(root: Path, place: str) -> dict:
    return json.loads((root / "_places" / f"{place}.json").read_text())


def files_under(folder: Path) -> list[str]:
    return sorted(str(p.relative_to(folder)) for p in folder.rglob("*") if p.is_file()) if folder.exists() else []


@pytest.fixture
def root(tmp_path: Path) -> Path:
    out = tmp_path / "outputs"
    out.mkdir()
    return out


@pytest.fixture
def jobs() -> FakeJobs:
    return FakeJobs()


@pytest.fixture
def app(root: Path, jobs: FakeJobs):
    return make_app(root, jobs)


@pytest.fixture
def desk(root: Path) -> str:
    """Place "desk" whose base is the completed commit "a"."""
    make_commit(root, "a")
    store.create_place(root, "desk", ["a"])
    return "desk"


# --- guards and errors ---------------------------------------------------------------------------


@pytest.mark.parametrize("host", ["127.0.0.1", "127.0.0.1:8780", "localhost", "LocalHost:9", "[::1]", "[::1]:8780"])
def test_hosts_naming_this_machine_pass(app, host: str) -> None:
    assert call(app, path="/api/v1/health", host=host).status == 200


@pytest.mark.parametrize(
    "host",
    [
        "evil.example",
        "evil.example:8780",
        "127.0.0.1.evil.example",
        "localhost.evil.example",
        "localhost.",
        "0.0.0.0:8780",
        "192.168.1.5:8780",
        "[::2]:8780",
        "::1",
        "localhost:80:80",
        "localhost:http",
        "",
    ],
)
def test_other_hosts_are_forbidden(app, root: Path, host: str) -> None:
    r = call(app, "POST", "/api/v1/places", host=host, json_body={"place": "desk"})
    assert r.status == 403 and r.error() == "forbidden"
    assert not (root / "_places").exists()
    assert call(app, path="/api/v1/health", host=host).status == 403


def test_without_a_host_header_server_name_decides(app) -> None:
    assert call(app, path="/api/v1/health", host=None, headers={"SERVER_NAME": "localhost"}).status == 200
    r = call(app, path="/api/v1/health", host=None, headers={"SERVER_NAME": "box.example"})
    assert r.status == 403 and r.error() == "forbidden"


@pytest.mark.parametrize("value", [None, "", "0", "yes", "true"])
@pytest.mark.parametrize(
    ("method", "path"),
    [("POST", "/api/v1/places"), ("PUT", "/api/v1/places/desk/commits/b"), ("DELETE", "/api/v1/places/desk/commits/a")],
)
def test_writes_need_the_x_revenant_header(app, root: Path, desk: str, method: str, path: str, value) -> None:
    before = manifest(root, desk)
    r = call(
        app, method, path, revenant=value, json_body={"place": "hall"}, stream=NoRead() if method == "PUT" else None
    )
    assert r.status == 403 and r.error() == "forbidden"
    assert "X-Revenant" in r.json()["error"]["message"]
    assert manifest(root, desk) == before and not (root / "_places" / "hall.json").exists()


def test_reads_need_no_x_revenant_header(app) -> None:
    assert call(app, path="/api/v1/places", revenant=None).status == 200


@pytest.mark.parametrize(
    "path", ["/api/v1/nope", "/api/v1", "/api", "/api/v2/health", "/api/v1/places/desk/extra", "/api/v1//places"]
)
def test_unknown_paths_are_404_json(app, path: str) -> None:
    r = call(app, path=path)
    assert r.status == 404 and r.error() == "not_found"
    assert r.headers["Cache-Control"] == "no-store"
    assert r.headers["X-Content-Type-Options"] == "nosniff"


@pytest.mark.parametrize(
    ("method", "path", "allow"),
    [
        ("DELETE", "/api/v1/places", "GET, POST"),
        ("PUT", "/api/v1/health", "GET"),
        ("GET", "/api/v1/places/desk/commits/a", "DELETE, PUT"),
        ("POST", "/api/v1/jobs", "GET"),
        ("OPTIONS", "/api/v1/diffs", "GET, POST"),
    ],
)
def test_wrong_methods_are_405_with_allow(app, method: str, path: str, allow: str) -> None:
    r = call(app, method, path, stream=NoRead())
    assert r.status == 405 and r.error() == "method_not_allowed"
    assert r.headers["Allow"] == allow
    assert not any(k.lower().startswith("access-control") for k in r.headers)  # no CORS grant, ever


def test_an_unexpected_error_is_500_without_details(app, monkeypatch: pytest.MonkeyPatch) -> None:
    def broken(root: Path) -> list:
        raise RuntimeError("secret detail /Users/someone/outputs")

    monkeypatch.setattr(store, "list_places", broken)
    r = call(app, path="/api/v1/places")
    assert r.status == 500 and r.error() == "internal"
    assert b"secret" not in r.body and b"Traceback" not in r.body and b"RuntimeError" not in r.body
    log = r.environ["wsgi.errors"].getvalue()
    assert "Traceback" in log and "secret detail" in log


def test_health(root: Path) -> None:
    app = make_app(root, FakeJobs(approved=False, max_jobs=3))
    r = call(app, path="/api/v1/health")
    assert r.status == 200
    assert r.json() == {
        "ok": True,
        "backend": "modal",
        "spend_approved": False,
        "jobs_left": 3,
        "max_upload_bytes": 2 << 30,
    }
    assert call(make_app(root, FakeJobs(), max_upload_bytes=10), path="/api/v1/health").json()["max_upload_bytes"] == 10
    assert r.headers["Cache-Control"] == "no-store"
    assert r.headers["X-Content-Type-Options"] == "nosniff"
    assert int(r.headers["Content-Length"]) == len(r.body)
    assert call(make_app(root, FakeJobs(max_jobs=0)), path="/api/v1/health").json()["spend_approved"] is True


def test_answers_follow_the_wsgi_rules(root: Path, jobs: FakeJobs, desk: str, monkeypatch: pytest.MonkeyPatch) -> None:
    make_commit(root, "b", splat=b"ply bytes")
    checked = validator(make_app(root, jobs))  # wsgiref's PEP 3333 checker: raises on any slip
    assert call(checked, path="/api/v1/health").status == 200
    assert call(checked, path="/api/v1/places/desk").status == 200
    assert call(checked, path="/api/v1/nope").status == 404
    assert call(checked, "DELETE", "/api/v1/health").status == 405
    assert call(checked, path="/").status == 200
    for file_wrapper in (True, False):
        r = call(checked, path="/api/v1/commits/b/files/splat/clean.ply", file_wrapper=file_wrapper)
        assert r.body == b"ply bytes"
    r = call(checked, "PUT", "/api/v1/places/desk/commits/c", body=b"video", content_type="video/webm")
    assert r.status == 202
    monkeypatch.setattr(store, "list_commits", lambda root: 1 / 0)
    assert call(checked, path="/api/v1/commits").status == 500


# --- places --------------------------------------------------------------------------------------


def test_create_list_and_read_places(app, root: Path, jobs: FakeJobs) -> None:
    make_commit(root, "a")
    make_commit(root, "b", splat=b"ply")
    make_diff(root, "a", "b")
    r = call(app, "POST", "/api/v1/places", json_body={"place": "desk", "commits": ["a", "b"]})
    assert r.status == 201
    detail = r.json()
    assert (detail["place"], detail["base"]) == ("desk", "a")
    assert [c["name"] for c in detail["commits"]] == ["a", "b"]
    assert all(c["job"] is None and c["place"] == "desk" for c in detail["commits"])
    assert manifest(root, "desk")["commits"] == ["a", "b"]

    assert call(app, "POST", "/api/v1/places", json_body={"place": "hall"}).status == 201
    places = call(app, path="/api/v1/places").json()["places"]
    assert [(p["place"], p["base"], p["commits"]) for p in places] == [("desk", "a", ["a", "b"]), ("hall", None, [])]

    job = jobs.submit_diff("a", "b")
    detail = call(app, path="/api/v1/places/desk").json()
    by_name = {c["name"]: c for c in detail["commits"]}
    assert by_name["a"]["job"] is None
    assert by_name["b"]["job"] == job
    assert by_name["b"]["has_splat"] is True and by_name["b"]["run_id"] == RUN_ID
    assert [(d["older"], d["newer"], d["status"]) for d in detail["diffs"]] == [("a", "b", "diff")]


@pytest.mark.parametrize(
    ("body", "status"),
    [
        (b"{not json", 400),
        (b"[1, 2]", 400),
        (b'"desk"', 400),
        (b"\xff\xfe", 400),
        (b"[" * 5000 + b"]" * 5000, 400),
        (json.dumps({"place": "Desk!"}).encode(), 400),
        (json.dumps({"place": "desk", "commits": "a"}).encode(), 400),
        (json.dumps({"commits": []}).encode(), 400),
        (json.dumps({"place": "desk", "commits": ["pending1"]}).encode(), 400),
    ],
)
def test_create_place_refuses_bad_bodies(app, root: Path, body: bytes, status: int) -> None:
    make_commit(root, "pending1", status="failed")
    r = call(app, "POST", "/api/v1/places", body=body)
    assert r.status == status and r.error() == "bad_request"
    assert not (root / "_places").exists()


def test_json_bodies_need_a_length_and_at_most_64_kib(app, root: Path) -> None:
    r = call(app, "POST", "/api/v1/places", body=b'{"place": "desk"}', content_length="")
    assert r.status == 400 and r.error() == "bad_request"
    big = json.dumps({"place": "desk", "pad": "x" * (64 << 10)}).encode()
    r = call(app, "POST", "/api/v1/places", body=big, stream=NoRead())
    assert r.status == 400 and r.error() == "bad_request"
    r = call(app, "POST", "/api/v1/places", body=b'{"place": "desk"}', content_length="99")  # body ends early
    assert r.status == 400 and r.error() == "bad_request"
    assert not (root / "_places").exists()


def test_an_existing_place_is_a_conflict(app, desk: str) -> None:
    r = call(app, "POST", "/api/v1/places", json_body={"place": desk})
    assert r.status == 409 and r.error() == "conflict"


def test_reading_an_unknown_or_badly_named_place(app) -> None:
    assert call(app, path="/api/v1/places/nowhere").error() == "not_found"
    assert call(app, path="/api/v1/places/No%20Where").error() == "bad_request"


def test_delete_takes_the_commit_out_of_the_manifest_only(app, root: Path, desk: str) -> None:
    make_commit(root, "b")
    store.add_commit(root, desk, "c")
    r = call(app, "DELETE", "/api/v1/places/desk/commits/c")
    assert r.status == 200
    assert [c["name"] for c in r.json()["commits"]] == ["a"]
    assert manifest(root, desk)["commits"] == ["a"]
    assert (root / "a" / "report.json").is_file()
    assert call(app, "DELETE", "/api/v1/places/desk/commits/b").error() == "not_found"
    assert call(app, "DELETE", "/api/v1/places/nowhere/commits/a").error() == "not_found"


# --- uploads -------------------------------------------------------------------------------------


def test_upload_streams_the_video_and_queues_a_commit_job(app, root: Path, jobs: FakeJobs, desk: str) -> None:
    video = os.urandom((5 << 20) // 2)  # 2.5 MiB: three 1 MiB reads
    r = call(app, "PUT", "/api/v1/places/desk/commits/b", body=video, content_type="video/quicktime")
    assert r.status == 202, r.body
    target = root / "_uploads" / "b" / "video.mov"
    assert target.read_bytes() == video
    assert files_under(root / "_uploads") == ["b/video.mov"]  # no temp file left
    assert manifest(root, desk)["commits"] == ["a", "b"]
    assert len(jobs.commit_calls) == 1
    submitted = jobs.commit_calls[0]
    assert (submitted["commit"], submitted["video"], submitted["place"]) == ("b", target, "desk")
    assert submitted["then_diff"] == "a"  # the place's previous commit
    assert submitted["bytes"] == video  # the file was complete when the job was queued
    data = r.json()
    assert data["job"] == jobs.records[data["job"]["id"]]
    assert data["commit"]["name"] == "b" and data["commit"]["place"] == "desk"
    assert data["commit"]["status"] == "pending"

    r = call(app, "PUT", "/api/v1/places/desk/commits/c", body=b"third", content_type="video/mp4")
    assert r.status == 202
    assert jobs.commit_calls[1]["then_diff"] == "b"
    assert manifest(root, desk)["commits"] == ["a", "b", "c"]
    by_name = {c["name"]: c for c in call(app, path="/api/v1/places/desk").json()["commits"]}
    assert by_name["c"]["job"]["kind"] == "commit" and by_name["c"]["status"] == "pending"


def test_the_base_commit_and_diff_0_have_no_follow_up(app, root: Path, jobs: FakeJobs) -> None:
    store.create_place(root, "hall")
    assert call(app, "PUT", "/api/v1/places/hall/commits/first", body=b"v1").status == 202
    assert call(app, "PUT", "/api/v1/places/hall/commits/second", body=b"v2", query="diff=0").status == 202
    assert call(app, "PUT", "/api/v1/places/hall/commits/third", body=b"v3", query="diff=1").status == 202
    assert [c["then_diff"] for c in jobs.commit_calls] == [None, None, "second"]
    assert manifest(root, "hall")["commits"] == ["first", "second", "third"]


def test_upload_accepts_wall_refinement_and_refuses_invalid_modes_before_reading(app, root: Path, desk: str) -> None:
    path = "/api/v1/places/desk/commits/b"
    bad = call(app, "PUT", path, query="priors=walls&priors=depth", stream=NoRead(), content_length="1")
    assert bad.status == 400
    assert not (root / "_uploads" / "b").exists()
    good = call(app, "PUT", path, query="priors=walls", body=b"video")
    assert good.status == 202
    assert good.json()["job"]["args"][-2:] == ["--priors", "walls"]


@pytest.mark.parametrize(
    ("content_type", "filename", "ext"),
    [
        ("video/mp4", None, ".mp4"),
        ("video/quicktime; codecs=hvc1", "x.webm", ".mov"),
        ("VIDEO/X-M4V", None, ".m4v"),
        ("video/webm", None, ".webm"),
        ("video/x-matroska", None, ".mkv"),
        ("application/octet-stream", "IMG_0001.MOV", ".mov"),
        (None, "holiday.clip.mkv", ".mkv"),
        ("application/octet-stream", "notes.txt", ".mp4"),
        (None, "../../etc/passwd", ".mp4"),
        (None, "video.mov/../x", ".mp4"),
        (None, None, ".mp4"),
    ],
)
def test_upload_extension(app, root: Path, desk: str, content_type, filename, ext: str) -> None:
    headers = {"HTTP_X_FILENAME": filename} if filename is not None else None
    r = call(app, "PUT", "/api/v1/places/desk/commits/b", body=b"v", content_type=content_type, headers=headers)
    assert r.status == 202
    assert files_under(root / "_uploads") == [f"b/video{ext}"]


def _refusal_cases():
    # (id, path, setup(root, app, jobs) -> app or None, call kwargs, status, code)
    return [
        ("unknown place", "/api/v1/places/nowhere/commits/b", None, {}, 404, "not_found"),
        ("bad place name", "/api/v1/places/Desk/commits/b", None, {}, 400, "bad_request"),
        ("bad commit name", "/api/v1/places/desk/commits/B!", None, {}, 400, "bad_request"),
        ("double underscore", "/api/v1/places/desk/commits/b__c", None, {}, 400, "bad_request"),
        ("place before name", "/api/v1/places/nowhere/commits/B!", None, {}, 404, "not_found"),
        ("bad diff flag", "/api/v1/places/desk/commits/b", None, {"query": "diff=no"}, 400, "bad_request"),
        ("name in this place", "/api/v1/places/desk/commits/a", None, {}, 409, "conflict"),
        ("name in another place", "/api/v1/places/desk/commits/h1", "hall", {}, 409, "conflict"),
        ("name has a folder", "/api/v1/places/desk/commits/b", "folder", {}, 409, "conflict"),
        ("name before spend", "/api/v1/places/desk/commits/a", "no_spend", {}, 409, "conflict"),
        ("spend refused", "/api/v1/places/desk/commits/b", "no_spend", {}, 403, "spend_not_approved"),
        ("spend before length", "/api/v1/places/desk/commits/b", "no_spend", {"length": None}, 403, None),
        ("job limit", "/api/v1/places/desk/commits/b", "limit", {}, 429, "job_limit"),
        ("job limit before size", "/api/v1/places/desk/commits/b", "limit", {"length": "11"}, 429, "job_limit"),
        ("no content length", "/api/v1/places/desk/commits/b", None, {"length": None}, 400, "bad_request"),
        ("empty content length", "/api/v1/places/desk/commits/b", None, {"length": ""}, 400, "bad_request"),
        ("bad content length", "/api/v1/places/desk/commits/b", None, {"length": "12abc"}, 400, "bad_request"),
        ("negative length", "/api/v1/places/desk/commits/b", None, {"length": "-5"}, 400, "bad_request"),
        ("zero length", "/api/v1/places/desk/commits/b", None, {"length": "0"}, 400, "bad_request"),
        ("over the limit", "/api/v1/places/desk/commits/b", None, {"length": "11"}, 413, "too_large"),
        ("huge length", "/api/v1/places/desk/commits/b", None, {"length": "9" * 5000}, 413, "too_large"),
        ("upload in progress", "/api/v1/places/desk/commits/b", "busy", {}, 409, "conflict"),
    ]


@pytest.mark.parametrize(
    ("path", "setup", "kwargs", "status", "code"),
    [case[1:] for case in _refusal_cases()],
    ids=[case[0] for case in _refusal_cases()],
)
def test_upload_refusals_come_before_the_body_is_read(
    root: Path, desk: str, path: str, setup: str | None, kwargs: dict, status: int, code: str | None
) -> None:
    jobs = FakeJobs(approved=setup != "no_spend", max_jobs=0 if setup == "limit" else 5)
    app = make_app(root, jobs, max_upload_bytes=10)
    if setup == "hall":
        make_commit(root, "h1")
        store.create_place(root, "hall", ["h1"])
    if setup == "folder":
        (root / "b").mkdir()
    before = {p: manifest(root, p) for p in ("desk", "hall") if (root / "_places" / f"{p}.json").exists()}
    length = kwargs.get("length", "10")
    environ_extra = {"query": kwargs.get("query", "")}
    if setup == "busy":
        with app.reserve("b"):
            r = call(app, "PUT", path, stream=NoRead(), content_length=length, **environ_extra)
        assert app._uploading == set()
    else:
        r = call(app, "PUT", path, stream=NoRead(), content_length=length, **environ_extra)
    assert r.status == status
    if code is not None:
        assert r.error() == code
    assert not (root / "_uploads").exists()
    assert jobs.commit_calls == [] and jobs.records == {}
    assert {p: manifest(root, p) for p in before} == before


def test_a_short_body_leaves_no_file_and_no_commit(app, root: Path, jobs: FakeJobs, desk: str) -> None:
    r = call(app, "PUT", "/api/v1/places/desk/commits/b", body=b"x" * 40, content_length="100")
    assert r.status == 400 and r.error() == "bad_request"
    assert "40 of 100" in r.json()["error"]["message"]
    assert files_under(root / "_uploads") == [] and not (root / "_uploads" / "b").exists()
    assert manifest(root, desk)["commits"] == ["a"]
    assert jobs.commit_calls == []
    assert call(app, "PUT", "/api/v1/places/desk/commits/b", body=b"again").status == 202  # the name is free


def test_a_broken_connection_leaves_no_file(app, root: Path, desk: str) -> None:
    class Broken(io.RawIOBase):
        def __init__(self) -> None:
            self.calls = 0

        def read(self, size: int = -1) -> bytes:
            self.calls += 1
            if self.calls > 1:
                raise ConnectionResetError("peer went away")
            return b"x" * min(size, 1 << 20)

    r = call(app, "PUT", "/api/v1/places/desk/commits/b", stream=Broken(), content_length=str(3 << 20))
    assert r.status == 400 and r.error() == "bad_request"
    assert files_under(root / "_uploads") == []
    assert manifest(root, desk)["commits"] == ["a"]


def test_a_job_refused_after_the_upload_is_rolled_back(root: Path, desk: str) -> None:
    class RacedJobs(FakeJobs):  # the limit was reached by another request while this one uploaded
        def submit_commit(self, *args: object, **kwargs: object) -> dict:
            raise JobLimit("the job limit is reached")

    app = make_app(root, RacedJobs())
    r = call(app, "PUT", "/api/v1/places/desk/commits/b", body=b"video")
    assert r.status == 429 and r.error() == "job_limit"
    assert manifest(root, desk)["commits"] == ["a"]
    assert not (root / "_uploads").exists() or files_under(root / "_uploads") == []
    assert store.place_of(root, "b") is None


# --- commits, diffs and jobs ---------------------------------------------------------------------


def test_commits_list_and_report(app, root: Path, desk: str) -> None:
    make_commit(root, "b", status="failed")
    store.add_commit(root, desk, "c")  # uploaded, no report yet
    commits = call(app, path="/api/v1/commits").json()["commits"]
    assert [(c["name"], c["status"], c["place"]) for c in commits] == [
        ("a", "completed", "desk"),
        ("b", "failed", None),
        ("c", "pending", "desk"),
    ]
    report = call(app, path="/api/v1/commits/a").json()
    assert report["run_id"] == RUN_ID and report["steps"]["frames"]["seconds"] == 4.5
    assert "loss_log" in report and "dropped_names" in report
    assert call(app, path="/api/v1/commits/zz").error() == "not_found"
    assert call(app, path="/api/v1/commits/a/sparse").error() == "not_found"  # no camera solve here
    assert call(app, path="/api/v1/commits/A").error() == "bad_request"


def test_post_diffs_queues_a_diff_of_two_completed_commits(app, root: Path, jobs: FakeJobs) -> None:
    make_commit(root, "a")
    make_commit(root, "b")
    make_commit(root, "c", status="failed")
    r = call(app, "POST", "/api/v1/diffs", json_body={"older": "a", "newer": "b"})
    assert r.status == 202
    assert r.json()["kind"] == "diff" and (r.json()["older"], r.json()["newer"]) == ("a", "b")
    assert jobs.diff_calls == [("a", "b", None)]
    for older, newer in (("a", "c"), ("a", "zz")):
        r = call(app, "POST", "/api/v1/diffs", json_body={"older": older, "newer": newer})
        assert r.status == 409 and r.error() == "conflict"
        assert "not a completed commit" in r.json()["error"]["message"]
    for body in (
        {"older": "a", "newer": "a"},
        {"older": "a"},
        {"older": "a", "newer": "B"},
        {"older": 1, "newer": "b"},
    ):
        assert call(app, "POST", "/api/v1/diffs", json_body=body).error() == "bad_request"
    assert jobs.diff_calls == [("a", "b", None)]


def test_post_diffs_respects_spend_and_the_limit(root: Path) -> None:
    make_commit(root, "a")
    make_commit(root, "b")
    for jobs, code in ((FakeJobs(approved=False), "spend_not_approved"), (FakeJobs(max_jobs=0), "job_limit")):
        r = call(make_app(root, jobs), "POST", "/api/v1/diffs", json_body={"older": "a", "newer": "b"})
        assert r.error() == code and jobs.diff_calls == []


def test_diffs_list_and_report(app, root: Path) -> None:
    make_diff(root, "a", "b")
    (root / "_diffs" / "a__b" / "diff.ply").write_bytes(b"ply")
    diffs = call(app, path="/api/v1/diffs").json()["diffs"]
    assert diffs == [
        {
            "older": "a",
            "newer": "b",
            "status": "diff",
            "reason": None,
            "seconds": 12.5,
            "has_ply": True,
            "counts": {"added": 3, "removed": 1, "unfilmed": 2, "same_share": 0.9, "region_counts": {"added": 1}},
            "repeat_before": None,
        }
    ]
    assert call(app, path="/api/v1/diffs/a/b").json()["counts"]["added"] == 3
    assert call(app, path="/api/v1/diffs/b/a").error() == "not_found"
    assert call(app, path="/api/v1/diffs/a/a").error() == "bad_request"


def test_jobs_list_and_get_with_log_tail(app, jobs: FakeJobs) -> None:
    first = jobs.submit_diff("a", "b")
    second = jobs.submit_diff("b", "c")
    jobs.logs[first["id"]] = "line one\nline two\n"
    assert call(app, path="/api/v1/jobs").json() == {"jobs": [second, first]}
    r = call(app, path=f"/api/v1/jobs/{first['id']}")
    assert r.json() == {**first, "log_tail": "line one\nline two\n"}
    assert call(app, path=f"/api/v1/jobs/{second['id']}").json()["log_tail"] == ""
    assert call(app, path="/api/v1/jobs/j-20261123-120000-ffffff").error() == "not_found"
    assert call(app, path="/api/v1/jobs/nope").error() == "bad_request"


# --- files ---------------------------------------------------------------------------------------


@pytest.mark.parametrize("file_wrapper", [True, False])
def test_commit_files_are_streamed(app, root: Path, file_wrapper: bool) -> None:
    ply = os.urandom((3 << 20) // 2)
    folder = make_commit(root, "a", splat=ply)
    (folder / "scene" / "images").mkdir(parents=True)
    (folder / "scene" / "images" / "f_0001.jpg").write_bytes(b"\xff\xd8jpeg")
    (folder / "reports").mkdir()
    (folder / "reports" / "train.json").write_text('{"seconds": 1}')
    r = call(app, path="/api/v1/commits/a/files/splat/clean.ply", file_wrapper=file_wrapper)
    assert r.status == 200 and r.body == ply
    assert r.headers["Content-Length"] == str(len(ply))
    assert r.headers["Content-Type"] == "application/octet-stream"
    assert r.headers["Cache-Control"] == "no-cache"  # kept, revalidated by ETag (docs/api.md "Files")
    assert r.headers["Accept-Ranges"] == "bytes" and r.headers["ETag"].startswith('"')
    r = call(app, path="/api/v1/commits/a/files/scene/images/f_0001.jpg", file_wrapper=file_wrapper)
    assert (r.status, r.headers["Content-Type"], r.body) == (200, "image/jpeg", b"\xff\xd8jpeg")
    r = call(app, path="/api/v1/commits/a/files/reports/train.json")
    assert (r.headers["Content-Type"], r.body) == ("application/json", b'{"seconds": 1}')
    assert r.headers["Cache-Control"] == "no-store"  # reports change while a job runs
    r = call(app, path="/api/v1/commits/a/files/scene/images/f%5f0001.jpg")  # percent-decoded
    assert r.status == 200


@pytest.mark.parametrize(
    ("rel", "status"),
    [
        ("report.json", 404),  # not on the allow-list
        ("splat/trained.ply", 404),
        ("scene/images/missing.jpg", 404),
        ("../a/report.json", 400),
        ("splat/../report.json", 400),
        ("%2e%2e/report.json", 400),
        ("splat/%2E/clean.ply", 400),
        ("splat%2fclean.ply", 400),
        ("splat%5cclean.ply", 400),
        ("splat//clean.ply", 400),
        ("splat/clean.ply%00", 400),
        ("splat/%ff", 400),
    ],
)
def test_commit_files_outside_the_allow_list(app, root: Path, rel: str, status: int) -> None:
    make_commit(root, "a", splat=b"ply")
    r = call(app, path=f"/api/v1/commits/a/files/{rel}")
    assert r.status == status, r.body
    assert r.error() == ("not_found" if status == 404 else "bad_request")


def test_a_symlink_out_of_the_commit_folder_is_refused(app, root: Path, tmp_path: Path) -> None:
    folder = make_commit(root, "a")
    secret = tmp_path / "secret.ply"
    secret.write_bytes(b"secret")
    (folder / "splat").mkdir()
    (folder / "splat" / "clean.ply").symlink_to(secret)
    r = call(app, path="/api/v1/commits/a/files/splat/clean.ply")
    assert r.status == 403 and r.error() == "forbidden"


def test_diff_files(app, root: Path) -> None:
    folder = make_diff(root, "a", "b")
    (folder / "diff.ply").write_bytes(b"diffply")
    (folder / "views").mkdir()
    (folder / "views" / "3.png").write_bytes(b"\x89PNG")
    (folder / "registration.json").write_text("{}")
    r = call(app, path="/api/v1/diffs/a/b/files/diff.ply")
    assert (r.status, r.body, r.headers["Content-Type"]) == (200, b"diffply", "application/octet-stream")
    assert r.headers["Content-Length"] == "7" and r.headers["Cache-Control"] == "no-cache"
    r = call(app, path="/api/v1/diffs/a/b/files/views/3.png")
    assert (r.status, r.headers["Content-Type"]) == (200, "image/png")
    assert call(app, path="/api/v1/diffs/a/b/files/registration.json").error() == "not_found"
    assert call(app, path="/api/v1/diffs/a/b/files/older_shown.ply").error() == "not_found"
    assert call(app, path="/api/v1/diffs/a/b/files/views/..").error() == "bad_request"


# --- ranges, ETags and HEAD (api/ranges.py, docs/api.md "Files") ---------------------------------

SPLAT_PATH = "/api/v1/commits/a/files/splat/clean.ply"


@pytest.fixture
def splat(root: Path) -> bytes:
    data = os.urandom((5 << 20) // 2)  # 2.5 MiB: a range spans several 1 MiB pieces
    make_commit(root, "a", splat=data)
    return data


@pytest.mark.parametrize("file_wrapper", [True, False])
@pytest.mark.parametrize(
    ("header", "start", "end"),
    [("bytes=0-99", 0, 99), ("bytes=1048570-2097160", 1048570, 2097160), ("bytes=2000000-", 2000000, None)],
)
def test_a_range_is_206_with_only_those_bytes(
    app, splat: bytes, file_wrapper: bool, header: str, start: int, end: int | None
) -> None:
    end = len(splat) - 1 if end is None else end
    r = call(app, path=SPLAT_PATH, headers={"HTTP_RANGE": header}, file_wrapper=file_wrapper)
    assert r.status == 206 and r.body == splat[start : end + 1]
    assert r.headers["Content-Range"] == f"bytes {start}-{end}/{len(splat)}"
    assert r.headers["Content-Length"] == str(end - start + 1)
    assert r.headers["Content-Type"] == "application/octet-stream"
    assert r.headers["Accept-Ranges"] == "bytes" and r.headers["Cache-Control"] == "no-cache"


def test_a_suffix_range_and_a_clamped_end(app, splat: bytes) -> None:
    r = call(app, path=SPLAT_PATH, headers={"HTTP_RANGE": "bytes=-10"})
    assert r.status == 206 and r.body == splat[-10:]
    r = call(app, path=SPLAT_PATH, headers={"HTTP_RANGE": f"bytes=100-{len(splat) * 3}"})
    assert r.status == 206 and r.body == splat[100:]
    assert r.headers["Content-Range"] == f"bytes 100-{len(splat) - 1}/{len(splat)}"


@pytest.mark.parametrize("header", ["bytes=0-1,5-9", "bytes=9-1", "lines=1-2", "bytes=x-"])
def test_malformed_or_multiple_ranges_send_the_whole_file(app, splat: bytes, header: str) -> None:
    r = call(app, path=SPLAT_PATH, headers={"HTTP_RANGE": header})
    assert r.status == 200 and r.body == splat and "Content-Range" not in r.headers


@pytest.mark.parametrize("header", ["bytes=999999999-", "bytes=-0"])
def test_an_unsatisfiable_range_is_416(app, splat: bytes, header: str) -> None:
    r = call(app, path=SPLAT_PATH, headers={"HTTP_RANGE": header})
    assert r.status == 416 and r.error() == "range_not_satisfiable"
    assert r.headers["Content-Range"] == f"bytes */{len(splat)}"
    assert int(r.headers["Content-Length"]) == len(r.body)


def test_if_none_match_gives_304_without_a_body(app, root: Path, splat: bytes) -> None:
    first = call(app, path=SPLAT_PATH)
    tag = first.headers["ETag"]
    assert call(app, path=SPLAT_PATH).headers["ETag"] == tag  # stable while the file is
    for header in (tag, f"W/{tag}", f'"other", {tag}', "*"):
        r = call(app, path=SPLAT_PATH, headers={"HTTP_IF_NONE_MATCH": header, "HTTP_RANGE": "bytes=0-1"})
        assert (r.status, r.body) == (304, b""), header
        assert r.headers["ETag"] == tag and r.headers["Cache-Control"] == "no-cache"
        assert "Content-Type" not in r.headers and "Content-Range" not in r.headers
    r = call(app, path=SPLAT_PATH, headers={"HTTP_IF_NONE_MATCH": '"other"'})
    assert r.status == 200 and r.body == splat
    # a new commit build replaces the file atomically: a new ETag, so the old one no longer matches
    replaced = root / "a" / "splat" / "clean.ply.tmp"
    replaced.write_bytes(b"new splat")
    os.replace(replaced, root / "a" / "splat" / "clean.ply")
    r = call(app, path=SPLAT_PATH, headers={"HTTP_IF_NONE_MATCH": tag})
    assert r.status == 200 and r.body == b"new splat" and r.headers["ETag"] != tag


def test_if_range_resumes_only_the_same_file(app, splat: bytes) -> None:
    tag = call(app, path=SPLAT_PATH).headers["ETag"]
    r = call(app, path=SPLAT_PATH, headers={"HTTP_RANGE": "bytes=10-", "HTTP_IF_RANGE": tag})
    assert r.status == 206 and r.body == splat[10:]
    for stale in ('"stale"', f"W/{tag}", "Sat, 29 Nov 2026 10:00:00 GMT"):
        r = call(app, path=SPLAT_PATH, headers={"HTTP_RANGE": "bytes=10-", "HTTP_IF_RANGE": stale})
        assert r.status == 200 and r.body == splat and "Content-Range" not in r.headers, stale


def test_head_gives_the_get_headers_without_a_body(app, root: Path, splat: bytes) -> None:
    get = call(app, path=SPLAT_PATH)
    head = call(app, "HEAD", SPLAT_PATH, revenant=None)
    assert (head.status, head.body) == (200, b"") and head.headers == get.headers
    r = call(app, "HEAD", SPLAT_PATH, revenant=None, headers={"HTTP_RANGE": "bytes=0-9"})
    assert (r.status, r.body, r.headers["Content-Length"]) == (206, b"", "10")
    r = call(app, "HEAD", SPLAT_PATH, revenant=None, headers={"HTTP_IF_NONE_MATCH": get.headers["ETag"]})
    assert (r.status, r.body) == (304, b"")
    r = call(app, "HEAD", "/api/v1/health", revenant=None)
    assert r.status == 200 and r.body == b"" and int(r.headers["Content-Length"]) > 0
    r = call(app, "HEAD", "/api/v1/commits/a/files/splat/missing.ply", revenant=None)
    assert (r.status, r.body) == (404, b"")
    r = call(app, "HEAD", SPLAT_PATH, host="evil.example")  # the Host guard still comes first
    assert (r.status, r.body) == (403, b"")
    r = call(app, "HEAD", "/api/v1/places/desk/commits/a", stream=NoRead())  # a path without GET
    assert (r.status, r.headers["Allow"], r.body) == (405, "DELETE, PUT", b"")


def test_ranges_keep_the_path_guards(app, root: Path, tmp_path: Path) -> None:
    folder = make_commit(root, "a")
    secret = tmp_path / "secret.ply"
    secret.write_bytes(b"secret")
    (folder / "splat").mkdir()
    (folder / "splat" / "clean.ply").symlink_to(secret)
    r = call(app, path=SPLAT_PATH, headers={"HTTP_RANGE": "bytes=0-1"})
    assert r.status == 403 and r.error() == "forbidden"
    r = call(app, path="/api/v1/commits/a/files/splat/../report.json", headers={"HTTP_RANGE": "bytes=0-1"})
    assert r.status == 400


def test_ranges_follow_the_wsgi_rules(root: Path, jobs: FakeJobs, splat: bytes) -> None:
    checked = validator(make_app(root, jobs))
    tag = call(checked, path=SPLAT_PATH).headers["ETag"]
    for headers, status in (
        ({"HTTP_RANGE": "bytes=5-9"}, 206),
        ({"HTTP_RANGE": "bytes=99999999-"}, 416),
        ({"HTTP_IF_NONE_MATCH": tag}, 304),
    ):
        for method in ("GET", "HEAD"):
            assert call(checked, method, SPLAT_PATH, headers=headers).status == status


def test_web_files_get_etags_and_ranges(root: Path, jobs: FakeJobs, tmp_path: Path) -> None:
    web = tmp_path / "web"
    web.mkdir()
    (web / "index.html").write_text("<!doctype html><title>Revenant</title>")
    app = make_app(root, jobs, web_dir=web)
    r = call(app, path="/places/desk")
    assert r.status == 200 and r.headers["Cache-Control"] == "no-cache"
    assert call(app, path="/", headers={"HTTP_IF_NONE_MATCH": r.headers["ETag"]}).status == 304
    r = call(app, path="/", headers={"HTTP_RANGE": "bytes=0-8"})
    assert (r.status, r.body) == (206, b"<!doctype")
    assert call(app, "HEAD", "/", revenant=None).body == b""


# --- the web app ---------------------------------------------------------------------------------


def test_web_dir_serves_its_files_with_an_index_fallback(root: Path, jobs: FakeJobs, tmp_path: Path) -> None:
    web = tmp_path / "web"
    (web / "assets").mkdir(parents=True)
    (web / "index.html").write_text("<!doctype html><title>Revenant</title>")
    (web / "assets" / "app.js").write_text("console.log(1)")
    (tmp_path / "secret.txt").write_text("secret")
    (web / "leak.txt").symlink_to(tmp_path / "secret.txt")
    app = make_app(root, jobs, web_dir=web)
    for path in ("/", "/places/desk", "/places/desk/", "/commits/a"):
        r = call(app, path=path)
        assert r.status == 200 and r.body.startswith(b"<!doctype html>"), path
        assert r.headers["Content-Type"] == "text/html; charset=utf-8"
    r = call(app, path="/assets/app.js")
    assert r.status == 200 and r.body == b"console.log(1)"
    assert r.headers["Content-Type"].endswith("javascript; charset=utf-8")
    assert call(app, path="/assets/missing.js").error() == "not_found"
    assert call(app, path="/leak.txt").error() == "not_found"  # a symlink out of web_dir
    assert call(app, path="/../secret.txt").error() == "bad_request"
    assert call(app, path="/assets/%2e%2e/%2e%2e/secret.txt").error() == "bad_request"
    r = call(app, "POST", "/", json_body={})
    assert r.status == 405 and r.headers["Allow"] == "GET"
    assert call(app, path="/api/v1/health").json()["ok"] is True  # the API still answers under /api


def test_web_dir_without_index(root: Path, jobs: FakeJobs, tmp_path: Path) -> None:
    (tmp_path / "web").mkdir()
    assert call(make_app(root, jobs, web_dir=tmp_path / "web"), path="/").error() == "not_found"


def test_root_without_web_dir_points_at_the_api(app) -> None:
    r = call(app, path="/")
    assert r.status == 200 and r.json() == {"api": "/api/v1"}
    assert r.headers["Cache-Control"] == "no-store"
    assert call(app, path="/index.html").error() == "not_found"


# --- the real JobQueue ---------------------------------------------------------------------------


class FakeLauncher:
    """Plays `revenant commit` / `revenant diff`: writes the Report or diff report, exits 0."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.calls: list[list[str]] = []

    def launch(self, args, env, log_path: Path, cwd: Path) -> int:
        self.calls.append(list(args))
        assert "REVENANT_APPROVED_SPEND" not in env
        Path(log_path).parent.mkdir(parents=True, exist_ok=True)
        Path(log_path).write_text(f"fake {args[0]} done\n")
        if args[0] == "commit":
            make_commit(self.root, args[3])
        else:
            make_diff(self.root, args[1], args[2])
        return 0


@pytest.mark.parametrize("priors", ["none", "walls"])
def test_upload_with_the_real_job_queue(root: Path, desk: str, priors: str) -> None:
    launcher = FakeLauncher(root)
    ticks = iter(range(1_795_000_000, 1_795_000_100))  # one second per reading: jobs order by created_at
    queue = JobQueue(root, launcher, approved=True, max_jobs=3, env={}, clock=lambda: float(next(ticks)))
    app = make_app(root, queue)
    query = "" if priors == "none" else f"priors={priors}"
    r = call(app, "PUT", "/api/v1/places/desk/commits/b", body=b"video bytes", content_type="video/mp4", query=query)
    assert r.status == 202
    job = r.json()["job"]
    assert (job["kind"], job["state"], job["then_diff"], job["place"]) == ("commit", "queued", "a", "desk")
    extra = [] if priors == "none" else ["--priors", priors]
    assert job["args"] == ["commit", str((root / "_uploads" / "b" / "video.mp4").absolute()), "--name", "b", *extra]
    assert call(app, path="/api/v1/health").json()["jobs_left"] == 2

    assert queue.run_next()["state"] == "succeeded"
    follow_up = queue.run_next()
    assert (follow_up["kind"], follow_up["older"], follow_up["newer"]) == ("diff", "a", "b")
    assert follow_up["parent"] == job["id"] and follow_up["state"] == "succeeded"
    assert launcher.calls == [job["args"], ["diff", "a", "b", "--views", "3"]]

    detail = call(app, path="/api/v1/places/desk").json()
    by_name = {c["name"]: c for c in detail["commits"]}
    assert by_name["b"]["status"] == "completed" and by_name["b"]["job"]["id"] == follow_up["id"]
    assert [(d["older"], d["newer"]) for d in detail["diffs"]] == [("a", "b")]
    r = call(app, path=f"/api/v1/jobs/{job['id']}")
    assert r.json()["state"] == "succeeded" and r.json()["log_tail"] == "fake commit done\n"
    assert [j["id"] for j in call(app, path="/api/v1/jobs").json()["jobs"]][-1] == job["id"]


def test_the_real_job_queue_refuses_without_spend_approval(root: Path, desk: str) -> None:
    queue = JobQueue(root, FakeLauncher(root), approved=False, env={})
    app = make_app(root, queue)
    assert call(app, path="/api/v1/health").json()["spend_approved"] is False
    r = call(app, "PUT", "/api/v1/places/desk/commits/b", stream=NoRead(), content_length="5")
    assert r.status == 403 and r.error() == "spend_not_approved"


def test_local_server_runs_browser_jobs_in_the_project_outputs(
    root: Path, desk: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    class LocalLauncher(FakeLauncher):
        def launch(self, args, env, log_path, cwd) -> int:
            assert env["REVENANT_OUTPUTS"] == str(root)
            assert "--local" in args
            return super().launch(args, env, log_path, cwd)

    launcher = LocalLauncher(root)
    monkeypatch.setattr(api.server, "SubprocessLauncher", lambda: launcher)
    monkeypatch.setattr(JobQueue, "start", lambda _: None)

    def serve_forever(self) -> None:
        app = self.get_app()
        health = call(app, path="/api/v1/health").json()
        assert health["backend"] == "local" and not health["spend_approved"] and health["jobs_left"] is None
        uploaded = call(app, "PUT", "/api/v1/places/desk/commits/b", body=b"video", content_type="video/mp4")
        assert uploaded.status == 202
        commit = app.jobs.run_next()
        followup = app.jobs.run_next()
        assert commit["state"] == followup["state"] == "succeeded"
        assert followup["id"] == commit["followup"]
        assert launcher.calls[-1] == ["diff", "a", "b", "--views", "3", "--local"]
        raise KeyboardInterrupt

    monkeypatch.setattr(api.server.ThreadingWSGIServer, "serve_forever", serve_forever)
    assert serve(root, 0, None, {}, local=True) == 0


# --- revenant serve and the server ---------------------------------------------------------------


def test_cli_serve_calls_api_server_serve(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    calls = []
    monkeypatch.setattr(api.server, "serve", lambda *args: calls.append(args) or 0)
    monkeypatch.setattr(cli, "outputs_root", lambda: tmp_path / "outputs")
    assert cli.main(["serve", "--port", "9001", "--max-jobs", "2"]) == 0
    assert cli.main(["serve"]) == 0
    assert calls == [(tmp_path / "outputs", 9001, 2, os.environ), (tmp_path / "outputs", 8780, 5, os.environ)]


@pytest.mark.parametrize(
    "argv", [["serve", "--port", "70000"], ["serve", "--port", "x"], ["serve", "--max-jobs", "-1"]]
)
def test_cli_serve_refuses_bad_numbers(monkeypatch: pytest.MonkeyPatch, argv: list[str]) -> None:
    monkeypatch.setattr(api.server, "serve", lambda *args: pytest.fail("serve was called"))
    assert cli.main(argv) == 2


def test_make_server_binds_to_localhost_only(app) -> None:
    server = make_server(app, 0)
    try:
        host, port = server.server_address[:2]
        assert host == "127.0.0.1" and port > 0
        assert server.get_app() is app
        assert server.daemon_threads is True
        assert server.base_environ["SERVER_NAME"] == "127.0.0.1"
    finally:
        server.server_close()


def test_serve_wires_the_queue_and_app_and_stops_on_ctrl_c(
    monkeypatch: pytest.MonkeyPatch, root: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(api.server, "WEB_DIR", tmp_path / "no-web")
    seen = {}

    def serve_forever(self, poll_interval: float = 0.5) -> None:
        seen["port"] = self.server_address[1]
        seen["health"] = call(self.get_app(), path="/api/v1/health").json()
        seen["root"] = call(self.get_app(), path="/").json()
        raise KeyboardInterrupt

    monkeypatch.setattr(api.server.ThreadingWSGIServer, "serve_forever", serve_forever)
    assert serve(root, 0, 4, {}) == 0
    assert seen["health"] == {
        "ok": True,
        "backend": "modal",
        "spend_approved": False,
        "jobs_left": 4,
        "max_upload_bytes": 2 << 30,
    }
    assert seen["root"] == {"api": "/api/v1"}
    out = capsys.readouterr().out.splitlines()
    assert out == [f"Revenant API on http://127.0.0.1:{seen['port']}/api/v1 ({SPEND_HINT})"]


@pytest.mark.parametrize("command", ["serve", "gui"])
@pytest.mark.skipif(os.name != "posix", reason="POSIX SIGTERM")
def test_server_cli_handles_sigterm(command: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    interrupted = []
    monkeypatch.setenv("REVENANT_OUTPUTS", str(tmp_path))
    monkeypatch.setattr(api.server, "WEB_DIR", tmp_path / "no-web")
    monkeypatch.setattr(api.server.SubprocessLauncher, "interrupt", lambda self: interrupted.append(True))

    def serve_forever(self) -> None:
        assert callable(signal.getsignal(signal.SIGTERM))
        os.kill(os.getpid(), signal.SIGTERM)
        pytest.fail("the server continued after SIGTERM")

    monkeypatch.setattr(api.server.ThreadingWSGIServer, "serve_forever", serve_forever)
    assert cli.main([command, "--port", "0"]) == 0
    assert interrupted == [True]


def test_serve_prints_the_web_app_address_when_web_exists(
    monkeypatch: pytest.MonkeyPatch, root: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    web = tmp_path / "web"
    web.mkdir()
    (web / "index.html").write_text("<!doctype html><title>Revenant</title>")
    monkeypatch.setattr(api.server, "WEB_DIR", web)
    seen = {}

    def serve_forever(self, poll_interval: float = 0.5) -> None:
        seen["port"] = self.server_address[1]
        seen["page"] = call(self.get_app(), path="/p/desk").body
        raise KeyboardInterrupt

    monkeypatch.setattr(api.server.ThreadingWSGIServer, "serve_forever", serve_forever)
    assert serve(root, 0, 4, {}) == 0
    assert b"<title>Revenant</title>" in seen["page"]
    base = f"http://127.0.0.1:{seen['port']}"
    assert capsys.readouterr().out.splitlines() == [f"Revenant on {base}/ (API: {base}/api/v1; {SPEND_HINT})"]


def test_serve_on_a_busy_port_touches_no_job(root: Path, capsys: pytest.CaptureFixture[str]) -> None:
    record = {key: None for key in JOB_FIELDS}
    record.update(id="j-20261123-120000-abcdef", kind="diff", older="a", newer="b", state="running")
    record.update(created_at="2026-11-23T12:00:00Z", args=["diff", "a", "b"])
    (root / "_jobs").mkdir()
    (root / "_jobs" / f"{record['id']}.json").write_text(json.dumps(record))
    first = make_server(None, 0)
    try:
        port = first.server_address[1]
        assert serve(root, port, 5, {}) == 1
    finally:
        first.server_close()
    assert f"cannot listen on 127.0.0.1:{port}" in capsys.readouterr().err
    assert json.loads((root / "_jobs" / f"{record['id']}.json").read_text())["state"] == "running"


def test_the_sog_viewing_copy_is_served_as_a_zip(app, root: Path) -> None:
    """T19: splat/clean.sog (pipeline/splat_view.py) goes out like the PLY, as application/zip."""
    make_commit(root, "a", splat=b"ply\n")
    (root / "a" / "splat" / "clean.sog").write_bytes(b"PK\x03\x04sog")
    r = call(app, path="/api/v1/commits/a/files/splat/clean.sog")
    assert r.status == 200 and r.body == b"PK\x03\x04sog"
    assert dict(r.headers)["Content-Type"] == "application/zip"
    assert call(app, path="/api/v1/commits/a/files/splat/clean.zip").status == 404


# --- repeat captures (POST /diffs with repeat_before, docs/api.md) -------------------------------


@pytest.mark.parametrize("backend", ["modal", "local"])
def test_post_diffs_with_an_eligible_repeat_queues_it(root: Path, backend: str) -> None:
    repeat_world(root, backend)
    jobs = FakeJobs()
    jobs.local = backend == "local"  # type: ignore[attr-defined]
    r = call(
        make_app(root, jobs), "POST", "/api/v1/diffs", json_body={"older": "a", "newer": "b", "repeat_before": "r"}
    )
    assert r.status == 202 and r.json()["repeat"] == "r"
    assert jobs.diff_calls == [("a", "b", None, "r")]


def test_post_diffs_without_a_repeat_is_unchanged(app, root: Path, jobs: FakeJobs) -> None:
    repeat_world(root)
    for body in ({"older": "a", "newer": "b"}, {"older": "a", "newer": "b", "repeat_before": None}):
        assert call(app, "POST", "/api/v1/diffs", json_body=body).status == 202
    assert jobs.diff_calls == [("a", "b", None), ("a", "b", None)]


@pytest.mark.parametrize(
    ("change", "code"),
    [
        ("missing", "missing"),
        ("unfinished", "not_completed"),
        ("unaligned", "not_aligned"),
        ("stale", "stale_alignment"),
        ("other-backend", "other_backend"),
        ("same-video", "same_capture"),
    ],
)
def test_post_diffs_refuses_an_ineligible_repeat_before_queueing(
    app, root: Path, jobs: FakeJobs, change: str, code: str
) -> None:
    folder = repeat_world(root)
    if change == "missing":
        rmtree(root / "r")
    elif change == "unfinished":
        report = root / "r" / "report.json"
        report.write_text(json.dumps({**json.loads(report.read_text()), "status": "failed"}))
    elif change == "unaligned":
        rmtree(folder)
    elif change == "stale":
        report = root / "a" / "report.json"
        report.write_text(json.dumps({**json.loads(report.read_text()), "run_id": "run-a2"}))
    elif change == "other-backend":
        summary = folder / "report.json"
        summary.write_text(json.dumps({**json.loads(summary.read_text()), "backend": "local"}))
    else:
        report = root / "r" / "report.json"
        report.write_text(json.dumps({**json.loads(report.read_text()), "video_sha256": "a" * 64}))
    if change == "stale":
        plain = call(app, "POST", "/api/v1/diffs", json_body={"older": "a", "newer": "b"})
        assert plain.status == 202  # the pair itself is still fine
        jobs.diff_calls.clear()
    r = call(app, "POST", "/api/v1/diffs", json_body={"older": "a", "newer": "b", "repeat_before": "r"})
    assert r.status == 409 and r.error() == "repeat_ineligible"
    assert f"({code})" in r.json()["error"]["message"]
    assert jobs.diff_calls == []


def test_post_diffs_refuses_a_malformed_repeat(app, root: Path, jobs: FakeJobs) -> None:
    repeat_world(root)
    for repeat in ("a", "b", "R", 3, ""):
        body = {"older": "a", "newer": "b", "repeat_before": repeat}
        assert call(app, "POST", "/api/v1/diffs", json_body=body).error() == "bad_request"
    assert jobs.diff_calls == []


def test_post_diffs_with_a_repeat_respects_spend_and_the_limit(root: Path) -> None:
    repeat_world(root)
    body = {"older": "a", "newer": "b", "repeat_before": "r"}
    for jobs, code in ((FakeJobs(approved=False), "spend_not_approved"), (FakeJobs(max_jobs=0), "job_limit")):
        assert call(make_app(root, jobs), "POST", "/api/v1/diffs", json_body=body).error() == code
        assert jobs.diff_calls == []


def test_post_diffs_with_a_repeat_on_the_real_queue(root: Path) -> None:
    repeat_world(root)
    queue = JobQueue(root, launcher=None, approved=True, env={})  # type: ignore[arg-type]
    app = make_app(root, queue)
    body = {"older": "a", "newer": "b", "repeat_before": "r"}
    job = call(app, "POST", "/api/v1/diffs", json_body=body).json()
    assert job["repeat"] == "r" and job["args"] == ["diff", "a", "b", "--views", "3", "--repeat-before", "r"]
    # one active diff per pair, with or without a repeat
    again = call(app, "POST", "/api/v1/diffs", json_body={"older": "a", "newer": "b"})
    assert again.status == 409 and again.error() == "conflict"


def test_repeat_candidates_explain_each_commit_of_the_place(app, root: Path) -> None:
    repeat_world(root)
    make_commit(root, "s")  # completed but never aligned to a
    store.create_place(root, "desk", ["a", "b", "r", "s"])
    r = call(app, path="/api/v1/diffs/a/b/repeat-candidates", query="place=desk")
    data = r.json()
    assert data["backend"] == "modal" and (data["older"], data["newer"]) == ("a", "b")
    assert [(x["commit"], x["eligible"], x["code"]) for x in data["candidates"]] == [
        ("r", True, None),
        ("s", False, "not_aligned"),
    ]
    everywhere = call(app, path="/api/v1/diffs/a/b/repeat-candidates").json()["candidates"]
    assert [x["commit"] for x in everywhere] == ["r", "s"]
    assert call(app, path="/api/v1/diffs/a/a/repeat-candidates").error() == "bad_request"
    assert call(app, path="/api/v1/diffs/a/b/repeat-candidates", query="place=nowhere").error() == "not_found"


def test_diff_summaries_name_their_repeat_and_old_reports_have_none(app, root: Path) -> None:
    folder = make_diff(root, "a", "b")
    assert call(app, path="/api/v1/diffs").json()["diffs"][0]["repeat_before"] is None
    report = json.loads((folder / "report.json").read_text())
    report["repeat_before"] = {"commit": "r", "run_id": "run-r", "reg_id": "x"}
    (folder / "report.json").write_text(json.dumps(report))
    assert call(app, path="/api/v1/diffs").json()["diffs"][0]["repeat_before"] == "r"
    report["repeat_before"] = {"commit": "../r"}
    (folder / "report.json").write_text(json.dumps(report))
    assert call(app, path="/api/v1/diffs").json()["diffs"][0]["repeat_before"] is None
