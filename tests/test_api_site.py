"""Tests for the hosted site: api/accounts.py, api/site.py and api/site_jobs.py (docs/site.md).

CPU only, on tmp_path. No job container starts: `dispatch` records calls, and the runner side
uses a fake launcher. The spend variable is never set.
"""

from __future__ import annotations

import io
import json
from collections.abc import Sequence
from pathlib import Path
from wsgiref.util import setup_testing_defaults

import pytest

from api.accounts import AccountStore, Attempts, Sessions, TooManyAttempts, hash_password, password_matches
from api.site import SiteSettings, make_site
from api.site_jobs import STALE_ERROR, SiteJobQueue, count_active
from pipeline.fsutil import atomic_write_json

WEB = Path(__file__).resolve().parents[1] / "web"
SECRET = "s" * 40
PASSWORD = "correct horse battery"
T0 = 1_767_225_600.0  # 2026-01-01T00:00:00Z


class Clock:
    def __init__(self) -> None:
        self.t = T0

    def __call__(self) -> float:
        return self.t


class Client:
    """Calls the WSGI site like a browser: keeps the session cookie between requests."""

    def __init__(self, site) -> None:
        self.site = site
        self.cookie = ""

    def call(self, method: str, path: str, *, json_body=None, body: bytes | None = None, headers=None, query=""):
        data = json.dumps(json_body).encode() if json_body is not None else body
        environ = {"REQUEST_METHOD": method, "PATH_INFO": path, "QUERY_STRING": query, "HTTP_HOST": "revenant.example"}
        if method in ("POST", "PUT", "DELETE"):
            environ["HTTP_X_REVENANT"] = "1"
        if json_body is not None:
            environ["CONTENT_TYPE"] = "application/json"
        if data is not None:
            environ["CONTENT_LENGTH"] = str(len(data))
        if self.cookie:
            environ["HTTP_COOKIE"] = self.cookie
        environ["wsgi.input"] = io.BytesIO(data or b"")
        environ["wsgi.errors"] = io.StringIO()
        environ.update(headers or {})
        setup_testing_defaults(environ)
        seen = {}

        def start_response(status, response_headers, exc_info=None):
            seen["status"], seen["headers"] = int(status.split()[0]), response_headers

        result = self.site(environ, start_response)
        try:
            payload = b"".join(result)
        finally:
            if hasattr(result, "close"):
                result.close()
        for name, value in seen["headers"]:
            if name == "Set-Cookie":
                token = value.split(";", 1)[0]
                self.cookie = "" if token.endswith("=") else token
        return seen["status"], dict(seen["headers"]), payload

    def json(self, method: str, path: str, **kw):
        status, headers, payload = self.call(method, path, **kw)
        return status, json.loads(payload) if payload else None


@pytest.fixture
def dispatched() -> list[tuple[str, str]]:
    return []


@pytest.fixture
def clock() -> Clock:
    return Clock()


@pytest.fixture
def site(tmp_path: Path, dispatched, clock):
    settings = SiteSettings(daily_jobs=2, max_active=3, secure_cookies=True)
    return make_site(
        tmp_path / "data",
        SECRET,
        web_dir=WEB,
        dispatch=lambda u, j: dispatched.append((u, j)),
        settings=settings,
        clock=clock,
    )


def signup(site, email="ana@example.com", state=None) -> Client:
    client = Client(site)
    status, body = client.json("POST", "/auth/signup", json_body={"email": email, "password": PASSWORD, "name": "Ana"})
    assert status == 201, body
    if state:
        site.accounts.set_state(body["account"]["id"], state)
    return client


def account_id(client: Client) -> str:
    return client.json("GET", "/auth/me")[1]["account"]["id"]


# --- accounts and sessions ---


def test_passwords_are_salted_scrypt_hashes() -> None:
    a, b = hash_password(PASSWORD), hash_password(PASSWORD)
    assert a != b and a.startswith("scrypt$") and PASSWORD not in a
    assert password_matches(PASSWORD, a) and not password_matches(PASSWORD + "x", a)
    assert not password_matches(PASSWORD, "md5$00$00")


def test_session_cookies_are_signed_and_expire(tmp_path: Path, clock: Clock) -> None:
    store = AccountStore(tmp_path / "accounts.json", clock=clock)
    account = store.create("Bo@Example.com", PASSWORD)
    assert account.email == "bo@example.com" and account.state == "pending"
    sessions = Sessions(SECRET, clock=clock)
    token = sessions.issue(account)
    assert sessions.read(token, store) == account
    uid, epoch, expiry, mac = token.split(".")
    assert sessions.read(f"{uid}.{epoch}.{int(expiry) + 1}.{mac}", store) is None  # tampered
    assert Sessions("t" * 40, clock=clock).read(token, store) is None  # another secret
    store.bump_epoch(account.id)
    assert sessions.read(token, store) is None  # signed out everywhere
    token = sessions.issue(store.get(account.id))
    clock.t += 15 * 86400
    assert sessions.read(token, store) is None  # expired
    with pytest.raises(ValueError):
        Sessions("short")


def test_attempts_limit_a_key() -> None:
    attempts = Attempts(limit=2, window_s=60, clock=lambda: 0.0)
    attempts.record("a")
    attempts.record("a")
    with pytest.raises(TooManyAttempts):
        attempts.check("a")
    attempts.check("b")


# --- sign-up, sign-in, pages ---


def test_signup_waits_for_approval_and_signs_in(site) -> None:
    client = signup(site)
    status, body = client.json("GET", "/auth/me")
    assert body["account"]["state"] == "pending" and body["account"]["can_run"] is False
    assert "password" not in json.dumps(body)
    assert (
        "HttpOnly"
        in Client(site).call("POST", "/auth/login", json_body={"email": "ana@example.com", "password": PASSWORD})[1][
            "Set-Cookie"
        ]
    )
    status, body = Client(site).json(
        "POST", "/auth/signup", json_body={"email": "ANA@example.com", "password": PASSWORD}
    )
    assert status == 409


def test_wrong_password_is_refused_then_rate_limited(site) -> None:
    signup(site)
    client = Client(site)
    for _ in range(10):
        status, body = client.json("POST", "/auth/login", json_body={"email": "ana@example.com", "password": "x" * 12})
        assert status == 401 and body["error"]["code"] == "unauthorized"
    status, body = client.json("POST", "/auth/login", json_body={"email": "ana@example.com", "password": PASSWORD})
    assert status == 429


def test_short_passwords_and_bad_emails_are_refused(site) -> None:
    client = Client(site)
    assert client.json("POST", "/auth/signup", json_body={"email": "a@b.co", "password": "short"})[0] == 400
    assert client.json("POST", "/auth/signup", json_body={"email": "nope", "password": PASSWORD})[0] == 400


def test_closed_signup(tmp_path: Path) -> None:
    site = make_site(tmp_path, SECRET, web_dir=WEB, dispatch=lambda u, j: None, settings=SiteSettings(signup="closed"))
    client = Client(site)
    assert client.json("POST", "/auth/signup", json_body={"email": "a@b.co", "password": PASSWORD})[0] == 403
    status, headers, _ = client.call("GET", "/signup", query="next=%2Fp%2Fdesk")
    assert status == 303 and headers["Location"] == "/signin?next=%2Fp%2Fdesk"


def test_admins_issue_accounts_with_a_login_name_when_signup_is_closed(tmp_path: Path) -> None:
    site = make_site(tmp_path, SECRET, web_dir=WEB, dispatch=lambda u, j: None, settings=SiteSettings(signup="closed"))
    owner = site.accounts.create("owner@example.com", PASSWORD, state="admin")
    invite = {"username": "Desk-Reviewer", "email": "reviewer@example.com", "password": PASSWORD}
    visitor = Client(site)
    assert visitor.json("POST", "/admin/accounts", json_body=invite)[0] == 401

    admin = Client(site)
    assert admin.json("POST", "/auth/login", json_body={"email": owner.email, "password": PASSWORD})[0] == 200
    status, result = admin.json("POST", "/admin/accounts", json_body=invite)
    assert status == 201 and result["account"]["username"] == "desk-reviewer"
    assert result["account"]["state"] == "approved" and "password" not in result["account"]
    assert account_id(admin) == owner.id
    assert admin.json("POST", "/admin/accounts", json_body={**invite, "email": "other@example.com"})[0] == 409

    status, result = visitor.json("POST", "/auth/login", json_body={"identity": "Desk-Reviewer", "password": PASSWORD})
    assert status == 200 and result["account"]["can_run"] is True
    assert visitor.json("POST", "/admin/accounts", json_body=invite)[0] == 403


def test_signed_out_visitors_get_the_sign_in_page_and_files_only(site) -> None:
    client = Client(site)
    status, headers, _ = client.call("GET", "/p/desk")
    assert status == 303 and headers["Location"] == "/signin?next=%2Fp%2Fdesk"
    assert client.call("GET", "/")[1]["Location"] == "/signin"
    status, headers, body = client.call("GET", "/signin")
    assert status == 200 and b"/site/signin.js" in body
    assert client.call("GET", "/app.js")[0] == 200
    assert client.call("GET", "/site/signin.js")[0] == 200
    status, body = client.json("GET", "/api/v1/places")
    assert status == 401
    csp = headers["Content-Security-Policy"]
    assert "frame-ancestors 'none'" in csp and "'sha256-" in csp  # the web app's import map
    assert headers["X-Frame-Options"] == "DENY"


def test_writes_need_the_revenant_header(site) -> None:
    client = signup(site)
    status, _, _ = client.call("POST", "/api/v1/places", json_body={"place": "desk"}, headers={"HTTP_X_REVENANT": ""})
    assert status == 403


def test_logout_ends_the_session(site) -> None:
    client = signup(site)
    old = client.cookie
    assert client.json("POST", "/auth/logout")[0] == 200
    assert client.cookie == ""
    client.cookie = old
    assert client.json("GET", "/api/v1/places")[0] == 401


# --- each account's places and jobs ---


def upload(client: Client, place: str, commit: str, video: bytes = b"\0" * 64):
    return client.json(
        "PUT", f"/api/v1/places/{place}/commits/{commit}", body=video, headers={"CONTENT_TYPE": "video/mp4"}
    )


def test_pending_accounts_look_around_but_cannot_upload(site, dispatched) -> None:
    client = signup(site)
    assert client.json("POST", "/api/v1/places", json_body={"place": "desk"})[0] == 201
    status, health = client.json("GET", "/api/v1/health")
    assert health["site"]["refusal"] and health["jobs_left"] == 0
    status, body = upload(client, "desk", "desk-a")
    assert status == 403 and body["error"]["code"] == "spend_not_approved"
    assert dispatched == []


def test_approved_upload_starts_a_job_container(site, dispatched, tmp_path: Path) -> None:
    client = signup(site, state="approved")
    uid = account_id(client)
    client.json("POST", "/api/v1/places", json_body={"place": "desk"})
    status, body = upload(client, "desk", "desk-a")
    assert status == 202, body
    job = body["job"]
    assert dispatched == [(uid, job["id"])]
    outputs = tmp_path / "data" / "users" / uid / "outputs"
    assert (outputs / "_jobs" / f"{job['id']}.json").is_file()
    assert (outputs / "_uploads" / "desk-a" / "video.mp4").read_bytes() == b"\0" * 64
    assert job["args"][:2] == ["commit", str(outputs / "_uploads" / "desk-a" / "video.mp4")]
    status, health = client.json("GET", "/api/v1/health")
    assert health["jobs_left"] == 1 and health["site"]["daily_jobs"] == 2


def test_accounts_never_see_each_other(site) -> None:
    ana = signup(site, state="approved")
    ana.json("POST", "/api/v1/places", json_body={"place": "desk"})
    upload(ana, "desk", "desk-a")
    bo = signup(site, "bo@example.com", state="approved")
    assert bo.json("GET", "/api/v1/places")[1]["places"] == []
    assert bo.json("GET", "/api/v1/jobs")[1]["jobs"] == []
    assert bo.json("GET", "/api/v1/places/desk")[0] == 404
    # Modal run folders are named after commits, so a name is unique across the site
    bo.json("POST", "/api/v1/places", json_body={"place": "desk"})
    status, body = upload(bo, "desk", "desk-a")
    assert status == 409 and "taken on this site" in body["error"]["message"]


def test_daily_limit(site, dispatched, clock: Clock) -> None:
    client = signup(site, state="approved")
    client.json("POST", "/api/v1/places", json_body={"place": "desk"})
    assert upload(client, "desk", "a1")[0] == 202
    assert (
        upload(
            client,
            "desk",
            "a2",
        )[0]
        == 202
    )
    status, body = upload(client, "desk", "a3")
    assert status == 429 and "24 hours" in body["error"]["message"]
    clock.t += 86401
    assert upload(client, "desk", "a3")[0] == 202


def test_a_failed_dispatch_leaves_no_commit(tmp_path: Path) -> None:
    def broken(uid: str, job_id: str) -> None:
        raise RuntimeError("modal is down")

    site = make_site(tmp_path, SECRET, web_dir=WEB, dispatch=broken)
    client = signup(site, state="approved")
    client.json("POST", "/api/v1/places", json_body={"place": "desk"})
    status, body = upload(client, "desk", "a1")
    assert status == 503 and body["error"]["code"] == "dispatch_failed"
    assert client.json("GET", "/api/v1/places/desk")[1]["commits"] == []


def test_admins_approve_accounts(site) -> None:
    admin = signup(site, "owner@example.com", state="admin")
    member = signup(site, "bo@example.com")
    uid = account_id(member)
    assert member.json("GET", "/admin/accounts")[0] == 403
    status, body = admin.json("GET", "/admin/accounts")
    assert sorted(a["state"] for a in body["accounts"]) == ["admin", "pending"]
    assert admin.json("POST", f"/admin/accounts/{uid}", json_body={"state": "approved"})[0] == 200
    assert member.json("GET", "/auth/me")[1]["account"]["can_run"] is True
    assert member.json("GET", "/api/v1/health")[1]["site"]["refusal"] is None
    admin.json("POST", f"/admin/accounts/{uid}", json_body={"state": "disabled"})
    assert member.json("GET", "/api/v1/places")[0] == 401


def test_the_volume_is_reloaded_and_committed(tmp_path: Path) -> None:
    class Volume:
        reloads = commits = 0

        def reload(self) -> None:
            Volume.reloads += 1

        def commit(self) -> None:
            Volume.commits += 1

    site = make_site(tmp_path, SECRET, web_dir=WEB, dispatch=lambda u, j: None, volume=Volume())
    client = signup(site, state="approved")
    client.json("POST", "/api/v1/places", json_body={"place": "desk"})
    assert Volume.reloads >= 2 and Volume.commits >= 2


# --- the job container side ---


class FakeLauncher:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.calls: list[list[str]] = []

    def launch(self, args: Sequence[str], env, log_path: Path, cwd: Path) -> int:
        self.calls.append(list(args))
        log_path.write_text("ok\n")
        if args[0] == "commit":
            name = args[args.index("--name") + 1]
            (self.root / name).mkdir(parents=True, exist_ok=True)
            atomic_write_json(self.root / name / "report.json", {"status": "completed", "commit_name": name})
        return 0


def test_a_job_container_runs_the_job_and_starts_its_follow_up(tmp_path: Path) -> None:
    root = tmp_path / "users" / "u000000000001" / "outputs"
    web_side: list[str] = []
    queue = SiteJobQueue(root, None, approved=True, dispatch=web_side.append, daily_limit=5)
    job = queue.submit_commit("b", root / "_uploads" / "b" / "video.mp4", place="desk", then_diff="a")
    assert web_side == [job["id"]]
    assert count_active(tmp_path / "users") == 1

    launcher = FakeLauncher(root)
    runner_side: list[str] = []
    runner = SiteJobQueue(root, launcher, approved=True, dispatch=runner_side.append, runner=True)
    done = runner.run_job(job["id"])
    assert done["state"] == "succeeded" and done["followup"] == runner_side[0]
    assert launcher.calls == [job["args"]]
    follow = SiteJobQueue(root, None, approved=True, dispatch=web_side.append).get(runner_side[0])
    assert follow["kind"] == "diff" and follow["state"] == "queued" and follow["parent"] == job["id"]
    assert runner.run_job(job["id"])["state"] == "succeeded"  # never runs twice
    assert len(launcher.calls) == 1


def test_stale_records_read_as_failed(tmp_path: Path) -> None:
    root = tmp_path / "outputs"
    clock = Clock()
    queue = SiteJobQueue(root, None, approved=True, dispatch=lambda j: None, clock=clock, stale_after_s=100)
    job = queue.submit_commit("a", root / "v.mp4")
    clock.t += 101
    later = SiteJobQueue(root, None, approved=True, dispatch=lambda j: None, clock=clock, stale_after_s=100)
    assert later.get(job["id"])["state"] == "failed" and later.get(job["id"])["error"] == STALE_ERROR
    assert json.loads((root / "_jobs" / f"{job['id']}.json").read_text())["state"] == "queued"  # not rewritten


def test_site_wide_active_limit(tmp_path: Path) -> None:
    root = tmp_path / "outputs"
    queue = SiteJobQueue(root, None, approved=True, dispatch=lambda j: None, max_active=1, site_active=lambda: 1)
    with pytest.raises(Exception, match="as many jobs"):
        queue.submit_commit("a", root / "v.mp4")


def test_the_in_process_launcher_logs_output_and_restores_the_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import os
    import subprocess

    import pipeline.cli
    from api.site_jobs import InProcessLauncher

    seen = {}

    def fake_main(args):
        seen["args"], seen["env"], seen["cwd"] = args, os.environ.get("JOB_ONLY"), os.getcwd()
        print("from python", flush=True)
        subprocess.run(["echo", "from a tool"], check=True)
        return 3

    monkeypatch.setattr(pipeline.cli, "main", fake_main)
    monkeypatch.delenv("JOB_ONLY", raising=False)
    log = tmp_path / "_jobs" / "j.log"
    before = os.getcwd()
    code = InProcessLauncher().launch(["diff", "a", "b"], {**os.environ, "JOB_ONLY": "1"}, log, tmp_path)
    assert code == 3 and seen == {"args": ["diff", "a", "b"], "env": "1", "cwd": str(tmp_path.resolve())}
    assert log.read_text() == "from python\nfrom a tool\n"  # the tool's line arrives through the scratch file
    assert "JOB_ONLY" not in os.environ and os.getcwd() == before
