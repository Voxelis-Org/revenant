"""The hosted Revenant site (docs/site.md): sign-up, sign-in, and each account's own places.

A WSGI app in front of `api.app.App`. Every account gets its own outputs folder
`<data>/users/<account id>/outputs/` and its own App over it, so one account never reads another's
places, commits, diffs or jobs. Jobs are `api.site_jobs.SiteJobQueue` records started in Modal
job containers through `dispatch(account_id, job_id)`; this module never imports `infra/`.

Paths:

| Path | Who | What |
|---|---|---|
| `/signin`, `/signup` | anyone | the sign-in page (web/site/signin.html) |
| `/admin` | anyone (data: admins) | the account list (web/site/admin.html) |
| `POST /auth/signup`, `/auth/login`, `/auth/logout`, `GET /auth/me` | anyone | JSON |
| `GET/POST /admin/accounts`, `POST /admin/accounts/<id>` | admins | list, create, set `state` |
| `/api/v1/...` | signed in | docs/api.md over the account's own outputs |
| other pages (no dot in the last segment) | signed in, else 303 to /signin | the web app |
| files (`/app.js`, `/demo/...`) | anyone | the web app's static files |

Writes need `X-Revenant: 1` (as in docs/api.md), so another site cannot post a form here, and the
session cookie is `SameSite=Lax`. `volume` (optional) has `reload()` and `commit()`: the site calls
reload before reading (at most every RELOAD_S) and commit after every write, since job containers
write the same Modal Volume.
"""

from __future__ import annotations

import base64
import hashlib
import re
import threading
import time
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from http.cookies import CookieError, SimpleCookie
from pathlib import Path
from typing import Any, Protocol
from urllib.parse import quote, urlencode

from api.accounts import Account, AccountStore, Attempts, Sessions, Unauthorized
from api.app import (
    WRITE_METHODS,
    App,
    MethodNotAllowed,
    Response,
    _status_line,
    error_response,
    file_response,
    json_body,
    json_response,
    log_error,
    make_app,
    path_segments,
)
from api.common import ApiError, BadRequest, Conflict, Forbidden, NotFound, check_name
from api.site_jobs import SiteJobQueue, count_active

SIGNUP_MODES = ("approval", "open", "closed")
RELOAD_S = 2.0
PAGES = {"signin": "signin.html", "signup": "signin.html", "admin": "admin.html"}
JSDELIVR = "https://cdn.jsdelivr.net"


class Volume(Protocol):
    def reload(self) -> None: ...
    def commit(self) -> None: ...


@dataclass(frozen=True)
class SiteSettings:
    """Owner decisions for the hosted site (docs/site.md, "Limits"); infra/modal/site.py sets them."""

    signup: str = "approval"  # the deployed site uses closed enrollment, see infra/modal/site.py
    daily_jobs: int = 3  # jobs one account may start per 24 h (a commit with its follow-up diff is one)
    max_active: int = 4  # jobs the whole site runs at once
    max_upload_bytes: int = 95 << 20  # Cloudflare's 100 MB request limit in front of the site
    stale_after_s: float = 6 * 3600  # longer than the job container's timeout (infra/modal/site.py)
    secure_cookies: bool = True

    def __post_init__(self) -> None:
        if self.signup not in SIGNUP_MODES:
            raise ValueError(f"signup must be one of {SIGNUP_MODES}")


def _import_map_hashes(web_dir: Path) -> list[str]:
    """CSP hashes of the inline import maps in the web app's pages (each page has one)."""
    hashes = []
    pages = ("index.html", "review/index.html", "demo/index.html", "demo/3d/index.html")
    for page in (web_dir / name for name in pages):
        if not page.is_file():
            continue
        for body in re.findall(r'<script type="importmap">(.*?)</script>', page.read_text(encoding="utf-8"), re.S):
            digest = base64.b64encode(hashlib.sha256(body.encode("utf-8")).digest()).decode()
            hashes.append(f"'sha256-{digest}'")
    return hashes


class Site:
    def __init__(
        self,
        data_root: Path,
        sessions: Sessions,
        *,
        web_dir: Path,
        dispatch: Callable[[str, str], None],
        settings: SiteSettings = SiteSettings(),
        volume: Volume | None = None,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.data = Path(data_root)
        self.users = self.data / "users"
        self.accounts = AccountStore(self.data / "_site" / "accounts.json", clock=clock)
        self.sessions = sessions
        self.web_dir = Path(web_dir)
        self.dispatch = dispatch
        self.settings = settings
        self.volume = volume
        self.clock = clock
        self.attempts = Attempts(clock=clock)
        self.signups = Attempts(limit=5, window_s=3600, clock=clock)
        self._apps: dict[str, App] = {}
        self._lock = threading.Lock()
        self._reloaded = -float("inf")
        scripts = " ".join(["'self'", *_import_map_hashes(self.web_dir), JSDELIVR, "'wasm-unsafe-eval'"])
        self.csp = (
            f"default-src 'self'; script-src {scripts}; worker-src 'self' blob:; style-src 'self' 'unsafe-inline'; "
            f"img-src 'self' data: blob:; connect-src 'self' blob: data: {JSDELIVR}; media-src 'self' blob:; "
            "font-src 'self'; frame-ancestors 'none'; base-uri 'self'; form-action 'self'; object-src 'none'"
        )

    # --- WSGI ---

    def __call__(self, environ: dict, start_response: Callable[..., Any]) -> Iterable[bytes]:
        try:
            response = self.handle(environ)
        except ApiError as exc:
            response = error_response(exc)
        except Exception:
            log_error(environ)
            response = error_response(ApiError("internal error; the server log has the details"))
        headers = [*response.headers, *self.security_headers()]
        start_response(_status_line(response.status), headers)
        if str(environ.get("REQUEST_METHOD") or "").upper() == "HEAD":
            close = getattr(response.body, "close", None)
            if close is not None:
                close()
            return []
        return response.body

    def security_headers(self) -> list[tuple[str, str]]:
        return [
            ("Content-Security-Policy", self.csp),
            ("X-Frame-Options", "DENY"),
            ("Referrer-Policy", "strict-origin-when-cross-origin"),
            ("Strict-Transport-Security", "max-age=31536000"),
            ("Permissions-Policy", "camera=(), microphone=(), geolocation=(), payment=()"),
        ]

    def handle(self, environ: dict) -> Response:
        method = str(environ.get("REQUEST_METHOD") or "GET").upper()
        if method in WRITE_METHODS and str(environ.get("HTTP_X_REVENANT") or "").strip() != "1":
            raise Forbidden(f"{method} requests need the header X-Revenant: 1")
        segments = path_segments(environ)
        self.reload()  # accounts and job records change in other containers too
        head = segments[:1]
        if head == ["auth"]:
            return self.auth(environ, method, segments[1:])
        if head == ["admin"] and len(segments) > 1:
            return self.admin(environ, method, segments[1:])
        if len(segments) == 1 and segments[0] in PAGES:
            if method not in ("GET", "HEAD"):
                raise MethodNotAllowed(["GET"])
            if segments == ["signup"] and self.settings.signup == "closed":
                next_path = _request(environ, method).query.get("next", [])
                target = "/signin" + ("?" + urlencode({"next": next_path[0]}) if next_path else "")
                return Response(303, [("Location", target), ("Cache-Control", "no-store"), ("Content-Length", "0")], [])
            return self.page(PAGES[segments[0]], environ)
        account = self.account(environ)
        if head == ["api"]:
            if account is None:
                raise Unauthorized("sign in to use the API")
            return self.api(account, environ, method, segments)
        is_page = not segments or "." not in segments[-1]
        if is_page and account is None:
            path = "/" + "/".join(quote(s, safe="") for s in segments)
            target = "/signin" + ("" if path == "/" else f"?next={quote(path, safe='')}")
            return Response(303, [("Location", target), ("Cache-Control", "no-store"), ("Content-Length", "0")], [])
        # The web app's pages and files; the per-account App serves them without reading outputs.
        return (
            self.app_for(account).web(_request(environ, method), segments)
            if account
            else self.static(environ, method, segments)
        )

    # --- pages and files ---

    def page(self, name: str, environ: Mapping[str, Any]) -> Response:
        response = file_response(self.web_dir / "site" / name, environ)
        response.headers.append(("Cache-Control", "no-store"))
        return response

    def static(self, environ: dict, method: str, segments: list[str]) -> Response:
        """A file of the web app for a signed-out visitor (scripts, styles, the demo)."""
        return _static_app(self.web_dir).web(_request(environ, method), segments)

    # --- accounts ---

    def account(self, environ: Mapping[str, Any]) -> Account | None:
        raw = str(environ.get("HTTP_COOKIE") or "")
        try:
            cookie = SimpleCookie(raw)
        except CookieError:
            return None
        morsel = cookie.get(Sessions.COOKIE)
        return self.sessions.read(morsel.value if morsel else None, self.accounts)

    def client(self, environ: Mapping[str, Any]) -> str:
        forwarded = str(environ.get("HTTP_X_FORWARDED_FOR") or "").split(",")[0].strip()
        return forwarded or str(environ.get("REMOTE_ADDR") or "unknown")

    def me(self, account: Account) -> dict:
        info = account.public()
        info["can_run"] = account.can_run
        info["admin"] = account.admin
        return info

    def signed_in(self, account: Account, status: int = 200) -> Response:
        token = self.sessions.issue(account)
        return json_response({"account": self.me(account)}, status, [("Set-Cookie", self.sessions.cookie(token))])

    def auth(self, environ: dict, method: str, rest: list[str]) -> Response:
        action = rest[0] if len(rest) == 1 else None
        if action == "me":
            if method not in ("GET", "HEAD"):
                raise MethodNotAllowed(["GET"])
            account = self.account(environ)
            return json_response({"account": self.me(account) if account else None, "signup": self.settings.signup})
        if action not in ("signup", "login", "logout"):
            raise NotFound("no such sign-in endpoint")
        if method != "POST":
            raise MethodNotAllowed(["POST"])
        if action == "logout":
            account = self.account(environ)
            if account is not None:
                self.accounts.bump_epoch(account.id)
                self.commit()
            return json_response({"account": None}, 200, [("Set-Cookie", self.sessions.clear_cookie())])
        self.reload(force=True)
        body = json_body(environ)
        client = "ip:" + self.client(environ)
        if action == "signup":
            if self.settings.signup == "closed":
                raise Forbidden("sign-up is closed on this site")
            self.signups.check(client)
            self.signups.record(client)
            state = "approved" if self.settings.signup == "open" else "pending"
            account = self.accounts.create(body.get("email"), body.get("password"), body.get("name"), state=state)
            self.commit()
            return self.signed_in(account, 201)
        identity = str(body.get("identity", body.get("email")) or "").strip().lower()
        key = "login:" + identity[:254]
        self.attempts.check(key, client)
        account = self.accounts.verify(identity, body.get("password"))
        if account is None:
            self.attempts.record(key, client)
            raise Unauthorized("the account name, email or password is incorrect")
        return self.signed_in(account)

    def admin(self, environ: dict, method: str, rest: list[str]) -> Response:
        account = self.account(environ)
        if account is None:
            raise Unauthorized("sign in first")
        if not account.admin:
            raise Forbidden("only admins can manage accounts")
        self.reload(force=True)
        if rest == ["accounts"]:
            if method == "POST":
                body = json_body(environ)
                if not isinstance(body.get("username"), str) or not body["username"].strip():
                    raise BadRequest("enter an account name")
                created = self.accounts.create(
                    body.get("email"),
                    body.get("password"),
                    body.get("name"),
                    username=body["username"],
                    state="approved",
                )
                self.commit()
                return json_response({"account": created.public()}, 201)
            if method not in ("GET", "HEAD"):
                raise MethodNotAllowed(["GET", "POST"])
            listed = []
            for a in self.accounts.list():
                jobs = self.queue_for(a)
                listed.append({**a.public(), "jobs_today": jobs._used_today()})
            return json_response({"accounts": listed})
        if len(rest) == 2 and rest[0] == "accounts":
            if method != "POST":
                raise MethodNotAllowed(["POST"])
            body = json_body(environ)
            if rest[1] == account.id and body.get("state") != "admin":
                raise BadRequest("you cannot change your own account here")
            changed = self.accounts.set_state(rest[1], str(body.get("state") or ""))
            with self._lock:
                self._apps.pop(changed.id, None)  # its job queue keeps the old approval otherwise
            self.commit()
            return json_response({"account": changed.public()})
        raise NotFound("no such admin endpoint")

    # --- the API of one account ---

    def outputs(self, uid: str) -> Path:
        return self.users / uid / "outputs"

    def queue_for(self, account: Account) -> SiteJobQueue:
        root = self.outputs(account.id)
        uid = account.id
        queue = SiteJobQueue(
            root,
            launcher=None,
            approved=account.can_run,
            dispatch=lambda job_id: self.start(uid, job_id),
            refusal="your account is waiting for approval; you can look around, but not upload or diff yet",
            daily_limit=self.settings.daily_jobs,
            max_active=self.settings.max_active,
            site_active=lambda: count_active(self.users, stale_after_s=self.settings.stale_after_s),
            stale_after_s=self.settings.stale_after_s,
            clock=self.clock,
        )
        queue.site_info = {
            "account": self.me(account),
            "daily_jobs": self.settings.daily_jobs,
            "refusal": None if account.can_run else queue._refusal,
        }
        return queue

    def app_for(self, account: Account) -> App:
        with self._lock:
            app = self._apps.get(account.id)
            if app is None or app.jobs.approved != account.can_run:
                app = make_app(
                    self.outputs(account.id),
                    self.queue_for(account),
                    max_upload_bytes=self.settings.max_upload_bytes,
                    web_dir=self.web_dir,
                    check_host=False,
                )
                self._apps[account.id] = app
            return app

    def start(self, uid: str, job_id: str) -> None:
        self.commit()  # the job container must see the record and the video
        self.dispatch(uid, job_id)

    def api(self, account: Account, environ: dict, method: str, segments: list[str]) -> Response:
        self.reload(force=method in WRITE_METHODS)
        app = self.app_for(account)
        rest = segments[2:]
        if method == "PUT" and len(rest) == 4 and rest[0] == "places" and rest[2] == "commits":
            self.check_commit_name_free(account.id, rest[3])
        response = app.handle(environ)
        if method in WRITE_METHODS and response.status < 400:
            self.commit()
        return response

    def check_commit_name_free(self, uid: str, commit: str) -> None:
        """Commit names are unique across the site: Modal's run folders are named after them."""
        check_name("commit", commit)
        if not self.users.is_dir():
            return
        for other in self.users.iterdir():
            if other.name == uid:
                continue
            outputs = other / "outputs"
            if (outputs / commit).exists() or (outputs / "_uploads" / commit).exists():
                raise Conflict(f"the commit name {commit!r} is taken on this site; pick another name")

    # --- the Modal Volume ---

    def reload(self, *, force: bool = False) -> None:
        if self.volume is None:
            return
        now = time.monotonic()
        if not force and now - self._reloaded < RELOAD_S:
            return
        self._reloaded = now
        try:
            self.volume.reload()
        except Exception:  # open files (a download in progress): read what this container has
            pass

    def commit(self) -> None:
        if self.volume is not None:
            self.volume.commit()


def _request(environ: dict, method: str):
    from urllib.parse import parse_qs

    from api.app import Request

    return Request(environ, method, parse_qs(str(environ.get("QUERY_STRING") or ""), keep_blank_values=True))


_STATIC: dict[Path, App] = {}


def _static_app(web_dir: Path) -> App:
    """An App over no outputs, used only for its `web` method (files of the web app)."""
    app = _STATIC.get(web_dir)
    if app is None:
        app = _STATIC[web_dir] = make_app(Path("/nonexistent"), None, web_dir=web_dir, check_host=False)
    return app


def make_site(
    data_root: Path,
    secret: str,
    *,
    web_dir: Path,
    dispatch: Callable[[str, str], None],
    settings: SiteSettings = SiteSettings(),
    volume: Volume | None = None,
    clock: Callable[[], float] = time.time,
) -> Site:
    """The hosted site's WSGI callable. `secret` signs the session cookies (from a Modal Secret)."""
    sessions = Sessions(secret, clock=clock, secure=settings.secure_cookies)
    return Site(data_root, sessions, web_dir=web_dir, dispatch=dispatch, settings=settings, volume=volume, clock=clock)
