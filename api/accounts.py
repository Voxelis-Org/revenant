"""Accounts and sign-in sessions of the hosted site (docs/site.md). Stdlib only.

Accounts live in one JSON file (`<data>/_site/accounts.json`), rewritten atomically under a lock
held by this process; the site runs in a single container (infra/modal/site.py), so that lock is
enough. Passwords are stored as scrypt hashes with a per-account salt. Sessions are signed
cookies: `<account id>.<session epoch>.<expiry>.<HMAC-SHA256>`. Raising an account's epoch (sign
out everywhere, disabling it) makes its old cookies invalid.

Account states: `pending` (signed up, may sign in and look, runs no job), `approved` (may upload
and diff), `admin` (approved, and approves others), `disabled` (cannot sign in).
"""

from __future__ import annotations

import hashlib
import hmac
import json
import re
import secrets
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from api.common import ApiError, BadRequest, Conflict
from pipeline.fsutil import atomic_write_json

STATES = ("pending", "approved", "admin", "disabled")
CAN_RUN = ("approved", "admin")
SESSION_DAYS = 14
MIN_PASSWORD = 10
MAX_PASSWORD = 256  # scrypt reads all of it; a cap keeps one request cheap
MIN_SECRET = 32
EMAIL = re.compile(r"^[^@\s]{1,64}@[^@\s]{1,190}\.[a-z]{2,24}$")
ACCOUNT_ID = re.compile(r"^u[0-9a-f]{12}$")
USERNAME = re.compile(r"[a-z0-9][a-z0-9._-]{2,39}")
# scrypt cost: n=2**14, r=8, p=1 (RFC 7914's interactive-login example), 16 MiB per check.
SCRYPT = {"n": 1 << 14, "r": 8, "p": 1}


class Unauthorized(ApiError):
    status, code = 401, "unauthorized"


class TooManyAttempts(ApiError):
    status, code = 429, "too_many_attempts"


@dataclass(frozen=True)
class Account:
    id: str
    email: str
    name: str
    state: str
    created_at: str
    epoch: int
    username: str = ""

    @property
    def can_run(self) -> bool:
        return self.state in CAN_RUN

    @property
    def admin(self) -> bool:
        return self.state == "admin"

    def public(self) -> dict:
        return {
            "id": self.id,
            "email": self.email,
            "name": self.name,
            "username": self.username,
            "state": self.state,
            "created_at": self.created_at,
        }


def normalise_email(value: object) -> str:
    email = str(value or "").strip().lower()
    if len(email) > 254 or EMAIL.fullmatch(email) is None:
        raise BadRequest("enter a valid email address")
    return email


def check_password(value: object) -> str:
    if not isinstance(value, str) or not MIN_PASSWORD <= len(value) <= MAX_PASSWORD:
        raise BadRequest(f"the password must be {MIN_PASSWORD} to {MAX_PASSWORD} characters long")
    return value


def hash_password(password: str, salt: bytes | None = None) -> str:
    salt = secrets.token_bytes(16) if salt is None else salt
    digest = hashlib.scrypt(password.encode("utf-8"), salt=salt, dklen=32, maxmem=64 << 20, **SCRYPT)
    return f"scrypt${salt.hex()}${digest.hex()}"


def password_matches(password: str, stored: str) -> bool:
    try:
        kind, salt, digest = stored.split("$")
        expected = bytes.fromhex(digest)
        salt_bytes = bytes.fromhex(salt)
    except ValueError:
        return False
    if kind != "scrypt":
        return False
    got = hash_password(password, salt_bytes).split("$")[2]
    return hmac.compare_digest(bytes.fromhex(got), expected)


def _iso(t: float) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t))


# A fixed hash checked when the email is unknown, so a wrong email takes as long as a wrong password.
_DUMMY = hash_password("not a real password", b"\0" * 16)


class AccountStore:
    """The accounts file. Every method reads the file again, so another process's edit (the admin
    entrypoint in infra/modal/site.py) is seen at the next request."""

    def __init__(self, path: Path, *, clock: Callable[[], float] = time.time) -> None:
        self.path = Path(path)
        self._clock = clock
        self._lock = threading.Lock()

    def _read(self) -> dict:
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return {"accounts": {}}
        if not isinstance(data, dict) or not isinstance(data.get("accounts"), dict):
            raise RuntimeError(f"{self.path} is not an accounts file")
        return data

    def _write(self, data: dict) -> None:
        atomic_write_json(self.path, data)

    @staticmethod
    def _account(raw: dict) -> Account:
        return Account(
            raw["id"],
            raw["email"],
            raw.get("name", ""),
            raw["state"],
            raw["created_at"],
            int(raw["epoch"]),
            raw.get("username", ""),
        )

    def create(
        self, email: object, password: object, name: object = "", *, state: str = "pending", username: object = ""
    ) -> Account:
        email = normalise_email(email)
        password = check_password(password)
        name = str(name or "").strip()[:80]
        if not isinstance(username, str):
            raise BadRequest("enter a valid account name")
        username = username.strip().lower()
        if username and USERNAME.fullmatch(username) is None:
            raise BadRequest("use 3 to 40 letters, numbers, dots, hyphens or underscores for the account name")
        if state not in STATES:
            raise ValueError(f"state must be one of {STATES}")
        hashed = hash_password(password)  # outside the lock: it takes ~50 ms
        with self._lock:
            data = self._read()
            if any(a["email"] == email for a in data["accounts"].values()):
                raise Conflict("an account with this email already exists")
            if username and any(a.get("username") == username for a in data["accounts"].values()):
                raise Conflict("this account name is already in use")
            while (uid := "u" + secrets.token_hex(6)) in data["accounts"]:
                pass
            raw = {
                "id": uid,
                "email": email,
                "name": name,
                "username": username,
                "state": state,
                "created_at": _iso(self._clock()),
                "epoch": 1,
                "password": hashed,
            }
            data["accounts"][uid] = raw
            self._write(data)
        return self._account(raw)

    def verify(self, identity: object, password: object) -> Account | None:
        """The account when the email or username and password match and it is not disabled."""
        login = str(identity or "").strip().lower()
        if not isinstance(password, str) or len(password) > MAX_PASSWORD:
            return None
        field = "email" if "@" in login else "username"
        raw = next((a for a in self._read()["accounts"].values() if login and a.get(field) == login), None)
        if raw is None:
            password_matches(password, _DUMMY)
            return None
        if not password_matches(password, raw["password"]) or raw["state"] == "disabled":
            return None
        return self._account(raw)

    def get(self, uid: str) -> Account | None:
        raw = self._read()["accounts"].get(uid) if isinstance(uid, str) else None
        return self._account(raw) if raw else None

    def find(self, email: object) -> Account | None:
        email = normalise_email(email)
        raw = next((a for a in self._read()["accounts"].values() if a["email"] == email), None)
        return self._account(raw) if raw else None

    def list(self) -> list[Account]:
        accounts = [self._account(a) for a in self._read()["accounts"].values()]
        return sorted(accounts, key=lambda a: (a.created_at, a.id))

    def set_state(self, uid: str, state: str) -> Account:
        if state not in STATES:
            raise BadRequest(f"state must be one of {', '.join(STATES)}")
        with self._lock:
            data = self._read()
            raw = data["accounts"].get(uid)
            if raw is None:
                raise BadRequest(f"no account {uid!r}")
            if raw["state"] != state:
                raw["state"] = state
                if state == "disabled":
                    raw["epoch"] = int(raw["epoch"]) + 1  # signs the account out everywhere
                self._write(data)
        return self._account(raw)

    def bump_epoch(self, uid: str) -> None:
        with self._lock:
            data = self._read()
            raw = data["accounts"].get(uid)
            if raw is not None:
                raw["epoch"] = int(raw["epoch"]) + 1
                self._write(data)


class Sessions:
    """Signed session cookies. The secret comes from the environment (a Modal Secret), never a file."""

    COOKIE = "rv_session"

    def __init__(self, secret: str, *, clock: Callable[[], float] = time.time, secure: bool = True) -> None:
        if not isinstance(secret, str) or len(secret) < MIN_SECRET:
            raise ValueError(f"the session secret must be at least {MIN_SECRET} characters")
        self._key = secret.encode("utf-8")
        self._clock = clock
        self.secure = secure

    def _sign(self, body: str) -> str:
        return hmac.new(self._key, body.encode("ascii"), hashlib.sha256).hexdigest()

    def issue(self, account: Account) -> str:
        expiry = int(self._clock()) + SESSION_DAYS * 86400
        body = f"{account.id}.{account.epoch}.{expiry}"
        return f"{body}.{self._sign(body)}"

    def read(self, token: str | None, store: AccountStore) -> Account | None:
        if not token or len(token) > 200:
            return None
        parts = token.split(".")
        if len(parts) != 4:
            return None
        uid, epoch, expiry, mac = parts
        if ACCOUNT_ID.fullmatch(uid) is None or not epoch.isdigit() or not expiry.isdigit():
            return None
        if not hmac.compare_digest(self._sign(f"{uid}.{epoch}.{expiry}"), mac):
            return None
        if int(expiry) < self._clock():
            return None
        account = store.get(uid)
        if account is None or account.state == "disabled" or account.epoch != int(epoch):
            return None
        return account

    def cookie(self, token: str) -> str:
        secure = "; Secure" if self.secure else ""
        return f"{self.COOKIE}={token}; Path=/; HttpOnly; SameSite=Lax; Max-Age={SESSION_DAYS * 86400}{secure}"

    def clear_cookie(self) -> str:
        secure = "; Secure" if self.secure else ""
        return f"{self.COOKIE}=; Path=/; HttpOnly; SameSite=Lax; Max-Age=0{secure}"


class Attempts:
    """Sign-in attempts per key (an email or a client address) in a sliding window, in memory."""

    def __init__(self, limit: int = 10, window_s: float = 900, *, clock: Callable[[], float] = time.time) -> None:
        self.limit, self.window_s, self._clock = limit, window_s, clock
        self._seen: dict[str, list[float]] = {}
        self._lock = threading.Lock()

    def check(self, *keys: str) -> None:
        now = self._clock()
        with self._lock:
            for key in keys:
                recent = [t for t in self._seen.get(key, []) if now - t < self.window_s]
                self._seen[key] = recent
                if len(recent) >= self.limit:
                    raise TooManyAttempts("too many sign-in attempts; wait 15 minutes and try again")

    def record(self, *keys: str) -> None:
        now = self._clock()
        with self._lock:
            for key in keys:
                self._seen.setdefault(key, []).append(now)
            if len(self._seen) > 10_000:  # forget the oldest keys instead of growing without end
                for key in sorted(self._seen, key=lambda k: max(self._seen[k], default=0))[:5_000]:
                    del self._seen[key]
