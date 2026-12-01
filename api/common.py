"""Names, folders and errors shared by the API modules (docs/api.md)."""

from __future__ import annotations

import re

from pipeline.paths import COMMIT_NAME

# Folders under outputs/. Each starts with "_", so no Commit_Name or place name collides with them.
PLACES_FOLDER = "_places"  # outputs/_places/<place>.json, one manifest per place
UPLOADS_FOLDER = "_uploads"  # outputs/_uploads/<commit>/video<ext>, videos sent to the API
JOBS_FOLDER = "_jobs"  # outputs/_jobs/<job_id>.json and <job_id>.log

PLACE_NAME = COMMIT_NAME  # same rule as Commit_Names: [a-z0-9][a-z0-9_-]{0,63}
JOB_ID = re.compile(r"^j-[0-9]{8}-[0-9]{6}-[0-9a-f]{6}$")
VIDEO_EXTENSIONS = (".mp4", ".mov", ".m4v", ".webm", ".mkv")
DIFF_FILES = ("diff.ply", "newer_aligned.ply", "older_shown.ply")
# Their SOG viewing copies (pipeline/splat_view.py, T19), served when present and not older than the PLY.
DIFF_VIEW_FILES = ("diff.sog", "newer_aligned.sog", "older_shown.sog")


class ApiError(Exception):
    """An error the API returns as `{"error": {"code": ..., "message": ...}}` with `status`."""

    status = 500
    code = "internal"

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


class BadRequest(ApiError):
    status, code = 400, "bad_request"


class Forbidden(ApiError):
    status, code = 403, "forbidden"


class SpendRefused(ApiError):
    status, code = 403, "spend_not_approved"


class NotFound(ApiError):
    status, code = 404, "not_found"


class Conflict(ApiError):
    status, code = 409, "conflict"


class RepeatIneligible(Conflict):
    """A repeat capture `POST /diffs` cannot use; the message says why and how to fix it."""

    code = "repeat_ineligible"


class TooLarge(ApiError):
    status, code = 413, "too_large"


class JobLimit(ApiError):
    status, code = 429, "job_limit"


def check_name(kind: str, name: object) -> str:
    """`name` when it matches the Commit_Name pattern; BadRequest naming `kind` otherwise."""
    if not isinstance(name, str) or COMMIT_NAME.fullmatch(name) is None:
        raise BadRequest(f"{kind} must match {COMMIT_NAME.pattern}, got {name!r}")
    return name
