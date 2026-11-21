"""Test guards, the Hypothesis profile and the marker skips (design: Markers and skips)."""

from __future__ import annotations

import functools
import os
import re
import shutil
import socket
import subprocess
from collections.abc import Callable, Mapping

import pytest
from hypothesis import settings

settings.register_profile("ci", max_examples=100, deadline=None, print_blob=True)
settings.load_profile("ci")

SPEND_VAR = "REVENANT_APPROVED_SPEND"
REQUIRED_COLMAP = "4.2.1"
MARKERS = ("needs_ffmpeg", "needs_colmap", "slow", "desk_video")
_COLMAP_VERSION = re.compile(r"^COLMAP (\d+\.\d+\.\d+)")


def skip_reason(
    marker: str,
    which: Callable[[str], str | None],
    env: Mapping[str, str],
    colmap_version: Callable[[], str | None],
) -> str | None:
    """Return why a test with `marker` must be skipped, or None when it can run.

    Pure apart from the injected `which`, `env` and `colmap_version`; the filesystem is only
    consulted for the desk video path.
    """
    if marker == "needs_ffmpeg":
        for binary in ("ffmpeg", "ffprobe"):
            if which(binary) is None:
                return f"{binary} not found on PATH"
        return None
    if marker == "needs_colmap":
        if which("colmap") is None:
            return "colmap not found on PATH"
        version = colmap_version()
        if version != REQUIRED_COLMAP:
            return f"colmap is {version or 'unknown'}, need {REQUIRED_COLMAP}"
        return None
    if marker == "slow":
        if env.get("REVENANT_SLOW_TESTS") != "1":
            return "set REVENANT_SLOW_TESTS=1 to run the 3M-Gaussian memory test"
        return None
    if marker == "desk_video":
        path = env.get("REVENANT_DESK_VIDEO")
        if not path:
            return "REVENANT_DESK_VIDEO is unset"
        if not os.path.isfile(path):
            return f"REVENANT_DESK_VIDEO is not a regular file: {path}"
        return None
    return None


@functools.cache
def _real_colmap_version() -> str | None:
    """Version from the first line of `colmap -h`, or None when it cannot be read."""
    try:
        out = subprocess.run(
            ["colmap", "-h"], capture_output=True, text=True, timeout=60, stdin=subprocess.DEVNULL, check=False
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    lines = out.stdout.splitlines()
    match = _COLMAP_VERSION.match(lines[0]) if lines else None
    return match.group(1) if match else None


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    reasons: dict[str, str | None] = {}
    for item in items:
        for marker in MARKERS:
            if item.get_closest_marker(marker) is None:
                continue
            if marker not in reasons:
                reasons[marker] = skip_reason(marker, shutil.which, os.environ, _real_colmap_version)
            if reasons[marker] is not None:
                item.add_marker(pytest.mark.skip(reason=reasons[marker]))
                break


@pytest.fixture(autouse=True)
def _no_spend_approval(monkeypatch: pytest.MonkeyPatch) -> None:
    """Tests run with the Spend_Gate variable unset (Requirement 16.2)."""
    monkeypatch.delenv(SPEND_VAR, raising=False)


@pytest.fixture(autouse=True)
def _no_network(monkeypatch: pytest.MonkeyPatch) -> None:
    """Any outgoing socket connection fails (Requirement 16.2)."""

    def refuse(self: socket.socket, *args: object, **kwargs: object) -> None:
        raise OSError("network access is disabled in tests")

    monkeypatch.setattr(socket.socket, "connect", refuse)
