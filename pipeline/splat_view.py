"""A compressed viewing copy of a splat for the web viewer: PlayCanvas's SOG format (T19).

The PLY stays the result, the download and what every check and diff reads. The SOG (a ZIP of
meta.json and WebP images, quantised) is what the browser loads instead of a 200 MB PLY. It keeps
each splat's base colour only (`--filter-harmonics 0`): compressing the view-dependent colour bands
is a k-means that took over 10 minutes on a CPU even for band 1 (omnisplat, 2026-10-16), while base
colours took 6.3 s for 2M splats and shrank 492 MB to 22.4 MB. Splats under 5 % opacity are left
out of the copy (omnisplat issue #227: 47 % of an MCMC room's splats, 8.8 % of its opacity; it
looked the same by eye and drew 17 % faster).

Ported from omnisplat `workers/reconstruction/omnisplat_recon/splat_view.py`. Made by PlayCanvas's
splat-transform CLI (MIT), pinned by infra/modal/splat-transform/package-lock.json in the Modal
clean image; locally it is found on PATH or through REVENANT_SPLAT_TRANSFORM. Best effort: a
missing tool or a failed copy leaves the commit with its PLY only, never fails it.
CPU-testable: the CLI is run through `run`, which tests replace.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import time
import zipfile
from collections.abc import Callable
from pathlib import Path

SPLAT_TRANSFORM_VERSION = "3.8.0"  # must match infra/modal/splat-transform/package.json
MODAL_BINARY = "/opt/splat-transform/node_modules/.bin/splat-transform"  # the Modal clean image
BINARY_ENV = "REVENANT_SPLAT_TRANSFORM"  # a local install elsewhere (docs/local.md)
VIEW_TIMEOUT_S = 300.0  # base colours took 6.3 s for 2M splats (omnisplat)
VIEW_MIN_OPACITY = 0.05  # splat-transform compares after the sigmoid
SOG_FIELDS = ("means", "scales", "quats", "sh0")  # SOG version 2 meta.json sections the viewer needs


class ViewCopyError(RuntimeError):
    """The viewing copy could not be made; the PLY is kept."""


def view_name(ply_name: str) -> str:
    """`clean.ply` -> `clean.sog`: the viewing copy sits next to its PLY."""
    if not ply_name.endswith(".ply"):
        raise ValueError(f"not a PLY name: {ply_name!r}")
    return ply_name[: -len(".ply")] + ".sog"


def find_binary(env: dict[str, str] | os._Environ = os.environ) -> str | None:
    """splat-transform to run: REVENANT_SPLAT_TRANSFORM, the Modal image's, or one on PATH."""
    configured = env.get(BINARY_ENV)
    if configured:
        return configured
    if Path(MODAL_BINARY).is_file():
        return MODAL_BINARY
    return shutil.which("splat-transform")


def view_copy_command(ply: Path, out: Path, binary: str) -> list[str]:
    """splat-transform's CLI: global options, the input and its actions, then the output. `--gpu
    cpu`: the clean container has no GPU. `--filter-value opacity,gte,X` drops nearly clear splats
    and `--filter-harmonics 0` keeps base colours only (see the module docstring)."""
    return [
        binary, "--quiet", "--no-tty", "--overwrite", "--gpu", "cpu", str(ply),
        "--filter-value", f"opacity,gte,{VIEW_MIN_OPACITY}", "--filter-harmonics", "0", str(out),
    ]  # fmt: skip


def check_sog(path: Path) -> dict:
    """{"count", "files"} of a SOG version 2 file: a ZIP holding meta.json with the means, scales,
    quats and sh0 sections and every image they name. Raises ViewCopyError otherwise."""
    try:
        with zipfile.ZipFile(path) as z:
            names = set(z.namelist())
            if "meta.json" not in names:
                raise ViewCopyError("the SOG has no meta.json")
            meta = json.loads(z.read("meta.json"))
    except (OSError, zipfile.BadZipFile, ValueError) as exc:
        raise ViewCopyError(f"the SOG is not a readable ZIP with meta.json: {exc}") from exc
    if not isinstance(meta, dict) or meta.get("version") != 2:
        raise ViewCopyError("the SOG's meta.json is not version 2")
    count = meta.get("count")
    if not isinstance(count, int) or isinstance(count, bool) or count < 0:
        raise ViewCopyError("the SOG's meta.json has no splat count")
    files = []
    for field in SOG_FIELDS:
        section = meta.get(field)
        listed = section.get("files") if isinstance(section, dict) else None
        if not isinstance(listed, list) or not listed or not all(isinstance(f, str) for f in listed):
            raise ViewCopyError(f"the SOG's meta.json has no {field} images")
        files += listed
    missing = sorted(set(files) - names)
    if missing:
        raise ViewCopyError(f"the SOG lacks {', '.join(missing)}")
    return {"count": count, "files": len(names)}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def make_view_copy(
    ply: Path,
    out: Path,
    binary: str,
    *,
    timeout: float = VIEW_TIMEOUT_S,
    run: Callable[..., subprocess.CompletedProcess] = subprocess.run,
) -> dict:
    """Write `out` (SOG) from `ply`, check it and return what to report. A failure leaves no file
    at `out` and raises ViewCopyError."""
    ply, out = Path(ply), Path(out)
    started = time.monotonic()
    try:
        try:
            done = run(
                view_copy_command(ply, out, binary), capture_output=True, text=True, timeout=timeout, check=False
            )
        except subprocess.TimeoutExpired as exc:
            raise ViewCopyError(f"splat-transform ran past {timeout:.0f} s") from exc
        except OSError as exc:
            raise ViewCopyError(f"splat-transform could not start: {exc}") from exc
        if done.returncode != 0:
            tail = (done.stderr or done.stdout or "").strip()[-500:]
            raise ViewCopyError(f"splat-transform exited with code {done.returncode}: {tail}")
        if not out.is_file():
            raise ViewCopyError("splat-transform wrote no file")
        checked = check_sog(out)
    except ViewCopyError:
        out.unlink(missing_ok=True)
        raise
    ply_bytes, sog_bytes = ply.stat().st_size, out.stat().st_size
    return {
        "file": out.name,
        "bytes": sog_bytes,
        "sha256": _sha256(out),
        "ply_bytes": ply_bytes,
        "times_smaller": round(ply_bytes / sog_bytes, 1) if sog_bytes else None,
        "splats": checked["count"],
        "seconds": round(time.monotonic() - started, 2),
        "splat_transform": SPLAT_TRANSFORM_VERSION,
    }


def view_copy_report(ply: Path, binary: str | None = None, **kwargs) -> dict:
    """make_view_copy next to `ply`, as a report entry that never raises: the copy's counts, or
    {"skipped": why} when splat-transform is missing, or {"error": why} when it failed."""
    out = Path(ply).with_name(view_name(Path(ply).name))
    out.unlink(missing_ok=True)  # never leave a copy of an earlier splat next to a new PLY
    tool = binary or find_binary()
    if not tool:
        return {"skipped": f"splat-transform not installed (set {BINARY_ENV} or put it on PATH)"}
    try:
        return make_view_copy(Path(ply), out, tool, **kwargs)
    except ViewCopyError as exc:
        return {"error": str(exc)}


def view_copies(folder: Path, names: tuple[str, ...], **kwargs) -> dict[str, dict]:
    """view_copy_report for each PLY of `names` in `folder` ({name: report}); a PLY that is not
    there loses any SOG left next to its name. For a diff's three splats (T19)."""
    out = {}
    for name in names:
        ply = Path(folder) / name
        if ply.is_file():
            out[name] = view_copy_report(ply, **kwargs)
        else:
            ply.with_name(view_name(name)).unlink(missing_ok=True)
    return out
