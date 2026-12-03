"""Build optional, compressed viewing copies with Voxelis's PlayCanvas export recipe."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
import zipfile
from collections.abc import Callable, Mapping
from pathlib import Path
from tempfile import TemporaryDirectory

from pipeline.fsutil import sha256_file

SPLAT_TRANSFORM_VERSION = "3.8.0"  # Voxelis-Kiroween's pinned PlayCanvas CLI
MODAL_BINARY = "/opt/splat-transform/node_modules/.bin/splat-transform"
BINARY_ENV = "REVENANT_SPLAT_TRANSFORM"
VIEW_TIMEOUT_S = 3600.0  # Voxelis-Kiroween's SOG export timeout
VIEW_MIN_OPACITY = 0.05  # Voxelis-Kiroween fix/match-reference, viewer copy only


class ViewCopyError(RuntimeError):
    """The viewer copy could not be generated or validated."""


def view_name(ply_name: str) -> str:
    name = Path(ply_name)
    if name.suffix != ".ply":
        raise ValueError(f"expected a PLY filename, got {ply_name!r}")
    return str(name.with_suffix(".sog"))


def find_binary(env: Mapping[str, str] = os.environ) -> str | None:
    installed = MODAL_BINARY if Path(MODAL_BINARY).is_file() else shutil.which("splat-transform")
    return env.get(BINARY_ENV) or installed


def view_copy_command(ply: Path, out: Path, binary: str) -> list[str]:
    # PlayCanvas reads filters after the input they apply to. Encode only degree zero on the CPU.
    return [
        binary,
        "-w",
        "-g",
        "cpu",
        str(ply.resolve()),
        "--filter-value",
        f"opacity,gte,{VIEW_MIN_OPACITY}",
        "-H",
        "0",
        str(out.resolve()),
    ]


def check_sog(path: Path) -> dict[str, int]:
    """Validate the archive manifest and the presence of the images it references."""
    try:
        with zipfile.ZipFile(path) as archive:
            files = set(archive.namelist())
            if "meta.json" not in files:
                raise ViewCopyError("the SOG has no meta.json")
            manifest = json.loads(archive.read("meta.json"))
    except (OSError, ValueError, zipfile.BadZipFile) as exc:
        raise ViewCopyError("the SOG is not a readable ZIP with meta.json") from exc

    if not isinstance(manifest, dict) or manifest.get("version") != 2:
        raise ViewCopyError("the SOG must use version 2 metadata")
    count = manifest.get("count")
    if type(count) is not int or count < 1:
        raise ViewCopyError("the SOG must have a positive splat count")
    for key in ("means", "scales", "quats", "sh0"):
        images = manifest.get(key, {}).get("files") if isinstance(manifest.get(key), dict) else None
        if not isinstance(images, list) or not images or not all(isinstance(name, str) for name in images):
            raise ViewCopyError(f"the SOG manifest must name its {key} images")
        missing = sorted(set(images).difference(files))
        if missing:
            raise ViewCopyError(f"the SOG lacks {', '.join(missing)}")
    return {"count": count, "files": len(files)}


def make_view_copy(
    ply: Path,
    out: Path,
    binary: str,
    *,
    timeout: float = VIEW_TIMEOUT_S,
    run: Callable[..., subprocess.CompletedProcess] = subprocess.run,
) -> dict:
    """Validate and hash an encoded SOG before publishing it next to the source PLY."""
    started = time.monotonic()
    try:
        with TemporaryDirectory(dir=out.parent, prefix=".sog-") as workspace:
            candidate = Path(workspace) / out.name
            result = run(
                view_copy_command(ply, candidate, binary),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                timeout=timeout,
                text=True,
                errors="replace",
            )
            if result.returncode:
                detail = (result.stderr or result.stdout or "").strip()[-500:]
                raise ViewCopyError(f"splat-transform exited with code {result.returncode}: {detail}")
            if not candidate.is_file():
                raise ViewCopyError("splat-transform wrote no SOG file")
            checked = check_sog(candidate)
            digest = sha256_file(candidate)
            size, original_size = candidate.stat().st_size, ply.stat().st_size
            candidate.replace(out)
    except subprocess.TimeoutExpired as exc:
        raise ViewCopyError(f"splat-transform ran past {timeout:g} s") from exc
    except OSError as exc:
        raise ViewCopyError(f"could not write viewing copy: {exc}") from exc
    return {
        "file": out.name,
        "sha256": digest,
        "bytes": size,
        "ply_bytes": original_size,
        "times_smaller": round(original_size / size, 1),
        "splats": checked["count"],
        "seconds": round(time.monotonic() - started, 2),
        "splat_transform": SPLAT_TRANSFORM_VERSION,
    }


def view_copy_report(ply: Path, binary: str | None = None, **kwargs) -> dict:
    """Build a viewing copy as a best-effort part of cleanup."""
    out = ply.with_suffix(".sog")
    try:
        out.unlink(missing_ok=True)
        command = binary or find_binary()
        if command is None:
            return {"skipped": f"splat-transform not installed (set {BINARY_ENV} or put it on PATH)"}
        return make_view_copy(ply, out, command, **kwargs)
    except (OSError, ViewCopyError) as exc:
        return {"error": str(exc)}


def view_copies(folder: Path, names: tuple[str, ...], **kwargs) -> dict[str, dict]:
    reports = {}
    for name in names:
        source = folder / name
        if source.is_file():
            reports[name] = view_copy_report(source, **kwargs)
        else:
            source.with_suffix(".sog").unlink(missing_ok=True)
    return reports
