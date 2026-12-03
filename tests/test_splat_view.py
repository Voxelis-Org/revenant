"""The SOG viewing copy (T19): command, checks and best-effort reporting with a fake CLI; one test
runs the real splat-transform when it is installed (REVENANT_SPLAT_TRANSFORM or on PATH)."""

from __future__ import annotations

import json
import subprocess
import zipfile
from pathlib import Path

import pytest

from pipeline.splat_ply import write_splat
from pipeline.splat_view import (
    ViewCopyError,
    check_sog,
    find_binary,
    make_view_copy,
    view_copy_command,
    view_copy_report,
    view_name,
)
from tests.fakes import grid_splat

META = {
    "version": 2,
    "count": 3,
    "means": {"mins": [0, 0, 0], "maxs": [1, 1, 1], "files": ["means_l.webp", "means_u.webp"]},
    "scales": {"codebook": [0.0], "files": ["scales.webp"]},
    "quats": {"files": ["quats.webp"]},
    "sh0": {"codebook": [0.0], "files": ["sh0.webp"]},
}


def write_sog(path: Path, meta: dict | None = META, skip: tuple[str, ...] = ()) -> Path:
    with zipfile.ZipFile(path, "w") as z:
        if meta is not None:
            z.writestr("meta.json", json.dumps(meta))
            for section in ("means", "scales", "quats", "sh0"):
                for name in meta.get(section, {}).get("files", []):
                    if name not in skip:
                        z.writestr(name, b"RIFF")
    return path


def fake_cli(meta: dict | None = META, code: int = 0, stderr: str = ""):
    calls = []

    def run(cmd, **kwargs):
        calls.append(cmd)
        if code == 0 and meta is not False:
            write_sog(Path(cmd[-1]), meta)
        return subprocess.CompletedProcess(cmd, code, "", stderr)

    run.calls = calls
    return run


def test_command_keeps_base_colours_and_drops_clear_splats(tmp_path: Path) -> None:
    cmd = view_copy_command(tmp_path / "clean.ply", tmp_path / "clean.sog", "st")
    assert cmd[:4] == ["st", "-w", "-g", "cpu"]
    assert cmd[-5:] == ["--filter-value", "opacity,gte,0.05", "-H", "0", str(tmp_path / "clean.sog")]
    assert view_name("clean.ply") == "clean.sog" and view_name("diff.ply") == "diff.sog"
    with pytest.raises(ValueError):
        view_name("clean.sog")


def test_check_sog_accepts_version_2_and_names_what_is_missing(tmp_path: Path) -> None:
    assert check_sog(write_sog(tmp_path / "a.sog")) == {"count": 3, "files": 6}
    with pytest.raises(ViewCopyError, match="lacks sh0.webp"):
        check_sog(write_sog(tmp_path / "b.sog", skip=("sh0.webp",)))
    with pytest.raises(ViewCopyError, match="version 2"):
        check_sog(write_sog(tmp_path / "c.sog", {**META, "version": 1}))
    with pytest.raises(ViewCopyError, match="no meta.json"):
        check_sog(write_sog(tmp_path / "d.sog", None))
    (tmp_path / "e.sog").write_bytes(b"not a zip")
    with pytest.raises(ViewCopyError, match="not a readable ZIP"):
        check_sog(tmp_path / "e.sog")


def test_make_view_copy_reports_and_failures_leave_no_file(tmp_path: Path) -> None:
    ply = tmp_path / "clean.ply"
    write_splat(ply, grid_splat())
    run = fake_cli()
    out = make_view_copy(ply, tmp_path / "clean.sog", "st", run=run)
    assert out["splats"] == 3 and out["file"] == "clean.sog" and len(out["sha256"]) == 64
    assert out["ply_bytes"] == ply.stat().st_size and out["splat_transform"] == "3.8.0"
    failures = ((fake_cli(code=2, stderr="boom"), "code 2: boom"), (fake_cli({**META, "count": "x"}), "count"))
    published = (tmp_path / "clean.sog").read_bytes()
    for bad, message in failures:
        with pytest.raises(ViewCopyError, match=message):
            make_view_copy(ply, tmp_path / "clean.sog", "st", run=bad)
        assert (tmp_path / "clean.sog").read_bytes() == published

    def timeout(cmd, **kwargs):
        raise subprocess.TimeoutExpired(cmd, 1)

    with pytest.raises(ViewCopyError, match="ran past"):
        make_view_copy(ply, tmp_path / "clean.sog", "st", run=timeout)


def test_report_never_raises_and_drops_a_stale_copy(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ply = tmp_path / "clean.ply"
    write_splat(ply, grid_splat())
    stale = write_sog(tmp_path / "clean.sog")
    monkeypatch.delenv("REVENANT_SPLAT_TRANSFORM", raising=False)
    monkeypatch.setattr("pipeline.splat_view.find_binary", lambda: None)
    assert "not installed" in view_copy_report(ply)["skipped"]
    assert not stale.exists()
    assert "code 1" in view_copy_report(ply, "st", run=fake_cli(code=1))["error"]
    assert view_copy_report(ply, "st", run=fake_cli())["splats"] == 3


def test_find_binary_prefers_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    assert find_binary({"REVENANT_SPLAT_TRANSFORM": "/x/splat-transform"}) == "/x/splat-transform"


def test_real_splat_transform_writes_a_sog(tmp_path: Path) -> None:
    binary = find_binary()
    if not binary:
        pytest.skip("splat-transform is not installed here")
    ply = tmp_path / "clean.ply"
    write_splat(ply, grid_splat())
    out = make_view_copy(ply, tmp_path / "clean.sog", binary)
    assert out["splats"] == len(grid_splat().positions) and out["bytes"] < out["ply_bytes"]
