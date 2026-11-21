"""Local preview of commits in outputs/: python scripts/view.py [--port 8765]

A developer preview, not the web app (build order step 4). It serves on 127.0.0.1 only:
  /                       the commits under outputs/ that have a report.json
  /c/<commit>             viewer: the trained splat (splat/clean.ply) when there is one,
                          else the camera solve (sparse points and camera centres)
  /d/<older>__<newer>     the diff of two commits (outputs/_diffs/), or why there is none
  /api/<commit>/report    report.json
  /api/<commit>/sparse    scene/sparse/0 as JSON (points subsampled to 60,000)
  /files/<commit>/<path>  a file under outputs/<commit>/ (scene/images/*, splat/*.ply)

Commit names are checked against the Commit_Name pattern and file paths must stay inside
the commit's folder. The page loads three.js and GaussianSplats3D from jsDelivr.
"""

from __future__ import annotations

import argparse
import json
import mimetypes
import re
import shutil
import sys
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pipeline.colmap_io import read_model  # noqa: E402
from pipeline.fsutil import inside  # noqa: E402
from pipeline.paths import COMMIT_NAME, DIFFS_FOLDER, outputs_root  # noqa: E402

DIFF_ID = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}__[a-z0-9][a-z0-9_-]{0,63}$")
STEPS = ("frames", "cameras", "train", "clean", "check")
from pipeline.scene import camera_centres, quat_to_rotation  # noqa: E402

MAX_POINTS = 60_000
PAGE = (Path(__file__).with_name("viewer.html")).read_text


def commits(root: Path) -> list[dict]:
    out = []
    for d in sorted(root.iterdir()) if root.is_dir() else []:
        rep = d / "report.json"
        if COMMIT_NAME.match(d.name) and rep.is_file():
            try:
                r = json.loads(rep.read_text())
            except ValueError:
                continue
            out.append({"name": d.name, "status": r.get("status"), "has_splat": (d / "splat/clean.ply").is_file()})
    return out


def diffs(root: Path) -> list[dict]:
    out = []
    folder = root / DIFFS_FOLDER
    for d in sorted(folder.iterdir()) if folder.is_dir() else []:
        rep = d / "report.json"
        if DIFF_ID.match(d.name) and rep.is_file():
            try:
                r = json.loads(rep.read_text())
            except ValueError:
                continue
            out.append({"id": d.name, "older": r.get("older"), "newer": r.get("newer"), "status": r.get("status")})
    return out


def report_json(commit_dir: Path) -> dict:
    """report.json with step seconds filled from reports/<step>.json for reused steps."""
    r = json.loads((commit_dir / "report.json").read_text())
    for step in STEPS:
        rec = (r.get("steps") or {}).get(step) or {}
        f = commit_dir / "reports" / f"{step}.json"
        if rec.get("seconds") is None and f.is_file():
            try:
                rec["seconds"] = json.loads(f.read_text()).get("seconds")
                rec["from_earlier_run"] = True
            except ValueError:
                pass
        r.setdefault("steps", {})[step] = rec
    loss = None
    f = commit_dir / "reports" / "train.json"
    if f.is_file():
        try:
            loss = json.loads(f.read_text()).get("counts", {}).get("loss_log")
        except ValueError:
            pass
    r["loss_log"] = loss
    f = commit_dir / "reports" / "cameras.json"
    try:
        r["dropped_names"] = json.loads(f.read_text())["counts"]["solve_check"]["dropped_names"]
    except (OSError, ValueError, KeyError, TypeError):
        r["dropped_names"] = None
    return r


def sparse_json(commit_dir: Path) -> dict:
    model = read_model(commit_dir / "scene" / "sparse" / "0")
    xyz, rgb = model.points3d.xyz, model.points3d.rgb
    if len(xyz) > MAX_POINTS:
        keep = np.random.default_rng(0).choice(len(xyz), MAX_POINTS, replace=False)
        xyz, rgb = xyz[keep], rgb[keep]
    im = model.images
    w2c = np.tile(np.eye(4), (len(im.ids), 1, 1))
    w2c[:, :3, :3] = quat_to_rotation(im.qvec)
    w2c[:, :3, 3] = im.tvec
    centres = camera_centres(w2c)
    forward = w2c[:, 2, :3]  # camera +z in world coordinates (row 2 of R)
    order = np.argsort(im.names)
    return {
        "points": np.round(xyz, 4).ravel().tolist(),
        "colors": rgb.ravel().tolist(),
        "cameras": np.round(centres[order], 4).ravel().tolist(),
        "forward": np.round(forward[order], 4).ravel().tolist(),
        "names": [im.names[i] for i in order],
        "total_points": int(len(model.points3d.xyz)),
    }


class Handler(BaseHTTPRequestHandler):
    root: Path = outputs_root()

    def log_message(self, fmt: str, *args: object) -> None:  # quiet: one line per error only
        if args and str(args[1])[:1] in "45":
            super().log_message(fmt, *args)

    def send_bytes(self, body: bytes, ctype: str, status: int = 200) -> None:
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def send_json(self, obj: object) -> None:
        self.send_bytes(json.dumps(obj).encode(), "application/json")

    def send_file(self, target: Path) -> None:
        ctype = mimetypes.guess_type(target.name)[0] or "application/octet-stream"
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(target.stat().st_size))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        with target.open("rb") as f:
            shutil.copyfileobj(f, self.wfile, 1 << 20)

    def diff_dir(self, diff_id: str) -> Path | None:
        d = self.root / DIFFS_FOLDER / diff_id
        return d if DIFF_ID.match(diff_id) and (d / "report.json").is_file() else None

    def commit_dir(self, name: str) -> Path | None:
        d = self.root / name
        return d if COMMIT_NAME.match(name) and d.is_dir() else None

    def do_GET(self) -> None:  # noqa: N802 (http.server API)
        parts = [unquote(p) for p in self.path.split("?")[0].split("/") if p]
        try:
            if not parts:
                return self.send_bytes(PAGE().encode(), "text/html; charset=utf-8")
            if parts == ["api", "commits"]:
                return self.send_json(commits(self.root))
            if parts == ["api", "diffs"]:
                return self.send_json(diffs(self.root))
            if len(parts) == 2 and parts[0] in ("c", "d"):
                ok = self.commit_dir(parts[1]) if parts[0] == "c" else self.diff_dir(parts[1])
                if ok:
                    return self.send_bytes(PAGE().encode(), "text/html; charset=utf-8")
            if len(parts) == 3 and parts[0] == "api" and parts[1] == "diff" and (d := self.diff_dir(parts[2])):
                return self.send_bytes((d / "report.json").read_bytes(), "application/json")
            if len(parts) == 3 and parts[0] == "dfiles" and (d := self.diff_dir(parts[1])):
                if parts[2] in ("diff.ply", "newer_aligned.ply", "older_shown.ply") and (d / parts[2]).is_file():
                    return self.send_file(d / parts[2])
            if len(parts) == 3 and parts[0] == "api" and (d := self.commit_dir(parts[1])):
                if parts[2] == "report":
                    return self.send_json(report_json(d))
                if parts[2] == "sparse":
                    return self.send_json(sparse_json(d))
            if len(parts) >= 3 and parts[0] == "files" and (d := self.commit_dir(parts[1])):
                target = d.joinpath(*parts[2:])
                try:
                    target = inside(d, target)
                except ValueError:
                    return self.send_bytes(b"forbidden", "text/plain", HTTPStatus.FORBIDDEN)
                if target.is_file():
                    return self.send_file(target)
            self.send_bytes(b"not found", "text/plain", HTTPStatus.NOT_FOUND)
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as exc:  # a preview server: report and keep serving
            self.send_bytes(f"error: {type(exc).__name__}: {exc}".encode(), "text/plain", 500)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"Revenant preview on http://127.0.0.1:{args.port}/ (outputs: {Handler.root})", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
