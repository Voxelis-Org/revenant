"""The public demo's 3D page (web/demo/3d/) and the helpers of scripts/export_web_splat.py.

Static checks only: no browser, no network, no Modal. GitHub Pages serves web/demo under a
subpath, so every local reference must be relative. The .splat files may be replaced by the
reviewed SuperSplat exports, so only their shape is checked, never their content.
"""

from __future__ import annotations

import base64
import hashlib
import importlib.util
import json
import re
import subprocess
from html.parser import HTMLParser
from pathlib import Path

import numpy as np
import pytest

from pipeline.web_splat import ROW_BYTES

REPO = Path(__file__).resolve().parents[1]
PAGE = REPO / "web" / "demo" / "3d"
ASSETS = PAGE / "assets"
IMPORT_MAP = {
    "three": "https://cdn.jsdelivr.net/npm/three@0.170.0/build/three.module.js",
    "three/addons/": "https://cdn.jsdelivr.net/npm/three@0.170.0/examples/jsm/",
    "@mkkellogg/gaussian-splats-3d": (
        "https://cdn.jsdelivr.net/npm/@mkkellogg/gaussian-splats-3d@0.4.7/build/gaussian-splats-3d.module.js"
    ),
}
SPLATS = ("desk-diff-redacted.splat",)  # the reviewed SuperSplat export; Before / After are not published
# The download budget for GitHub Pages: ~24 MB asked (2026-11-29), with room.
MAX_TOTAL_BYTES = 30_000_000


class Refs(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.refs: list[str] = []
        self.import_maps: list[str] = []
        self._map = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        a = dict(attrs)
        self.refs += [v for k, v in a.items() if k in ("src", "href") and v]
        if tag == "script" and a.get("type") == "importmap":
            self._map = True
            self.import_maps.append("")

    def handle_endtag(self, tag: str) -> None:
        if tag == "script":
            self._map = False

    def handle_data(self, data: str) -> None:
        if self._map:
            self.import_maps[-1] += data


@pytest.fixture(scope="module")
def page() -> Refs:
    refs = Refs()
    refs.feed((PAGE / "index.html").read_text())
    return refs


def test_import_map_is_the_web_apps_pinned_one(page: Refs) -> None:
    assert len(page.import_maps) == 1
    assert json.loads(page.import_maps[0]) == {"imports": IMPORT_MAP}


def test_local_references_are_relative_and_exist(page: Refs) -> None:
    local = [r for r in page.refs if not r.startswith(("https://", "#"))]
    assert "../index.html" in local
    for ref in local:
        assert not ref.startswith("/"), f"{ref} is absolute; Pages serves the demo under a subpath"
        assert (PAGE / ref).resolve().is_file(), ref


def test_pages_workflow_includes_the_shared_navigation() -> None:
    workflow = (REPO / ".github" / "workflows" / "publish-demo.yml").read_text()
    assert 'scripts/stage_demo.sh "$RUNNER_TEMP/revenant-demo"' in workflow
    stage = (REPO / "scripts" / "stage_demo.sh").read_text()
    for name in ("navigation.js", "navigation.css"):
        assert (PAGE / name).is_file()
        assert f"web/demo/3d/{name}" in stage


def test_stage_demo_copies_only_the_reviewed_files(tmp_path: Path) -> None:
    out = tmp_path / "site"
    subprocess.run([str(REPO / "scripts" / "stage_demo.sh"), str(out)], check=True)
    staged = sorted(str(f.relative_to(out)) for f in out.rglob("*") if f.is_file())
    assert staged == [
        "3d/assets/desk-diff-redacted.splat",
        "3d/assets/desk-regions.json",
        "3d/assets/desk-scene.json",
        "3d/index.html",
        "3d/navigation.css",
        "3d/navigation.js",
        "3d/viewer.css",
        "3d/viewer.js",
        "_headers",
        "apple-touch-icon.png",
        "assets/bedroom-diff.png",
        "assets/desk-diff-redacted.jpg",
        "assets/desk-preview.webp",
        "bedroom/after.sog",
        "bedroom/before.sog",
        "bedroom/diff.sog",
        "bedroom/regions.json",
        "bedroom/scene.json",
        "demo.css",
        "favicon.ico",
        "favicon.svg",
        "home.css",
        "home.js",
        "index.html",
        "live/after.sog",
        "live/before.sog",
        "live/diff.sog",
        "live/regions.json",
        "live/scene.json",
        "showcase/index.html",
        "showcase/showcase.css",
    ]
    (tmp_path / "busy").mkdir()
    (tmp_path / "busy" / "x").write_text("x")
    refused = subprocess.run([str(REPO / "scripts" / "stage_demo.sh"), str(tmp_path / "busy")])
    assert refused.returncode != 0


def test_cloudflare_csp_allows_the_import_map_and_the_renderer() -> None:
    html = (PAGE / "index.html").read_text()
    body = re.search(r'<script type="importmap">(.*?)</script>', html, re.S)
    assert body is not None
    digest = base64.b64encode(hashlib.sha256(body.group(1).encode()).digest()).decode()
    headers = (REPO / "deploy" / "cloudflare" / "_headers").read_text()
    csp = next(line for line in headers.splitlines() if "Content-Security-Policy:" in line)
    script_src = re.search(r"script-src ([^;]+);", csp)
    assert script_src is not None
    # Editing the import map changes its hash; update _headers too, or the live 3D page breaks.
    assert f"'sha256-{digest}'" in script_src.group(1)
    for url in IMPORT_MAP.values():
        assert url.startswith("https://cdn.jsdelivr.net/")
    assert "https://cdn.jsdelivr.net" in script_src.group(1)
    assert "worker-src 'self' blob:" in csp  # the splat sorter runs in a blob worker


def test_cloudflare_worker_serves_the_staged_site_on_revenant_voxelis_in() -> None:
    config = (REPO / "deploy" / "cloudflare" / "wrangler.jsonc").read_text()
    assert '"name": "revenant"' in config
    assert '"directory": "../../dist/demo-site"' in config
    assert '{ "pattern": "revenant.voxelis.in", "custom_domain": true }' in config
    assert 'site="$repo/dist/demo-site"' in (REPO / "scripts" / "deploy_demo.sh").read_text()


def test_viewer_loads_only_relative_assets_that_exist() -> None:
    js = (PAGE / "viewer.js").read_text()
    assert 'const ASSETS = "./assets/";' in js
    named = set(re.findall(r'"(desk-[a-z]+\.json)"', js))
    assert named == {"desk-scene.json", "desk-regions.json"}
    for name in named:
        assert (ASSETS / name).is_file(), name
    # splats are named only through desk-scene.json, and only reviewed (-redacted) ones load
    assert "`desk-${mode}-redacted.splat`" in js
    files = json.loads((ASSETS / "desk-scene.json").read_text())["files"]
    assert {v["file"] for v in files.values()} == set(SPLATS)
    for mode, entry in files.items():
        assert entry["file"] == f"desk-{mode}-redacted.splat"
        assert (ASSETS / entry["file"]).stat().st_size == entry["bytes"] == entry["gaussians"] * ROW_BYTES
    assert "sharedMemoryForWorkers: false" in js  # Pages sends no COOP / COEP headers
    assert "SceneFormat.Splat" in js
    assert not re.search(r"""fetch\(\s*["'`]/""", js)


def test_splat_files_are_whole_rows_within_the_budget() -> None:
    sizes = [(ASSETS / name).stat().st_size for name in SPLATS]
    assert all(size > 0 and size % ROW_BYTES == 0 for size in sizes), sizes
    assert sum(sizes) <= MAX_TOTAL_BYTES


def test_regions_and_scene_json() -> None:
    regions = json.loads((ASSETS / "desk-regions.json").read_text())["regions"]
    assert [r["kind"] for r in regions] == ["removed", "removed", "removed", "added"]
    assert {r["label"] for r in regions[:3]} == {"Oil bottle", "Booklet", "MOTI box"}
    assert regions[3]["label"] == "Face-wash box (moved)"  # it was moved between the videos
    for r in regions:
        assert len(r["centre"]) == len(r["size"]) == 3
        assert all(lo <= c <= hi for lo, c, hi in zip(r["box_min"], r["centre"], r["box_max"], strict=True))
    scene = json.loads((ASSETS / "desk-scene.json").read_text())
    assert abs(np.linalg.norm(scene["up"]) - 1) < 1e-3
    assert [v["image"] for v in scene["viewpoints"]] == ["000606.jpg", "000087.jpg"]
    assert scene["run"]["older_run"] == "20261121-083315-a0a434"


def test_page_copy_is_honest() -> None:
    html = (PAGE / "index.html").read_text()
    for phrase in ("November 21, 2026", "two phone videos"):
        assert phrase.lower() in html.lower(), phrase


# --- scripts/export_web_splat.py helpers ---------------------------------------------------------


@pytest.fixture(scope="module")
def script():
    spec = importlib.util.spec_from_file_location("export_web_splat", REPO / "scripts" / "export_web_splat.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _camera(up: np.ndarray, yaw: float, pitch: float, roll: float) -> np.ndarray:
    """A world-to-camera matrix (COLMAP axes: x right, y down, z forward) for a camera turned by
    `yaw` about `up`, tilted by `pitch` (negative looks down) and rolled by `roll` about its axis."""
    a = np.cross(up, [1.0, 0.0, 0.0])
    a /= np.linalg.norm(a)
    b = np.cross(up, a)
    forward = np.cos(pitch) * (np.cos(yaw) * a + np.sin(yaw) * b) + np.sin(pitch) * up
    right = np.cross(forward, up)
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    right, down = np.cos(roll) * right + np.sin(roll) * down, -np.sin(roll) * right + np.cos(roll) * down
    m = np.eye(4)
    m[:3, :3] = np.stack([right, down, forward])
    return m


def test_world_up_recovers_up_from_nearly_roll_free_cameras(script) -> None:
    rng = np.random.default_rng(0)
    up = np.array([0.3, -0.8, 0.52])
    up /= np.linalg.norm(up)
    w2c = np.array(
        [_camera(up, rng.uniform(-np.pi, np.pi), rng.uniform(-1.1, 0.2), rng.normal(0, 0.05)) for _ in range(60)]
    )
    assert np.allclose(-w2c[0, 1, :3] @ up, np.cos(np.arcsin(w2c[0, 2, :3] @ up)), atol=0.01)  # the camera's up
    got = script.world_up(w2c)
    assert np.degrees(np.arccos(np.clip(got @ up, -1, 1))) < 3


def test_regions_json_labels_only_the_known_run(script) -> None:
    diff = json.loads((REPO / "web" / "demo" / "3d" / "assets" / "desk-regions.json").read_text())
    keys = ("kind", "gaussians", "centre", "size", "box_min", "box_max")
    counts = {"regions": [{k: r[k] for k in keys} for r in diff["regions"]]}
    known = script.regions_json("test2-a", "test2-b", {"counts": counts})
    assert [r["label"] for r in known["regions"]] == [r["label"] for r in diff["regions"]]
    other = script.regions_json("room-a", "room-b", {"counts": counts})
    assert [r["label"] for r in other["regions"]] == ["Removed object"] * 3 + ["Added object"]


# --- the public desk and bedroom viewers -------------------------------------------------------

HOME = REPO / "web" / "demo"
ROOM = HOME / "live"
BEDROOM = HOME / "bedroom"
VIEWER_PAGES = (("index.html", "./live/"), ("showcase/index.html", "../bedroom/"))


@pytest.mark.parametrize("page_name", [name for name, _ in VIEWER_PAGES])
def test_public_viewer_import_map_is_allowed_by_the_cloudflare_csp(page_name: str) -> None:
    html = (HOME / page_name).read_text()
    body = re.search(r'<script type="importmap">(.*?)</script>', html, re.S)
    assert body is not None
    digest = base64.b64encode(hashlib.sha256(body.group(1).encode()).digest()).decode()
    headers = (REPO / "deploy" / "cloudflare" / "_headers").read_text()
    assert f"'sha256-{digest}'" in headers


@pytest.mark.parametrize(("page_name", "assets"), VIEWER_PAGES)
def test_public_viewer_loads_only_relative_scene_files(page_name: str, assets: str) -> None:
    page_path = HOME / page_name
    assert f'data-assets="{assets}"' in page_path.read_text()
    scene_dir = page_path.parent / assets
    js = (HOME / "home.js").read_text()
    assert "el.stage.dataset.assets" in js
    assert 'from "./3d/navigation.js"' in js
    assert not re.search(r"""fetch\(\s*["'`]/""", js)
    scene = json.loads((scene_dir / "scene.json").read_text())
    assert set(scene["files"]) == {"diff", "before", "after"}
    for entry in scene["files"].values():
        path = scene_dir / entry["file"]
        data = path.read_bytes()
        assert len(data) == entry["bytes"] < 25 << 20
        assert data.startswith(b"PK")  # SOG is a ZIP of meta.json and WebP images
        assert hashlib.sha256(data).hexdigest() == entry["sha256"]


def test_bedroom_viewer_starts_at_the_showcase_check_sheet_camera() -> None:
    html = (HOME / "showcase" / "index.html").read_text()
    # both "Open the 3D demo" buttons load their viewer in place, never navigating to the homepage
    assert set(re.findall(r'data-open-viewer aria-controls="([a-z-]+)"', html)) == {"desk-drawer", "bedroom"}
    assert 'id="bedroom" data-room-viewer' in html and 'id="desk-drawer" data-room-viewer' in html
    assert "index.html#desk-drawer" not in html
    assert 'src="../home.js"' in html
    assert set(re.findall(r'data-layer="([a-z]+)"', html)) == {"diff", "before", "after"}
    scene = json.loads((BEDROOM / "scene.json").read_text())
    assert (scene["run"]["older_run"], scene["run"]["newer_run"]) == (
        "20261203-161920-635715",
        "20261203-161920-dbee36",
    )
    assert scene["viewpoints"][0]["image"] == "002620.jpg"
    assert len(scene["viewpoints"]) >= 3
    assert len(scene["track"]) >= 20 and all(len(s["p"]) == len(s["look"]) == 3 for s in scene["track"])


def test_room_scene_and_regions_are_consistent() -> None:
    scene = json.loads((ROOM / "scene.json").read_text())
    assert scene["run"]["older"] == "desk-a-20261204" and scene["run"]["newer"] == "desk-b-20261204"
    assert abs(np.linalg.norm(scene["up"]) - 1) < 1e-3
    assert [v["label"] for v in scene["viewpoints"]][0] == "Whole drawer"
    assert len(scene["track"]) >= 20 and all(len(s["p"]) == len(s["look"]) == 3 for s in scene["track"])
    regions = json.loads((ROOM / "regions.json").read_text())["regions"]
    counts = scene["run"]["region_counts"]
    assert sum(r["kind"] == "removed" for r in regions) == counts["removed"]
    assert sum(r["kind"] == "added" for r in regions) == counts["added"]
    named = {r["label"] for r in regions if r["named"]}
    assert named == {"MOTI box", "Oil bottle", "Booklet", "Face-wash box (moved)"}
    for r in regions:
        assert all(lo <= c <= hi for lo, c, hi in zip(r["box_min"], r["centre"], r["box_max"], strict=True))
        if not r["named"]:
            assert r["label"].startswith("Unidentified")


def test_homepage_copy_names_the_run_and_its_limits() -> None:
    html = (HOME / "index.html").read_text()
    for phrase in ("ap-6ThrTnnq4rNFtTBm7jGnYu", "December 4, 2026", "desk-a-20261204", "unidentified"):
        assert phrase in html, phrase
