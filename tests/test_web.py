"""The web app's files (web/, docs/web.md) as `revenant serve` sends them.

The WSGI app is called directly with hand-built environs, as in test_api_app.py: no socket, no
browser, no network. The live viewer's behaviour runs under Node in test_viewer_live.py (tests/js/).
"""

from __future__ import annotations

import io
import json
import re
from html.parser import HTMLParser
from pathlib import Path
from wsgiref.util import setup_testing_defaults

import pytest
from PIL import Image

from api.app import make_app

WEB = Path(__file__).resolve().parents[1] / "web"
JSDELIVR = re.compile(r"https://cdn\.jsdelivr\.net/npm/(?P<package>(?:@[^/@]+/)?[^/@]+)@(?P<version>[^/]+)/")
EXACT_VERSION = re.compile(r"[0-9]+\.[0-9]+\.[0-9]+")
# Spark 2.4.0 (2026-10-20) needs three >= 0.180.0; it reads the PLYs and their SOG viewing copies (T19).
IMPORT_MAP = {
    "three": "https://cdn.jsdelivr.net/npm/three@0.180.0/build/three.module.js",
    "three/addons/": "https://cdn.jsdelivr.net/npm/three@0.180.0/examples/jsm/",
    "@sparkjsdev/spark": "https://cdn.jsdelivr.net/npm/@sparkjsdev/spark@2.4.0/dist/spark.module.min.js",
}


class NoJobs:
    """The few JobQueue methods the app could call for web pages; nothing is ever submitted."""

    approved = False

    def jobs_left(self) -> int:
        return 0

    def latest_for(self, commit: str) -> None:
        return None

    def list(self, limit: int = 50) -> list[dict]:
        return []


class Page(HTMLParser):
    """The scripts and links of an HTML page."""

    def __init__(self) -> None:
        super().__init__()
        self.scripts: list[dict[str, str | None]] = []
        self.links: list[dict[str, str | None]] = []
        self.import_maps: list[str] = []
        self._in_import_map = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        a = dict(attrs)
        if tag == "script":
            self.scripts.append(a)
            if a.get("type") == "importmap":
                self._in_import_map = True
                self.import_maps.append("")
        elif tag == "link":
            self.links.append(a)

    def handle_endtag(self, tag: str) -> None:
        if tag == "script":
            self._in_import_map = False

    def handle_data(self, data: str) -> None:
        if self._in_import_map:
            self.import_maps[-1] += data


def get(app, path: str) -> tuple[int, dict[str, str], bytes]:
    environ: dict = {"REQUEST_METHOD": "GET", "SCRIPT_NAME": "", "PATH_INFO": path, "QUERY_STRING": ""}
    environ["HTTP_HOST"] = "127.0.0.1:8780"
    environ["wsgi.input"] = io.BytesIO(b"")
    environ["wsgi.errors"] = io.StringIO()
    setup_testing_defaults(environ)
    seen: dict = {}

    def start_response(status: str, headers: list[tuple[str, str]], exc_info: object = None) -> None:
        seen["status"], seen["headers"] = status, dict(headers)

    result = app(environ, start_response)
    try:
        body = b"".join(result)
    finally:
        if hasattr(result, "close"):
            result.close()
    return int(seen["status"].split()[0]), seen["headers"], body


@pytest.fixture
def app(tmp_path: Path):
    return make_app(tmp_path / "outputs", NoJobs(), web_dir=WEB)


@pytest.fixture
def page() -> Page:
    parsed = Page()
    parsed.feed((WEB / "index.html").read_text(encoding="utf-8"))
    return parsed


@pytest.mark.parametrize(
    "path", ["/", "/p/desk", "/p/desk/", "/c/test2-a", "/d/a/b", "/j/j-20261123-101500-abcdef", "/jobs", "/nope"]
)
def test_app_routes_answer_index_html(app, path: str) -> None:
    status, headers, body = get(app, path)
    assert status == 200, path
    assert headers["Content-Type"].startswith("text/html")
    assert body == (WEB / "index.html").read_bytes()


@pytest.mark.parametrize(
    ("path", "kind"),
    [
        ("/app.js", "javascript"),
        ("/api.js", "javascript"),
        ("/style.css", "text/css"),
        ("/review/index.html", "text/html"),
        ("/review/review.js", "javascript"),
        ("/review/review.css", "text/css"),
    ],
)
def test_assets_have_their_content_types(app, path: str, kind: str) -> None:
    status, headers, body = get(app, path)
    assert status == 200 and body == (WEB / path.lstrip("/")).read_bytes()
    assert kind in headers["Content-Type"]


def test_a_missing_file_is_404(app) -> None:
    status, headers, body = get(app, "/nope.js")
    assert status == 404
    assert json.loads(body)["error"]["code"] == "not_found"


def test_demo_and_its_local_resources_are_served(app) -> None:
    status, headers, body = get(app, "/demo/index.html")
    assert status == 200 and headers["Content-Type"].startswith("text/html")
    page = Page()
    page.feed(body.decode("utf-8"))
    # the homepage draws the desk diff with Spark (home.js), with the web app's import map
    assert [script.get("src") for script in page.scripts if script.get("src")] == ["./home.js"]
    assert json.loads(page.import_maps[0])["imports"] == IMPORT_MAP
    hrefs = {link.get("href") for link in page.links}
    assert hrefs == {
        "./demo.css",
        "./home.css",
        "./3d/navigation.css",
        "./favicon.ico",
        "./favicon.svg",
        "./apple-touch-icon.png",
    }
    for href in hrefs:
        assert get(app, "/demo/" + href.removeprefix("./"))[0] == 200, href
    status, headers, _ = get(app, "/demo/favicon.svg")
    assert headers["Content-Type"].startswith("image/svg+xml")
    assert get(app, "/demo/wipe.js")[0] == 200  # still used by the review page
    status, headers, body = get(app, "/demo/assets/desk-diff-redacted.jpg")
    assert status == 200 and headers["Content-Type"] == "image/jpeg"
    with Image.open(io.BytesIO(body)) as render:
        assert render.width >= 640
        render.verify()
    status, headers, body = get(app, "/demo/assets/desk-preview.webp")
    assert status == 200 and headers["Content-Type"] == "image/webp"
    with Image.open(io.BytesIO(body)) as preview:
        assert preview.width >= 1280 and len(body) < 150_000
        preview.verify()


def test_demo_ships_only_reviewed_media() -> None:
    """Only reviewed renders, splats and brand assets belong in the demo."""
    demo = WEB / "demo"
    media = sorted(
        p.relative_to(demo).as_posix()
        for p in demo.rglob("*")
        if p.suffix.lower() in {".webp", ".png", ".jpg", ".jpeg", ".splat", ".ply", ".mp4"}
    )
    assert media == [
        "3d/assets/desk-diff-redacted.splat",
        "apple-touch-icon.png",
        "assets/bedroom-diff.png",
        "assets/desk-diff-redacted.jpg",
        "assets/desk-preview.webp",
    ]
    # Only the two public viewers' SOG layers are bundled.
    assert {p.relative_to(demo).as_posix() for p in demo.rglob("*.sog")} == {
        f"{place}/{layer}.sog" for place in ("live", "bedroom") for layer in ("after", "before", "diff")
    }


def test_logo_and_favicons_on_every_page() -> None:
    """One logo (docs/assets/brand), the same favicon links on the demo, 3D, review and app pages."""
    brand = WEB.parent / "docs" / "assets" / "brand"
    assert (WEB / "demo" / "favicon.svg").read_bytes() == (brand / "revenant-mark.svg").read_bytes()
    for name in ("favicon.ico", "apple-touch-icon.png"):
        assert (WEB / "demo" / name).stat().st_size > 0
    pages = {
        WEB / "demo" / "index.html": "./",
        WEB / "demo" / "3d" / "index.html": "../",
        WEB / "demo" / "showcase" / "index.html": "../",
        WEB / "review" / "index.html": "/demo/",
        WEB / "index.html": "/demo/",
    }
    for page, prefix in pages.items():
        html = page.read_text()
        assert f'<link rel="icon" href="{prefix}favicon.svg" type="image/svg+xml">' in html, page
        assert f'<link rel="icon" href="{prefix}favicon.ico" sizes="32x32">' in html, page
        assert f'<link rel="apple-touch-icon" href="{prefix}apple-touch-icon.png">' in html, page
        assert f'<img class="mark" src="{prefix}favicon.svg" alt="" aria-hidden="true"' in html, page


def test_import_map_pins_exact_versions(page: Page) -> None:
    assert len(page.import_maps) == 1
    imports = json.loads(page.import_maps[0])["imports"]
    assert imports == IMPORT_MAP
    for url in imports.values():
        assert "@latest" not in url
        match = JSDELIVR.match(url)
        assert match is not None, url
        assert EXACT_VERSION.fullmatch(match["version"]), url


def test_import_map_comes_before_every_module_script(page: Page) -> None:
    kinds = [s.get("type") for s in page.scripts]
    assert kinds.index("importmap") < kinds.index("module")


def test_scripts_and_styles_are_absolute_paths_that_exist(page: Page) -> None:
    refs = [s["src"] for s in page.scripts if s.get("src")] + [link["href"] for link in page.links if link.get("href")]
    assert "/app.js" in refs and "/style.css" in refs and "/viewer.css" in refs
    for ref in refs:
        assert ref.startswith("/") and not ref.startswith("//"), ref  # pages live at nested paths
        assert (WEB / ref.lstrip("/")).is_file(), f"index.html references {ref}, which is not in web/"
    module = [s for s in page.scripts if s.get("src") == "/app.js"]
    assert module and module[0].get("type") == "module"


def test_app_imports_exist_and_the_viewer_loads_lazily() -> None:
    source = (WEB / "app.js").read_text(encoding="utf-8")
    static = re.findall(r"""^import\s[^;]*?from\s+["']([^"']+)["']""", source, flags=re.M)
    assert "/api.js" in static
    for ref in static:
        assert ref.startswith("/") and (WEB / ref.lstrip("/")).is_file(), ref
    assert "/viewer.js" not in static  # a static import would break every page when three.js fails to load
    assert 'import("/viewer.js")' in source


def test_web_doc_is_short() -> None:
    doc = Path(__file__).resolve().parents[1] / "docs" / "web.md"
    lines = doc.read_text(encoding="utf-8").splitlines()
    assert 0 < len(lines) < 40


def test_viewer_prefers_the_sog_copy_with_the_ply_as_fallback() -> None:
    """T19: the viewer draws splat/clean.sog and the diff's .sog copies when the API offers them
    (has_view, view_files), and the PLY when it does not, or when the copy fails to load."""
    source = (WEB / "viewer.js").read_text()
    assert 'import("@sparkjsdev/spark")' in source and "gaussian-splats-3d" not in source
    assert '"splat/clean.sog"' in source and "has_view" in source and "view_files" in source
    assert "first.copy" in source  # the PLY after a failed copy
