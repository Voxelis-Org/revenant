"""Render Revenant's logo files from the two source SVGs in docs/assets/brand/.

    DYLD_FALLBACK_LIBRARY_PATH=/opt/homebrew/lib uv run --with cairosvg python scripts/render_brand.py

(The library path is only needed on macOS with Homebrew's cairo.) Writes:

- web/demo/favicon.svg                the mark, a copy of revenant-mark.svg
- web/demo/favicon.ico                ICO fallback of the mark (16, 32, 48 px)
- web/demo/apple-touch-icon.png       180 px, revenant-icon.svg's dark tile as a full square
- docs/assets/brand/social-preview.png  1280 x 640 GitHub social preview
- docs/assets/brand/revenant-avatar-500.png  500 px, the same full square, for an organisation avatar
"""

from __future__ import annotations

import io
import re
import shutil
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
BRAND = REPO / "docs" / "assets" / "brand"
DEMO = REPO / "web" / "demo"
MARK = BRAND / "revenant-mark.svg"
ICON = BRAND / "revenant-icon.svg"

BG = "#141211"  # the site background (web/demo/demo.css --bg)
GLOW = "#2a1c18"
TEXT = "#fff6ed"
SOFT = "#c5b5ad"
SANS = "Helvetica Neue, Helvetica, Arial, sans-serif"


def _inner(svg: str) -> str:
    """The drawing inside a 64 x 64 <svg> element."""
    return re.sub(r"^<svg[^>]*>|</svg>\s*$", "", svg.strip())


def social_preview_svg(mark: str) -> str:
    size = 300  # the mark's 64-unit box, drawn at this many pixels
    left, top = 180, (640 - size) // 2
    scale = size / 64
    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="1280" height="640" viewBox="0 0 1280 640">
<defs><radialGradient id="glow" cx="22%" cy="8%" r="70%">
  <stop offset="0" stop-color="{GLOW}"/><stop offset="1" stop-color="{BG}"/></radialGradient></defs>
<rect width="1280" height="640" fill="{BG}"/>
<rect width="1280" height="640" fill="url(#glow)"/>
<g transform="translate({left} {top}) scale({scale})">{_inner(mark)}</g>
<text x="{left + size + 20}" y="350" fill="{TEXT}" font-family="{SANS}" font-size="132"
  font-weight="500" letter-spacing="-4">Revenant</text>
<text x="{left + size + 26}" y="424" fill="{SOFT}" font-family="{SANS}" font-size="44"
  letter-spacing="-0.5">git for places</text>
</svg>"""


def main() -> None:
    import cairosvg
    from PIL import Image

    mark, icon = MARK.read_text(), ICON.read_text()
    # iOS and GitHub round the corners themselves, so those two get a full-bleed square tile.
    square = icon.replace('rx="14" fill="#1c1816" stroke="#3c302c"', 'fill="#1c1816"')
    assert square != icon, "revenant-icon.svg no longer has the expected tile"
    shutil.copyfile(MARK, DEMO / "favicon.svg")

    def png(svg: str, width: int, height: int | None = None) -> bytes:
        return cairosvg.svg2png(bytestring=svg.encode(), output_width=width, output_height=height or width)

    (DEMO / "apple-touch-icon.png").write_bytes(png(square, 180))
    big = Image.open(io.BytesIO(png(mark, 256)))
    big.save(DEMO / "favicon.ico", sizes=[(16, 16), (32, 32), (48, 48)])
    (BRAND / "revenant-avatar-500.png").write_bytes(png(square, 500))
    (BRAND / "social-preview.png").write_bytes(png(social_preview_svg(mark), 1280, 640))
    for name in ("favicon.svg", "favicon.ico", "apple-touch-icon.png"):
        print(DEMO / name)
    for name in ("revenant-avatar-500.png", "social-preview.png"):
        print(BRAND / name)


if __name__ == "__main__":
    main()
