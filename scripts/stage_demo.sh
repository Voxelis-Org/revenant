#!/usr/bin/env bash
# Copy the reviewed public demo into one folder: an allow-list, never all of web/demo.
# Used by scripts/deploy_demo.sh (Cloudflare, revenant.voxelis.in) and the Publish demo workflow
# (GitHub Pages). Usage: scripts/stage_demo.sh <empty or new folder>
set -euo pipefail

out="${1:?usage: scripts/stage_demo.sh <folder>}"
repo="$(cd "$(dirname "$0")/.." && pwd)"
if [[ -e "$out" ]] && [[ -n "$(ls -A "$out")" ]]; then
  echo "refusing to stage into non-empty $out" >&2
  exit 1
fi
mkdir -p "$out/assets" "$out/3d/assets" "$out/live" "$out/showcase" "$out/bedroom"
cd "$repo"
cp web/demo/index.html web/demo/demo.css web/demo/home.css web/demo/home.js web/demo/favicon.svg \
  web/demo/favicon.ico web/demo/apple-touch-icon.png "$out/"
cp web/demo/assets/bedroom-diff.png web/demo/assets/desk-diff-redacted.jpg \
  web/demo/assets/desk-preview.webp "$out/assets/"
cp web/demo/showcase/index.html web/demo/showcase/showcase.css "$out/showcase/"
cp web/demo/3d/index.html web/demo/3d/viewer.css web/demo/3d/viewer.js \
  web/demo/3d/navigation.css web/demo/3d/navigation.js "$out/3d/"
cp web/demo/3d/assets/desk-diff-redacted.splat web/demo/3d/assets/desk-scene.json \
  web/demo/3d/assets/desk-regions.json "$out/3d/assets/"
# The desk diff on the homepage (scripts/export_home_demo.py).
cp web/demo/live/diff.sog web/demo/live/before.sog web/demo/live/after.sog \
  web/demo/live/scene.json web/demo/live/regions.json "$out/live/"
# The bedroom diff on the Showcase page (scripts/export_home_demo.py --bedroom).
cp web/demo/bedroom/diff.sog web/demo/bedroom/before.sog web/demo/bedroom/after.sog \
  web/demo/bedroom/scene.json web/demo/bedroom/regions.json "$out/bedroom/"
# Cloudflare reads _headers; GitHub Pages serves it as a harmless extra file.
cp deploy/cloudflare/_headers "$out/"
