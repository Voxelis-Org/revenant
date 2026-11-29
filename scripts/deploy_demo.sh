#!/usr/bin/env bash
# Publish the reviewed demo to https://revenant.voxelis.in (Cloudflare Worker "revenant", static
# assets only, like the voxelis.in landing page). Needs `npx wrangler login` on the voxelis.in
# account; free, no Modal. Usage: scripts/deploy_demo.sh [--dry-run]
set -euo pipefail

repo="$(cd "$(dirname "$0")/.." && pwd)"
site="$repo/dist/demo-site"
rm -rf "$site"
"$repo/scripts/stage_demo.sh" "$site"
cd "$repo"
npx --yes wrangler@4.169.1 deploy --config deploy/cloudflare/wrangler.jsonc "$@"
