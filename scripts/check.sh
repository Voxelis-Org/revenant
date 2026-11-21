#!/usr/bin/env bash
# Lint and test. Run before every commit: scripts/check.sh
set -euo pipefail
cd "$(dirname "$0")/.."

uv run ruff check .
uv run ruff format --check .

# pytest exits 5 when it collects no tests (true until the pipeline exists).
set +e
uv run pytest -q
status=$?
set -e
if [ "$status" -eq 5 ]; then
  echo "pytest: no tests collected yet"
  exit 0
fi
exit "$status"
