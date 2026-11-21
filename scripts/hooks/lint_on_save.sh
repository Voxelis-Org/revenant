#!/usr/bin/env bash
# Hook lint-on-save: ruff --fix and ruff format on one saved .py file.
# Usage: lint_on_save.sh [file]. Without a usable argument the path is read from the event JSON.
set -uo pipefail
# shellcheck source=scripts/hooks/_common.sh
source "$(dirname "$0")/_common.sh"
cd "$REPO_ROOT" || exit 0

event="$(read_event)"
file="${1:-}"
if [ -z "$file" ] || [[ "$file" == *"{{"* ]]; then # template not filled in: use the event
  file="$(jq -r '.tool_input.path // .tool_input.file_path // .file_path // .path // empty' <<<"$event" 2>/dev/null)"
fi

if [ -z "$file" ] || [[ "$file" != *.py ]] || [ ! -f "$file" ]; then
  hook_log lint-on-save "skipped (no .py file: '${file:-none}')"
  exit 0
fi

uv run --quiet ruff check --fix --quiet "$file"
check_status=$?
uv run --quiet ruff format --quiet "$file"
format_status=$?
hook_log lint-on-save "ran on $file (check=$check_status format=$format_status)"

# Unfixable lint is shown as the hook's warning; formatting problems are not an error.
[ "$format_status" -eq 0 ] || exit "$format_status"
exit "$check_status"
