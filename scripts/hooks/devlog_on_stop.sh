#!/usr/bin/env bash
# Hook devlog-on-stop: append the date and `git diff --stat` to docs/devlog.md when the agent stops.
# Writes nothing to stdout and exits 0, so the agent is never asked to continue.
set -uo pipefail
# shellcheck source=scripts/hooks/_common.sh
source "$(dirname "$0")/_common.sh"
cd "$REPO_ROOT" || exit 0
read_event >/dev/null

devlog="${REVENANT_DEVLOG:-docs/devlog.md}"
stat="$(git diff --stat 2>/dev/null)"
mkdir -p "$(dirname "$devlog")"

{
  if [ -z "$stat" ]; then
    printf -- '- %s: agent stopped; git diff --stat: no tracked changes\n' "$(date '+%Y-%m-%d %H:%M')"
  else
    printf -- '- %s: agent stopped; git diff --stat:\n' "$(date '+%Y-%m-%d %H:%M')"
    printf '%s\n' "$stat" | sed 's/^/    /'
  fi
} >>"$devlog"

hook_log devlog-on-stop "appended to $devlog"
exit 0
