#!/usr/bin/env bash
# Hook summary-on-stop: record the time and `git diff --stat` in outputs/sessions.log (git-ignored)
# when a Kiro session stops, so uncommitted work is easy to spot. The public changelog,
# docs/devlog.md, is written by hand. Writes nothing to stdout and exits 0.
set -uo pipefail
# shellcheck source=scripts/hooks/_common.sh
source "$(dirname "$0")/_common.sh"
cd "$REPO_ROOT" || exit 0
read_event >/dev/null

log="${REVENANT_SESSION_LOG:-$REPO_ROOT/outputs/sessions.log}"
stat="$(git diff --stat 2>/dev/null)"
mkdir -p "$(dirname "$log")"

{
  if [ -z "$stat" ]; then
    printf -- '%s: session stopped, no tracked changes\n' "$(date '+%Y-%m-%d %H:%M')"
  else
    printf -- '%s: session stopped with uncommitted changes:\n' "$(date '+%Y-%m-%d %H:%M')"
    printf '%s\n' "$stat" | sed 's/^/    /'
  fi
} >>"$log"

hook_log summary-on-stop "appended to $log"
exit 0
