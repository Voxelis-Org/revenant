#!/usr/bin/env bash
# Shared helpers for the Kiro hook scripts. Source it; do not run it.
# Every hook appends one line to outputs/hooks.log (git-ignored) so you can see what fired.

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
HOOK_LOG="${REVENANT_HOOK_LOG:-$REPO_ROOT/outputs/hooks.log}"

hook_log() { # hook_log <hook-name> <message...>
  local name="$1"
  shift
  mkdir -p "$(dirname "$HOOK_LOG")"
  printf '%s %s %s\n' "$(date '+%Y-%m-%dT%H:%M:%S')" "$name" "$*" >>"$HOOK_LOG"
}

read_event() { # the event JSON Kiro sends on stdin; empty when run by hand
  if [ -t 0 ]; then
    printf ''
  else
    cat
  fi
}
