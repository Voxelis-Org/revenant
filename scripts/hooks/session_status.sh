#!/usr/bin/env bash
# Hook session-status: print the unchecked tasks of every .kiro/specs/*/tasks.md, at most 15 lines.
# Stdout of a SessionStart hook goes into the agent's context.
set -uo pipefail
# shellcheck source=scripts/hooks/_common.sh
source "$(dirname "$0")/_common.sh"
cd "${REVENANT_ROOT:-$REPO_ROOT}" || exit 0
read_event >/dev/null

MAX_LINES=15
lines=()
for tasks in .kiro/specs/*/tasks.md; do
  [ -f "$tasks" ] || continue
  spec="$(basename "$(dirname "$tasks")")"
  while IFS= read -r line; do
    lines+=("$spec: $(sed -E 's/^[[:space:]]*- \[ \][[:space:]]*//' <<<"$line")")
  done < <(grep -E '^[[:space:]]*- \[ \]' "$tasks")
done

if [ "${#lines[@]}" -eq 0 ]; then
  hook_log session-status "no open tasks"
  echo "Open spec tasks: none."
  exit 0
fi

total="${#lines[@]}"
echo "Open spec tasks ($total):"
if [ "$total" -le $((MAX_LINES - 1)) ]; then
  printf -- '- %s\n' "${lines[@]}"
else
  shown=$((MAX_LINES - 2)) # header and "+N more" take two of the lines
  printf -- '- %s\n' "${lines[@]:0:shown}"
  echo "- ... and $((total - shown)) more"
fi
hook_log session-status "listed $total open tasks"
exit 0
