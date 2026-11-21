#!/usr/bin/env bash
# Hook check-after-task: run scripts/check.sh once a spec task is done and print only the
# failing lines (ruff findings, files ruff would reformat, pytest FAILED/ERROR and their E lines).
# Prints nothing and exits 0 when everything passes.
set -uo pipefail
# shellcheck source=scripts/hooks/_common.sh
source "$(dirname "$0")/_common.sh"
cd "$REPO_ROOT" || exit 0
read_event >/dev/null

full="$(scripts/check.sh 2>&1)"
status=$?

if [ "$status" -eq 0 ]; then
  hook_log check-after-task "passed"
  exit 0
fi

failing="$(printf '%s\n' "$full" | grep -E \
  '^(FAILED|ERROR) |^E  |^[A-Z]{1,4}[0-9]{2,4} |^ *--> |^[^ ]+\.py:[0-9]+:[0-9]+: |Would reformat|[Ee]rror:|Traceback' || true)"
if [ -z "$failing" ]; then # unknown output shape: better the tail than nothing
  failing="$(printf '%s\n' "$full" | tail -n 15)"
fi

mkdir -p outputs
printf '%s\n' "$failing" >outputs/check-failures.txt
hook_log check-after-task "FAILED (exit $status), $(printf '%s\n' "$failing" | wc -l | tr -d ' ') lines"
printf 'scripts/check.sh failed (exit %s). Failing lines:\n%s\n' "$status" "$failing"
exit "$status"
