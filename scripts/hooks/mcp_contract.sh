#!/usr/bin/env bash
# Hook mcp-contract-on-save: after api/mcp.py, api/history.py or .kiro/settings/mcp.json is saved,
# (1) run the place-history tests and (2) start `revenant mcp` for real, send initialize,
# tools/list and resources/templates/list on stdin, and check that the tools Kiro auto-approves
# are the ones it lists and that it advertises resources with at least one template.
# Prints nothing and exits 0 when the contract holds; otherwise prints the failing lines.
# Reads only: the server never writes under outputs/ and never spends.
set -uo pipefail
# shellcheck source=scripts/hooks/_common.sh
source "$(dirname "$0")/_common.sh"
cd "$REPO_ROOT" || exit 0
read_event >/dev/null

tests="$(uv run --quiet pytest -q -p no:cacheprovider tests/test_api_mcp.py tests/test_api_history.py tests/test_cli_history.py 2>&1)"
test_status=$?

handshake="$(printf '%s\n' \
  '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-06-18"}}' \
  '{"jsonrpc":"2.0","method":"notifications/initialized"}' \
  '{"jsonrpc":"2.0","id":2,"method":"tools/list"}' \
  '{"jsonrpc":"2.0","id":3,"method":"resources/templates/list"}' |
  uv run --quiet revenant mcp 2>/dev/null |
  python3 -c '
import json, sys
answers = [json.loads(line) for line in sys.stdin]
listed = [t["name"] for t in answers[1]["result"]["tools"]]
config = json.load(open(".kiro/settings/mcp.json"))["mcpServers"]["revenant"]["autoApprove"]
if [a["id"] for a in answers] != [1, 2, 3] or sorted(listed) != sorted(config):
    print("tools listed:", listed, "auto-approved:", config)
    sys.exit(1)
templates = answers[2].get("result", {}).get("resourceTemplates")
if "resources" not in answers[0]["result"]["capabilities"] or not templates:
    print("resources not advertised or no resource templates:", answers[2])
    sys.exit(1)
' 2>&1)"
handshake_status=$?

if [ "$test_status" -eq 0 ] && [ "$handshake_status" -eq 0 ]; then
  hook_log mcp-contract-on-save "passed"
  exit 0
fi
hook_log mcp-contract-on-save "FAILED (tests=$test_status handshake=$handshake_status)"
[ "$test_status" -eq 0 ] || printf '%s\n' "$tests" | grep -E '^(FAILED|ERROR) |^E  ' | head -20
[ "$handshake_status" -eq 0 ] || printf 'revenant mcp handshake failed: %s\n' "${handshake:-no answer}"
exit 1
