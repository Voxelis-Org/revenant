# Revenant power for Kiro

Adds the read-only `revenant` MCP server (`revenant mcp`, docs/mcp.md) and a `place-history`
skill to any Kiro workspace, so the agent can answer "what changed in this room?" from a
Revenant checkout's `outputs/`.

Install: Kiro → Powers → Add Custom Power → import this folder (`powers/revenant`). Set
`REVENANT_OUTPUTS` to the checkout's `outputs/` folder first. Inside the Revenant repo itself
the workspace config `.kiro/settings/mcp.json` already starts the same server; the power is for
other workspaces. The server installs from the Git repository with `uvx`, so the repository must
be reachable (public, or cloned and referenced with `--from /path/to/revenant`).
