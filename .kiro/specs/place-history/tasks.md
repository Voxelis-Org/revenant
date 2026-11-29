# Implementation Plan: place-history

## Overview

Bottom-up: the summary module first (everything else prints it), then the CLI, then the MCP
server, then the Kiro wiring. Read-only throughout: no task runs Modal, sets
`REVENANT_APPROVED_SPEND`, or writes under `outputs/`. End every task with `scripts/check.sh`
passing and one line in `docs/devlog.md`.

## Tasks

- [x] 1. History module
  - [x] 1.1 Write `api/history.py`: `change_summary`, `place_log`, `commit_card`, `latest_pair`, `parse_range`
    - Read through `api.store` only; every field read defensively (Requirement 1.6)
    - _Requirements: 1.1-1.6, 2.1-2.3_
  - [x] 1.2 Add the text renderers `format_summary`, `format_log`, `format_commit`
    - git-style: `commit <name>` headers, a stat bar per Region scaled to the largest, ANSI only when asked
    - _Requirements: 1.3, 3.1-3.3, 3.5_
  - [x]* 1.3 Property tests in `tests/test_api_history.py`
    - **Property 1**, **Property 2**, **Property 3**; formatting on the desk run's numbers (copied, not re-measured)
    - **Validates: Requirements 1.1, 1.2, 1.4, 1.6, 2.1, 2.2, 3.4**

- [x] 2. History CLI
  - [x] 2.1 Add `log [place]` and `show <target>` to `pipeline/cli.py`, importing `api.history` lazily
    - Exit 0 / 1 / 2; colour when stdout is a tty and `NO_COLOR` is unset
    - _Requirements: 3.1-3.6_
  - [x]* 2.2 CLI tests in `tests/test_cli_history.py`
    - exit codes, plain output when piped, no file written, no `infra`/`modal` import
    - _Requirements: 3.4-3.6_

- [x] 3. MCP server
  - [x] 3.1 Write `api/mcp.py`: JSON-RPC framing, `initialize` negotiation, `ping`, errors -32700/-32600/-32601/-32602/-32603
    - _Requirements: 4.1-4.6_
  - [x] 3.2 Add the six tools and the `shift_handoff` prompt
    - Check sheets through `api.store.diff_report` + `diff_file`, downscaled to JPEG with Pillow
    - _Requirements: 5.1-5.6_
  - [x] 3.3 Add `revenant mcp [--outputs DIR]` (and `REVENANT_OUTPUTS`) to `pipeline/cli.py`
    - _Requirements: 4.5, 4.6_
  - [x]* 3.4 Tests in `tests/test_api_mcp.py`
    - **Property 4** over arbitrary JSON lines; **Property 5** by hashing a synthetic outputs tree
    - each tool's results and errors; image size limit; a real subprocess handshake and clean EOF exit
    - **Validates: Requirements 4.1-4.6, 5.1-5.6**
  - [x] 3.5 Rings: `history.region_views` projects Region centres into the older solve's cameras; the server draws numbered rings on sent sheets and lists them
    - Checked by eye on the desk run's sheets before relying on it
    - _Requirements: 3.3, 5.7_ · **Property 6** in `test_api_history.py` and `test_api_mcp.py`

- [x] 4. Kiro wiring and docs
  - [x] 4.1 `.kiro/settings/mcp.json` with the `revenant` server and the read-only tools auto-approved
    - _Requirements: 6.1_
  - [x] 4.2 Steering: `.kiro/steering/place-history.md` (`inclusion: auto`) and `.kiro/steering/shift-handoff.md` (`inclusion: manual`)
    - _Requirements: 6.2, 6.3_
  - [x] 4.3 `docs/mcp.md`: setup, tools, a transcript of a real session against the desk run's outputs
    - _Requirements: 5.1, 6.1_
  - [x] 4.4 Update `.kiro/steering/structure.md` and `docs/devlog.md`
  - [x] 4.5 Hooks: `mcp-contract-on-save` (command: the place-history tests plus a live `initialize` + `tools/list` handshake whose tools must equal `autoApprove`) and `spec-coverage-on-requirements` (agent: list acceptance criteria no property or task covers)
    - Script `scripts/hooks/mcp_contract.sh`; checked by hand: passes, and fails on both checks when a tool is dropped from `autoApprove`
  - [x] 4.6 Kiro power `powers/revenant/` (plugin.json, mcp.json via `uvx --from git+...`, skill `place-history`)
    - Checked: `uvx --from <checkout> revenant mcp` with `REVENANT_OUTPUTS` answers initialize and list_places from an installed (not editable) package; `test_kiro_power_is_well_formed`
    - _Requirements: 6.4_

- [x] 5. Caution hints and MCP resources (2026-11-29)
  - [x] 5.1 `history.CautionHints` (frozen, unmeasured heuristics), `box_overlap`, `caution_notes`, `attach_cautions`; printed by `format_summary`
    - _Requirements: 7.1-7.5_ · **Property 7** in `test_api_history.py`; CLI and tool output in `test_cli_history.py`, `test_api_mcp.py`
  - [x] 5.2 `resources/list`, `resources/templates/list`, `resources/read` in `api/mcp.py`; `-32002` for unknown URIs
    - _Requirements: 4.1, 8.1-8.4_ · `test_api_mcp.py`, Property 5 extended to resource reads; the contract hook checks the capability and templates
