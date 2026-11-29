# Requirements Document

## Introduction

Revenant already turns phone videos into commits and diffs them (spec `commit-pipeline`,
docs/registration-and-diff.md, the API and the web app). What is missing is the part of git
people use every day: reading history. A workshop lead at shift handoff does not want to open
a 3D viewer first; they want `git log` and `git show` for the room, and they want to ask their
coding agent "what changed on the desk since this morning?" and get an answer grounded in the
real diff, with the pictures to back it up.

This feature adds three read-only ways in, all built on one summary of the data that is
already on disk under `outputs/`:

1. **History module** (`api/history.py`): a Change_Summary of one diff and a Place_Log of one
   place, as plain dicts and as git-style text.
2. **History CLI**: `revenant log [place]` and `revenant show <commit> | <older>..<newer>`.
3. **MCP server**: `revenant mcp`, a Model Context Protocol server on stdio that Kiro (or any
   MCP client) starts from `.kiro/settings/mcp.json`. Its tools return the same summaries and
   the diff's check sheets as images, so the agent can look at the red regions and name them.

Nothing here reconstructs, registers, diffs, uploads or spends. It never imports `infra/` or
`modal`, never needs `REVENANT_APPROVED_SPEND`, and never writes under `outputs/`.

## Glossary

- **Owner**: the person who runs Revenant on their Mac.
- **Agent**: the AI assistant in Kiro (or another MCP client) that calls the MCP_Server's tools.
- **Outputs_Root**: the `outputs/` folder (`pipeline.paths.outputs_root()`), or the folder given
  with `--outputs` to `revenant mcp`.
- **Place**, **Commit**, **Diff**: as in `.kiro/steering/product.md`; read through `api.store`.
- **Diff_Report**: `outputs/_diffs/<older>__<newer>/report.json` written by `revenant diff`.
- **Region**: one entry of a Diff_Report's `counts.regions`: kind (`removed` or `added`),
  Gaussian count, centre, size, box.
- **Check_Sheet**: a PNG under the diff's `views/` that `api.store.diff_report` lists as current.
- **Change_Summary**: the dict `api.history.change_summary` builds from one Diff_Report.
- **Place_Log**: the dict `api.history.place_log` builds from one place manifest.
- **History_CLI**: the `log` and `show` subcommands of `revenant`.
- **MCP_Server**: `revenant mcp`, JSON-RPC 2.0 over stdin/stdout, newline-delimited.

## Requirements

### Requirement 1: Change summary of one diff

**User Story:** As the Owner, I want one plain summary of a diff, so that every way of reading
history says the same thing about what changed.

#### Acceptance Criteria

1. WHEN `change_summary` is given a Diff_Report whose status is `diff`, THE History module SHALL return the older and newer names, the status, the counts `added`, `removed`, `unfilmed`, `same_share` and `region_counts` exactly as the report holds them, and the alignment fields (newer frames placed, fit error shares, scale, inlier share).
2. THE History module SHALL list the Regions sorted by Gaussian count, largest first (ties keep report order), numbered from 1, each with its kind, Gaussian count and size rounded to 2 decimals.
3. THE History module SHALL give a one-sentence headline naming the removed and added region counts, the unfilmed Gaussian count and the unchanged share.
4. THE History module SHALL never describe unfilmed Gaussians as removed: the word "removed" in a headline or region line refers only to Regions of kind `removed`.
5. WHEN the Diff_Report's status is not `diff`, THE History module SHALL return the reason from the report and a headline that says no diff is shown and both commits are kept, with no Regions.
6. IF a Diff_Report field is missing or has the wrong type, THEN THE History module SHALL treat it as unknown (null) and SHALL not raise.

### Requirement 2: Place log

**User Story:** As the Owner, I want a place's history newest first, like `git log`, so that I
see the latest change at the top.

#### Acceptance Criteria

1. WHEN `place_log` is given a place, THE History module SHALL list its commits newest first (the reverse of the manifest order), each with name, status, cleaned Gaussian count, start time, video name and whether it is the base (the first commit in the manifest).
2. WHEN a Diff_Report exists for a commit and the commit just before it in the manifest, THE History module SHALL attach that pair's Change_Summary headline and counts to the newer commit.
3. IF the place does not exist or its manifest is damaged, THEN THE History module SHALL raise `api.common.NotFound`; IF the place name is invalid, THEN it SHALL raise `BadRequest`.

### Requirement 3: History CLI

**User Story:** As the Owner, I want `revenant log` and `revenant show` in the terminal, so that
reading a place's history feels like reading a repository's.

#### Acceptance Criteria

1. WHEN the Owner runs `revenant log <place>`, THE History_CLI SHALL print the Place_Log as text and exit 0; WHEN run with no place, it SHALL print the log of every place, and a line saying there are none when there are none.
2. WHEN the Owner runs `revenant show <commit>`, THE History_CLI SHALL print the commit's status, video, frames, cameras kept, Gaussians and step seconds, and exit 0.
3. WHEN the Owner runs `revenant show <older>..<newer>`, THE History_CLI SHALL print the Change_Summary as a git-style stat (one line per Region with a bar scaled to the largest Region and the Check_Sheets its centre falls in), the Check_Sheet paths and the local web address of the 3D diff, and exit 0.
4. IF a name does not match the Commit_Name pattern, or the range is not two names joined by `..`, THEN THE History_CLI SHALL print why to standard error and exit 2; IF the place, commit or diff does not exist, THEN it SHALL print why to standard error and exit 1.
5. THE History_CLI SHALL colour removed red and added green only when standard output is a terminal and `NO_COLOR` is unset.
6. THE History_CLI SHALL write no file, import neither `infra` nor `modal`, and run whether or not `REVENANT_APPROVED_SPEND` is set.

### Requirement 4: MCP server protocol

**User Story:** As the Owner, I want Kiro to start Revenant as an MCP server, so that the
Agent can read my places without me copying numbers into the chat.

#### Acceptance Criteria

1. WHEN the MCP_Server receives `initialize`, THE MCP_Server SHALL answer with the client's `protocolVersion` if it supports it and its newest supported version otherwise, `serverInfo` naming `revenant`, `capabilities` with `tools`, `prompts` and `resources`, and short `instructions`.
2. THE MCP_Server SHALL answer `ping`, `tools/list`, `tools/call`, `prompts/list` and `prompts/get`; IF the method is unknown, THEN it SHALL answer error -32601 with the request's id.
3. IF a line is not valid JSON, THEN THE MCP_Server SHALL answer error -32700 with id null; IF it is JSON but not a JSON-RPC request object, THEN it SHALL answer -32600.
4. WHEN a message has no `id` (a notification), THE MCP_Server SHALL send nothing back.
5. THE MCP_Server SHALL write only JSON-RPC messages to standard output, one per line; logs go to standard error.
6. WHEN standard input closes, THE MCP_Server SHALL exit 0.

### Requirement 5: MCP tools

**User Story:** As the Agent, I want tools that return history as text, structured data and
images, so that I can answer "what changed?" and point at it.

#### Acceptance Criteria

1. THE MCP_Server SHALL offer the tools `list_places`, `place_log`, `show_commit`, `what_changed`, `check_sheet` and `capture_advice`, each with a JSON Schema for its arguments and a description an Agent can choose from.
2. WHEN `what_changed` is called with `older` and `newer`, THE MCP_Server SHALL return the Change_Summary as text and as `structuredContent`; WHEN called with only `place`, it SHALL use the newest consecutive pair of that place that has a Diff_Report.
3. WHEN `what_changed` is called with `include_views` true, or `check_sheet` is called, THE MCP_Server SHALL attach Check_Sheets as `image` content (JPEG, longest edge at most the configured limit, at most the configured count), and only Check_Sheets that `api.store` lists as current.
4. IF a tool's arguments are invalid or what they name does not exist, THEN THE MCP_Server SHALL return a result with `isError` true and a plain message; IF the tool name is unknown, THEN it SHALL answer error -32602.
5. THE MCP_Server SHALL offer the prompt `shift_handoff` (argument `place`) whose message asks the Agent to call `what_changed` with the views and write a handoff note that keeps removed, added and unfilmed apart and says which findings are uncertain.
6. THE MCP_Server SHALL create, change or delete no file under the Outputs_Root, import neither `infra` nor `modal`, and start no job.
7. WHEN the older commit's camera solve comes from the diff's older run, THE MCP_Server SHALL draw on each Check_Sheet it sends a numbered ring where each Region's centre projects into that sheet's camera (on the photo and the diff tiles) and list the rings in the caption; IF the solve is missing or from another run, THEN it SHALL draw no ring. (Added 2026-11-29 during task 3.2: with numbers alone an Agent could not tell which red patch was region 2.)

### Requirement 6: Kiro wiring

**User Story:** As the Owner, I want the repo to set Kiro up by itself, so that opening it in
Kiro is enough to ask about my places.

#### Acceptance Criteria

1. THE repo SHALL hold `.kiro/settings/mcp.json` naming a `revenant` server started with `uv run revenant mcp`, with the read-only tools in `autoApprove`.
2. THE repo SHALL hold a steering file with `inclusion: auto` telling the Agent to answer questions about places and changes through the MCP_Server's tools, keep removed and unfilmed apart, and label results from fakes or estimates.
3. THE repo SHALL hold a steering file with `inclusion: manual` that Kiro offers as a `/shift-handoff` slash command.
4. THE repo SHALL hold a Kiro power under `powers/revenant/` (Agent Plugins layout: `plugin.json`, `mcp.json`, a `place-history` skill) that starts the same server from the published package with `REVENANT_OUTPUTS` naming the outputs folder, for workspaces other than this repo.

### Requirement 7: Caution hints (added 2026-11-29)

**User Story:** As the Owner, I want a diff to point at findings worth a second look, so that a
likely false positive is not read as a fact.

#### Acceptance Criteria

1. THE History module SHALL attach to each Region of a Change_Summary a list of caution notes, and to the summary a list of overall notes, derived only from numbers in the Diff_Report (Gaussian counts, region and filmed boxes, unchanged share, fit errors).
2. THE History module SHALL word every note as a heuristic hint ("may"), never as a measured fact, and keep its thresholds in a frozen dataclass marked as unmeasured heuristics.
3. THE History module SHALL name in a note only Regions the summary has, and SHALL put an added/removed box-overlap note on both Regions of the pair.
4. WHEN the status is not `diff`, THE History module SHALL attach no note.
5. THE History_CLI `show <older>..<newer>` and the `what_changed` tool SHALL print the notes, and say when none fired that a region can still be wrong.

### Requirement 8: MCP resources (added 2026-11-29)

**User Story:** As the Agent's client, I want history as MCP resources, so that the Owner can
attach a place's log or a diff as context without a tool call.

#### Acceptance Criteria

1. THE MCP_Server SHALL answer `resources/list`, `resources/templates/list` and `resources/read` for `revenant://places`, `revenant://place/{place}/log`, `revenant://commit/{commit}`, `revenant://diff/{older}/{newer}` and `revenant://diff/{older}/{newer}/sheet/{sheet}` (the last as a base64 JPEG blob, ringed like `check_sheet`).
2. THE MCP_Server SHALL accept in a URI only ids that match the Commit_Name pattern (diff ids also different and without `__`), never a path.
3. IF a URI has no such form, names something missing or a sheet that is not current, THEN THE MCP_Server SHALL answer error -32002 with `data.uri`; IF `uri` is missing or not a string, THEN -32602.
4. Reading resources SHALL write nothing under the Outputs_Root (Requirement 5.6).
