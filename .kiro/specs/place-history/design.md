# Design Document: place-history

## Overview

Reading history is a thin layer over files that already exist. `api.store` reads place
manifests, commit reports and diff reports under `outputs/`; this feature adds one module that
turns them into summaries (`api/history.py`), two text front ends over it (the History_CLI and
the MCP_Server), and the Kiro configuration that starts the server.

```
outputs/  ──▶ api.store ──▶ api.history ──┬──▶ revenant log / show   (text, ANSI when a tty)
                                          └──▶ api.mcp (stdio JSON-RPC) ──▶ Kiro Agent
                                                 └── check sheets as JPEG image content
```

### Decisions

- **Stdlib JSON-RPC, no MCP SDK.** The protocol surface we need (initialize, ping, tools,
  prompts) is a few hundred lines; the official Python SDK would add anyio, pydantic, httpx and
  starlette to a project that pins every version and keeps imports light. Messages follow the
  MCP stdio transport: UTF-8 JSON-RPC 2.0, one message per line, no embedded newlines.
- **Protocol versions.** Supported: `2025-11-25`, `2025-06-18`, `2025-03-26`, `2024-11-05`. The
  server echoes the client's version when supported, else answers its newest. Nothing we send
  differs between them except `structuredContent`, which older clients ignore.
- **Read-only by construction.** The server and CLI only call the read functions of
  `api.store` (`list_places`, `read_place`, `commit_report`, `diff_report`, `diff_file`). No
  tool queues a job: starting paid work stays behind the Spend_Gate in `revenant serve` and
  `revenant commit`, where the Owner approves it.
- **Images are downscaled JPEG.** Check sheets are ~1.4 MB PNGs. Pillow (already a dependency)
  resizes them to a longest edge of 1024 px at quality 82, about 100-150 kB each, base64 in the
  result. At most 4 per call by default.
- **One summary, three views.** Text for the CLI and for `content[].text`, dicts for
  `structuredContent`, so the Agent's words and the terminal never disagree.

## Components and Interfaces

### `api/history.py`

```python
def change_summary(report: dict) -> dict          # Requirement 1; pure, never raises
def place_log(root: Path, place: str) -> dict     # Requirement 2; NotFound / BadRequest
def commit_card(root: Path, commit: str) -> dict  # for `show <commit>` and show_commit
def latest_pair(root: Path, place: str) -> tuple[str, str] | None   # newest consecutive pair with a diff
def parse_range(text: str) -> tuple[str, str]     # "a..b"; ValueError otherwise
def region_views(root: Path, summary: dict) -> dict[str, list[dict]]  # rings per sheet; sets regions' in_views
def format_summary(s: dict, *, color: bool, views: list[Path] = (), web_url: str | None = None) -> str
def format_log(log: dict, *, color: bool) -> str
def format_commit(card: dict, *, color: bool) -> str
```

### History_CLI (`pipeline/cli.py`)

`log [place]` and `show <target>` are added to the parser. Their handlers import `api.history`
lazily, like `serve` imports `api.server`, so `revenant commit` still never imports `api`.
Exit codes: 0 shown, 1 not found (`NotFound`), 2 usage (`BadRequest`, bad range).

### MCP_Server (`api/mcp.py`)

```python
class McpServer:
    def __init__(self, root: Path, *, max_views: int = 4, max_edge: int = 1024): ...
    def handle(self, message: object) -> dict | None   # one parsed message -> one response or None
    def handle_line(self, line: str) -> str | None      # parse errors included
def serve_stdio(root: Path, stdin=sys.stdin, stdout=sys.stdout) -> int
```

`revenant mcp [--outputs DIR]` runs `serve_stdio(root)`. `--outputs` defaults to
`outputs_root()`; `REVENANT_OUTPUTS` is read when the flag is absent, so a Kiro config outside
the repo can point at a checkout.

#### Tools

| Tool | Arguments | Returns |
|---|---|---|
| `list_places` | – | every place: commits, base, newest diff headline |
| `place_log` | `place` | Place_Log as text + structured |
| `show_commit` | `commit` | commit card (status, video, frames, cameras, Gaussians, step seconds, simulated flag) |
| `what_changed` | `older`+`newer`, or `place`; `include_views` (bool, default false) | Change_Summary text + structured, optional check sheets |
| `check_sheet` | `older`, `newer`, `view` (file name, optional: first when absent) | one check sheet image |
| `capture_advice` | – | how to film a commit Revenant can place (from product steering) |

Each tool result is `{"content": [...], "structuredContent": {...}, "isError": false}`. Tool
errors (bad or missing names, NotFound) are results with `isError: true`, so the Agent can read
and recover; an unknown tool name is protocol error -32602.

#### Prompt

`shift_handoff(place)`: one user message telling the Agent to call `what_changed` with
`place` and `include_views: true`, look at the check sheets, and write a short handoff note:
what was removed, what was added, what the newer video did not cover, and which findings are
uncertain (small regions, a low unchanged share, a weak alignment).

#### Rings (Requirement 5.7)

`infra/modal/app.py` renders each Check_Sheet from one of the older commit's cameras
(`read_scene(older/scene)`, its `world_to_cam` and `K`) with the splats in the older frame,
which is also the frame of the Regions' centres. So `region_views` reads the same solve from
`outputs/<older>/scene/sparse/0`, matches a sheet `000087.png` to the image `000087.*`, and
projects each centre: `x_cam = R c + t`, kept when `z > 0`, `(u, v) = (K x_cam) / z`, kept when
inside `[0, W) × [0, H)`, stored as fractions of the tile. The ring is drawn on the photo tile and
the diff tile before the sheet is downscaled. The solve must come from the diff's `older_run`
(the commit's `run_id`), else the cameras could differ from the ones that rendered the sheet.
Checked by eye on the desk run's sheets 000087, 000606 and 001378 (2026-11-29): every ring sits
on its red or green patch.

### Kiro wiring

- `.kiro/settings/mcp.json`: `{"mcpServers": {"revenant": {"command": "uv", "args": ["run",
  "--quiet", "revenant", "mcp"], "disabled": false, "autoApprove": [<all six tools>]}}}`. Every
  tool is read-only, so all are auto-approved.
- `.kiro/steering/place-history.md` (`inclusion: auto`): when to use the tools and the words to
  use (removed vs unfilmed, measured vs estimated).
- `.kiro/steering/shift-handoff.md` (`inclusion: manual`): the handoff workflow as a slash
  command, the IDE's replacement for manual hooks.

## Data Models

### Change_Summary

```json
{"older": "test2-a", "newer": "test2-b", "status": "diff", "reason": null,
 "headline": "3 removed regions, 1 added region; 5,835 older splats unfilmed; 72.6 % of judged surface unchanged.",
 "counts": {"added": 3453, "removed": 12957, "unfilmed": 5835, "same_share": 0.726, "region_counts": {"added": 1, "removed": 3}},
 "alignment": {"newer_frames_placed": 114, "older_fit_error": 0.0044, "newer_fit_error": 0.0141, "scale": 1.002, "inlier_share": 0.837},
 "regions": [{"n": 1, "kind": "removed", "gaussians": 4717, "size": [0.99, 1.6, 1.43], "centre": [1.82, 1.74, 2.0]}],
 "views": ["000087.png"], "seconds": 127.7}
```

### Place_Log

```json
{"place": "rom", "base": "test2-a",
 "commits": [{"name": "test2-b", "status": "completed", "gaussians": 462187, "started_at": "...",
              "video_name": "...", "base": false,
              "diff": {"older": "test2-a", "status": "diff", "headline": "...", "counts": {...}}}]}
```

## Correctness Properties

### Property 1: The summary repeats the report's counts and never invents removals

*For any* Diff_Report built from arbitrary counts and Regions (including missing and wrongly
typed fields), `change_summary` does not raise, its counts equal the report's (null when
absent or not numbers), its Regions are a permutation of the report's sorted by Gaussian count
descending and numbered 1..n, and the number of region lines of kind removed equals the number
of report Regions of kind removed.

**Validates: Requirements 1.1, 1.2, 1.4, 1.6**

### Property 2: Logs are newest first and diffs sit only between neighbours

*For any* manifest of distinct commit names and any subset of neighbour pairs with a
Diff_Report, `place_log` lists the commits in reverse manifest order, marks exactly the first
manifest commit as base, and attaches a diff to commit i exactly when the pair (i-1, i) has a
report.

**Validates: Requirements 2.1, 2.2**

### Property 3: Ranges parse exactly

*For any* strings a and b, `parse_range(a + ".." + b)` returns (a, b) when both are valid
Commit_Names without `__` and different, and raises ValueError otherwise; a string without
`..` raises.

**Validates: Requirement 3.4**

### Property 4: Every request gets exactly one well-formed answer, notifications none

*For any* JSON value sent as a line, the server answers at most one line; the answer parses as
JSON-RPC 2.0 with the request's id (null for parse errors); a message without `id` gets no
answer; a non-JSON line gets -32700; an unknown method -32601.

**Validates: Requirements 4.2, 4.3, 4.4, 4.5**

### Property 5: Reading history changes nothing on disk

*For any* sequence of tool calls (valid or not) against a synthetic Outputs_Root, the set of
paths and the bytes of every file under it are the same before and after.

**Validates: Requirements 3.6, 5.6**

### Property 6: Rings are pinhole projections of the centres

*For any* PINHOLE camera of the older solve and Region centre, a ring is listed for that sheet
exactly when the centre is in front of the camera and projects inside the image, at
`(K (R c + t)) / z` divided by the image size; with a solve from another run no ring is listed.

**Validates: Requirement 5.7**

### Property 7: Caution hints are deterministic hints about regions that exist

*For any* Diff_Report with arbitrary region boxes, counts, unchanged share and fit error,
`change_summary` gives the same notes every time, `attach_cautions` changes nothing in place,
every note says "may" and names only the summary's Region numbers, each Region's notes start
with its own number, an added/removed overlap note on a has its partner on r, and
`box_overlap` is symmetric and in [0, 1].

**Validates: Requirements 7.1-7.4**

## Error Handling

| Situation | CLI | MCP |
|---|---|---|
| bad name, bad range | stderr, exit 2 | `isError` result |
| place / commit / diff missing | stderr, exit 1 | `isError` result |
| diff exists but status `no_diff` | prints the reason, exit 0 | summary with reason, `isError` false |
| check sheet unreadable | path listed, image skipped | text note instead of the image |
| unexpected exception | traceback to stderr, exit 1 | -32603 with a generic message; traceback to stderr |

## Testing Strategy

- `tests/test_api_history.py`: Properties 1-3 with Hypothesis; formatting on the real desk
  numbers copied as a fixture (labelled as copied from the 2026-11-21 run, not re-measured).
- `tests/test_api_mcp.py`: Property 4 over arbitrary JSON; Property 5 by hashing a synthetic
  `outputs/` before and after random tool calls; initialize negotiation; each tool's happy path
  and errors; a check sheet comes back as a JPEG no larger than the limit; a subprocess run of
  `revenant mcp` answers initialize then exits 0 on EOF, and `infra`/`modal` are not imported.
- `tests/test_cli_history.py`: `log` and `show` exit codes, no colour when not a tty, no files
  written, no `infra`/`modal` import. (A separate file: `tests/test_cli.py` had uncommitted
  edits from other work at the time.)
- Property 6 on a synthetic PINHOLE solve (`tests.fakes.synthetic_model`), in
  `test_api_history.py` and `test_api_mcp.py`.
- All CPU, no network, no Modal, synthetic data in `tmp_path`.
