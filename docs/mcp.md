# Reading history: `revenant log`, `revenant show` and the MCP server

Spec: `.kiro/specs/place-history/` (requirements, design, tasks). Code: `api/history.py`,
`api/mcp.py`, the `log`, `show` and `mcp` commands in `pipeline/cli.py`.

These commands read existing run reports in `outputs/` and are free to use. To try them, make
two commits and a diff with `--views 3`, then adopt the commits into a place in the local web app.
The sample output below comes from the full desk run. Its reports and source check sheets are
local artifacts. [Compare your own captures](../README.md#compare-your-own-captures)

## `git log` and `git show` for a room

```console
$ uv run revenant log rom
place rom · 2 commits · base test2-a

commit test2-b
Status: completed · 462,187 splats
Built:  2026-11-20 18:16 UTC
Video:  VID_b_trim.mp4

    test2-a..test2-b: 3 removed regions, 1 added region; 5,835 older splats unfilmed by the newer video; 72.6 % of the judged surface unchanged.

commit test2-a (base)
...

$ uv run revenant show test2-a..test2-b
diff test2-a..test2-b
Aligned: 114 newer frames placed in the older frame, fit error 0.4 % / 1.4 %, scale 1.002, 83.7 % inliers

    3 removed regions, 1 added region; 5,835 older splats unfilmed by the newer video; 72.6 % of the judged surface unchanged.

 region 1  removed | 4,717 ------------------------------  size 0.99 × 1.60 × 1.43 · in sheets 000087, 000295, 000606, 000879, 001595
 region 2  removed | 4,329 ----------------------------    size 0.86 × 1.62 × 1.15 · in sheets 000087, 000606, 001378, 001595
 region 3  removed | 3,911 -------------------------       size 0.92 × 1.41 × 0.91 · in sheets 000606, 001378
 region 4  added   | 3,453 ++++++++++++++++++++++          size 1.36 × 1.18 × 0.93 · in sheets 000295, 000606, 001378, 001595
 4 regions changed, 3,453 splats added(+), 12,957 splats removed(-), 5,835 unfilmed
...
```

The output above is the real desk run (test2-a → test2-b, Modal diff of 2026-11-21) read on
2026-11-29. `revenant show <commit>` prints one commit (video, frames kept, splat, step seconds,
real or simulated). Removed is red and added green on a terminal; `NO_COLOR=1` turns colour off.
"Built" is when the commit's run started, not when the video was filmed. Sizes are in the
reconstruction's own units. Exit codes: 0 shown, 1 not found, 2 bad name or range.

## The MCP server

`uv run revenant mcp` speaks the Model Context Protocol on stdio (JSON-RPC 2.0, one message per
line; protocol versions 2025-11-25, 2025-06-18, 2025-03-26, 2024-11-05). It is standard library
plus Pillow, which the project already uses.

**In Kiro**, run `uv sync --locked --python 3.11` in the checkout and open the workspace.
`.kiro/settings/mcp.json` starts the `revenant` server and auto-approves its read-only tools. If Kiro
starts MCP servers outside the workspace folder, add `"--directory", "/path/to/revenant"` after
`"run"` in that file. Another MCP client: command `uv`, args `run --quiet --directory <repo>
revenant mcp`; `--outputs DIR` takes precedence over `REVENANT_OUTPUTS` for choosing an outputs
folder in the MCP server. Run `log` and `show` from the checkout associated with the outputs.

| Tool | What the Agent gets |
|---|---|
| `list_places` | places, their commits, the newest diff's headline; commits in no place; all diffs |
| `place_log` | the `revenant log` text and the same data as `structuredContent` |
| `show_commit` | one commit, as `revenant show <commit>` |
| `what_changed` | the `revenant show a..b` text and data; `include_views: true` adds up to 4 check sheets as JPEG images |
| `check_sheet` | one check sheet, with its rings listed |
| `capture_advice` | how to film a commit Revenant can place |

Prompt: `shift_handoff(place)` asks the Agent for a handoff note: removed, added, not checked,
confidence. In Kiro the same workflow is the `/shift-handoff` steering command, and
`.kiro/steering/place-history.md` (`inclusion: auto`) tells the Agent when to use the tools and
to keep removed and unfilmed apart.

### Rings: where each region is in the pictures

A check sheet is a 2 × 2 grid from one of the older video's cameras: the older photo, the older
splat, the newer splat placed in the older frame, and the diff. The sheets are rendered from the
older commit's own camera solve, in the frame the diff's regions are measured in, so projecting
a region's centre through that camera lands on the region. The server draws a numbered ring
there on the photo and on the diff (yellow removed, cyan added) and lists the rings in the
caption. The Agent can then match "region 2" to the object under it instead of guessing.

`uv run revenant show test2-a..test2-b` lists which sheets each region falls in; the ringed
sheets themselves are only sent to the Agent, not stored (the captures are of a private home, so
no sheet is committed here). On the desk run, *sheet 000606 as the server sends it has ring 1 on the oil bottle at the right
edge, 2 on the yellow booklet, 3 on the MOTI box, and the cyan 4 on the face-wash box. That box is in
both videos, so region 4 is the likely false positive noted in the devlog.* A ring marks where
the centre falls, not proof that it is visible: from some cameras something nearer hides it.
No ring is drawn when the older commit's solve is missing or comes from another run than the diff.

An example note written this way is in [handoff/rom-test2-b.md](handoff/rom-test2-b.md).

## Kiro power

`powers/revenant/` packages the server for other Kiro workspaces: `plugin.json`, `mcp.json`
(`uvx --from git+https://github.com/Voxelis-Org/revenant revenant mcp`, with `REVENANT_OUTPUTS`
naming a checkout's `outputs/`) and a `place-history` skill. Kiro → Powers → Add Custom Power →
import the folder. Checked 2026-11-29 by installing from the local checkout with `uvx --from` and
reading the real outputs; the Git URL works once the repository is public.

## Hooks

- `.kiro/hooks/mcp-contract-on-save.json` (command): when `api/mcp.py`, `api/history.py` or
  `.kiro/settings/mcp.json` is saved, runs the place-history tests and a live handshake with
  `revenant mcp`, and fails if the tools it lists differ from the ones Kiro auto-approves.
- `.kiro/hooks/spec-coverage-on-requirements.json` (agent): when a spec's `requirements.md`
  changes, asks the Agent which acceptance criteria no correctness property or task covers.

## Checked how

- `tests/test_api_history.py`, `tests/test_api_mcp.py`, `tests/test_cli_history.py`: the
  design's Properties 1-5 with Hypothesis (summaries repeat the report, logs newest first,
  ranges parse exactly, one answer per request, nothing on disk changes), every tool and
  error, ring projection on a synthetic PINHOLE solve, and a real stdio subprocess. CPU only.
- 2026-11-29: the official MCP Python SDK client (`mcp` 2.3.0) against `uv run revenant mcp`
  on this repo's real outputs. It negotiated protocol 2025-11-25, listed the six tools as
  read-only, got structured content and four JPEG sheets from `what_changed`, the
  `shift_handoff` prompt, and an `isError` result for an unknown place. Kiro itself was not
  run here.
