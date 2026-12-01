# Reading history: `revenant log`, `revenant show` and the MCP server

Spec: `.kiro/specs/place-history/` (requirements, design, tasks). Code: `api/history.py`,
`api/mcp.py`, the `log`, `show` and `mcp` commands in `pipeline/cli.py`.

These commands read existing run reports in `outputs/` and are free to use. To try them, make
two commits and a diff with `--views 3`. In a local project the commits join the place
automatically; otherwise adopt them into a place in the local web app.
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

Caution hints: none fired (rules of thumb only; a region can still be a false positive, check the sheets).
...
```

The output above is the real desk run (test2-a → test2-b, Modal diff of 2026-11-21) read on
2026-11-29. `revenant show <commit>` prints one commit (video, frames kept, splat, step seconds,
real or simulated). Removed is red and added green on a terminal; `NO_COLOR=1` turns colour off.
"Built" is when the commit's run started, not when the video was filmed. Sizes are in the
reconstruction's own units. Exit codes: 0 shown, 1 not found, 2 bad name or range.

### Caution hints

`history.attach_cautions` (run by `change_summary`) adds plain-language hints to a diff, worked
out only from numbers already in its report: per Region in `regions[i].cautions`, for the whole
diff in `cautions`. `revenant show a..b` and the `what_changed` tool print them under the stat.

| Hint | When (`history.CautionHints`) |
|---|---|
| may be noise or a fragment | fewer than 2,000 Gaussians (twice the diff's `min_cluster`), or under 50 % of the largest other region |
| may be region N moved | an added and a removed region whose boxes (`box_min`/`box_max`) share at least 10 % of the smaller box's volume; the hint is on both |
| may be an edge effect | the region's box reaches the outer 5 % (of its longest side) of the filmed box `counts.box_min`/`box_max` |
| every region may be less certain | unchanged share under 60 % |
| the alignment may be slightly off | older or newer fit error over 3 % |

The thresholds are heuristics, **not measured against labelled changes**, and every hint says
"may". On the real desk run none fires. Region 4, the added region, is the face-wash box, which was
moved a little between the videos; its box overlaps no removed box, it holds 73 % of the
largest region's Gaussians and it sits well inside the filmed box. The text then says so
("none fired ... a region can still be a false positive"), so no hint is read as a clean bill.
Examples of every hint come from synthetic reports in `tests/test_api_history.py`, e.g.
`Region 2 (added) may be region 1 moved rather than something new: their boxes overlap by 12% of the smaller box.`

### Repeat captures

A diff run with `--repeat-before <repeat>` (CLI, or `repeat_before` on `POST /diffs`, docs/api.md)
records the repeat in its report. `change_summary` then carries `repeat`: `{"commit", "run_id",
"reg_id", "rejected": {"removed", "added"}, "limitations"}`, where `rejected` counts the candidate
Gaussians the repeat contradicted (null when the report does not say) and `limitations` lists
what the repeat cannot vouch for: points it never observed, or saw only behind something, keep the
two-capture verdict; it cannot find a change the two-capture diff missed; changed-appearance
regions are not checked against it; and the report does not record which remaining regions it
covered. `revenant show a..b` and `what_changed` print a "Checked against repeat capture" line and
these limits; `revenant log` / `place_log` add one line under that diff; `list_places` gives the
newest diff's `repeat_before` (a name or null). Reports without `repeat_before` (every diff before
2026-12-01, and every two-capture diff) give `repeat: null` and read exactly as before. The
headline never changes: the repeat only removes candidates before the regions are grouped.

## `revenant fsck`: git fsck for places

`uv run revenant fsck [--verify-hashes] [--json] [--outputs DIR]` (code: `api/fsck.py`) reads
`outputs/` and prints one line per finding, `error`, `warning` or `info`, with the commit, diff,
place, job, upload or file it is about and a fix hint, then a summary and the disk usage of every
commit and diff, largest first. It never writes, renames or deletes anything (there is no
`--fix`). Exit 0 without errors, 1 with any.

- **Commits**: report.json missing, unreadable or not `completed` (failed and interrupted runs warn,
  `cameras_done` is info); `splat/clean.ply` or `trained.ply` missing; PLY header, Gaussian count
  and size against the Report. `--verify-hashes` also hashes each clean splat (1 MiB chunks) against
  the SHA-256 the check step recorded.
- **Diffs**: folder not `<older>__<newer>`, a commit that is gone, missing `diff.ply` or check
  sheets, and **stale** diffs: the `older_run`/`newer_run` in report.json or registration.json are
  not the commits' current `run_id` (the same test registration reuse makes), so the commit was
  rebuilt after the diff.
- **Places**: damaged manifests, commits that no longer exist, a commit in two places; completed
  commits in no place (info).
- **Left-overs**: `.<name>.tmp-<pid>-<hex>` files of interrupted atomic writes anywhere; jobs still
  `queued`/`running` (info: the next `revenant serve` marks them failed); uploads no commit, place
  or job refers to (warning, with their size).

Read on 2026-11-29 against this repo's real outputs (with `--verify-hashes`, both clean splats
matched):

```console
$ uv run revenant fsck --verify-hashes
info commit test2-a-remote: status cameras_done: stopped before training, so it has no splat (fix: ...)
info commit test2-b-remote: status cameras_done: stopped before training, so it has no splat (fix: ...)
info outputs web3d: outputs/web3d holds no report.json or run folders, so it is not a commit; fsck skips it

checked 4 commits, 1 diff, 1 place, 0 jobs, 0 uploads; 2 splat hashes verified
0 errors, 0 warnings, 3 info

disk usage, largest first:
  756.4 MiB  commit test2-a
  595.4 MiB  diff test2-a__test2-b
  463.6 MiB  commit test2-b
  ...
```

## The MCP server

`uv run revenant mcp` speaks the Model Context Protocol on stdio (JSON-RPC 2.0, one message per
line; protocol versions 2025-11-25, 2025-06-18, 2025-03-26, 2024-11-05). It is standard library
plus Pillow, which the project already uses.

**In Kiro**, run `uv sync --locked --python 3.11` in the checkout and open the workspace.
`.kiro/settings/mcp.json` starts the `revenant` server and auto-approves its read-only tools. If Kiro
starts MCP servers outside the workspace folder, add `"--directory", "/path/to/revenant"` after
`"run"` in that file. Another MCP client: command `uv`, args `run --quiet --directory <repo>
revenant mcp`; `--outputs DIR` takes precedence over `REVENANT_OUTPUTS` for choosing an outputs
folder in the MCP server. Initialized local projects are discovered from their directory or
subdirectories. To read a local project from another directory, use
`revenant mcp --outputs /path/to/project/.revenant/outputs`. [Local GPU projects](local.md)

### First request in Kiro

Create a place with completed commits in the local app, then ask Kiro to list the places and show
what changed in one of them. To verify a change, ask for numbered check sheets or request one
specific frame. To produce a handoff, ask Kiro to use the `shift_handoff` prompt for that place.
The workspace server is available independently of `revenant serve`. The bundled demo has its own
reviewed assets. MCP reads local run reports and check sheets from the configured outputs folder.
[Workspace configuration](../.kiro/settings/mcp.json)

| Tool | What the agent gets |
|---|---|
| `list_places` | places, their commits, the newest diff's headline and repeat capture (`repeat_before`); commits in no place; all diffs |
| `place_log` | the `revenant log` text and the same data as `structuredContent` |
| `show_commit` | one commit, as `revenant show <commit>` |
| `what_changed` | the `revenant show a..b` text and data, with `repeat` provenance and limits for a repeat-checked diff; `include_views: true` adds up to 4 check sheets as JPEG images |
| `check_sheet` | one check sheet, with its rings listed |
| `capture_advice` | how to film a commit Revenant can place |

Prompt: `shift_handoff(place)` asks the Agent for a handoff note: removed, added, not checked,
confidence. In Kiro the same workflow is the `/shift-handoff` steering command, and
`.kiro/steering/place-history.md` (`inclusion: auto`) tells the Agent when to use the tools and
to keep removed and unfilmed apart.

### Resources

The server also advertises the `resources` capability (`subscribe` and `listChanged` false) and
answers `resources/list`, `resources/templates/list` and `resources/read`, so a client can attach
history as context without a tool call. Same data as the tools, same read-only rules.

| URI | Type | Content |
|---|---|---|
| `revenant://places` | `application/json` | the `list_places` data |
| `revenant://place/{place}/log` | `text/plain` | the `revenant log <place>` text |
| `revenant://commit/{commit}` | `application/json` | the commit card (`show_commit` data) |
| `revenant://diff/{older}/{newer}` | `application/json` | the Change_Summary with caution hints and each region's sheets (`what_changed` data) |
| `revenant://diff/{older}/{newer}/sheet/{sheet}` | `image/jpeg` | one check sheet as a base64 `blob`, ringed and shrunk as `check_sheet` sends it; `{sheet}` is `000087` or `000087.png` |

`resources/list` returns everything on disk now in one page (no cursor): the places list, each
place's log, each commit with a report, each diff and each current check sheet. On the real
outputs (read in-process on 2026-11-29) it listed `revenant://places`, `revenant://place/rom/log`, four commits
(`test2-a`, `test2-b` and their `-remote` copies), `revenant://diff/test2-a/test2-b` and six
sheets (`.../sheet/000087` to `.../sheet/001595`).

Ids in a URI are names, never paths: each must match the Commit_Name pattern, and the two diff
ids must also differ and hold no `__`, exactly as the tools and `revenant show a..b` check them. A
URI that does not have one of the forms above, names something missing, or a sheet that is not
current answers JSON-RPC error `-32002` "Resource not found" with `data.uri` (and a `reason`); a
missing or non-string `uri` answers `-32602`.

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
edge, 2 on the yellow booklet, 3 on the MOTI box, and the cyan 4 on the face-wash box. That box was
moved a little between the videos, so region 4 is the box in its new place.* A ring marks where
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
  `revenant mcp`, and fails if the tools it lists differ from the ones Kiro auto-approves or if it
  does not advertise resources with their templates.
- `.kiro/hooks/spec-coverage-on-requirements.json` (agent): when a spec's `requirements.md`
  changes, asks the Agent which acceptance criteria no correctness property or task covers.

## Checked how

- `tests/test_api_history.py`, `tests/test_api_mcp.py`, `tests/test_cli_history.py`: the
  design's Properties 1-5 with Hypothesis (summaries repeat the report, logs newest first,
  ranges parse exactly, one answer per request, nothing on disk changes), every tool and
  error, ring projection on a synthetic PINHOLE solve, and a real stdio subprocess. CPU only.
  Property 7 (caution hints are deterministic, worded "may", name only existing regions, box
  overlap is symmetric and overlap hints come in pairs); every resource kind, and `-32002` for
  path-like or unknown URIs; Property 5 also covers `resources/list` and `resources/read`.
- 2026-11-29: the resources and caution hints read in-process (`McpServer`, `change_summary`)
  against the real desk outputs: the listing above, a 1024 px JPEG blob for sheet 000606, and
  no caution hint. No MCP client was run against the resources.
- 2026-11-29: the official MCP Python SDK client (`mcp` 2.3.0) against `uv run revenant mcp`
  on this repo's real outputs. It negotiated protocol 2025-11-25, listed the six tools as
  read-only, got structured content and four JPEG sheets from `what_changed`, the
  `shift_handoff` prompt, and an `isError` result for an unknown place. Kiro itself was not
  run here.
