---
inclusion: auto
name: place-history
description: Reading a place's history with the revenant MCP tools. Use when asked what changed in a room, desk or place, about commits, diffs, check sheets, or how to film a capture.
---

# Answering questions about places

The `revenant` MCP server (`.kiro/settings/mcp.json`, `api/mcp.py`) reads `outputs/` and is
read-only and free. Use it instead of opening JSON under `outputs/` by hand.

- Start with `list_places`; then `place_log` (history, newest first) or `what_changed`
  (`place`, or `older` + `newer`). Pass `include_views: true` to see the check sheets.
- Check sheet grid: top left the older photo, top right the older splat, bottom left the newer
  splat, bottom right the diff. Name objects only from what the sheets show.
- **Removed** (red) is only in the older commit. **Added** (green) is only in the newer one.
  **Unfilmed** (grey) means the newer video never looked there: never call it removed.
  **Changed appearance** (amber, diffs from 2026-12-01 on): same shape, new colour (a poster,
  curtains). Its thresholds are unmeasured: say "may" and check the sheets.
- A diff with status `no_diff` is not a failure of the place; report the reason and that both
  commits are kept.
- Region sizes are in the reconstruction's own units, not metres (product.md: out of scope).
- The desk run test2-a -> test2-b found three removals (oil bottle, MOTI box, booklet); its one
  added region is the face-wash box, which was moved a little between the videos (confirmed
  after the run), and the jar's new lid was missed (docs/devlog.md). Say so when you present it.
- A diff "checked against repeat capture" only dropped candidates the repeat saw evidence against;
  pass on its listed limits and never call a kept region confirmed by the repeat.
- "Caution hints" in `what_changed` are unmeasured rules of thumb: pass them on as "may", and
  remember none firing (as on the desk run) does not make a region certain.
- Numbers from a real run are "measured"; numbers from tests with fakes are not (AGENTS.md 4).
- Making a new commit or diff spends money on Modal. Do not start one; tell the owner the
  command (`capture_advice` has it) unless they asked you to run it (AGENTS.md rule 2).
