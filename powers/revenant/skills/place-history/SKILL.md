---
name: place-history
description: Answer "what changed in this room?" from Revenant's history. Use when asked about a place's commits, diffs, removed or added objects, check sheets, a shift handoff, or how to film a capture.
---

# Reading a place's history with Revenant

Revenant keeps the history of a physical place the way git keeps code: a commit is one phone
video reconstructed as a 3D Gaussian splat, a diff marks what changed between two commits.
The `revenant` MCP server of this power only reads; it never starts paid reconstruction.

Set `REVENANT_OUTPUTS` to the `outputs/` folder of a Revenant checkout before enabling the power.

1. `list_places`, then `place_log` for a place's commits, newest first.
2. `what_changed` with `place` (its newest diff) or `older` + `newer`; pass
   `include_views: true` to get check sheets. Each sheet is a 2 x 2 grid: older photo, older
   splat, newer splat, diff. Numbered rings mark where each region's centre falls (yellow
   removed, cyan added); name the object the colour covers, not the one the ring touches.
3. Words: **removed** (red) is only in the older commit, **added** (green) only in the newer
   one, **unfilmed** (grey) means the newer video never looked there; never call it removed.
   A `no_diff` status means the two videos could not be aligned; both commits are kept.
4. For a handoff note use the `shift_handoff` prompt: removed, added, not checked, confidence.
5. To make a new commit, give the owner the command from `capture_advice`; it spends GPU money.
