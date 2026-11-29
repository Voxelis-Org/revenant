---
inclusion: manual
---

# Shift handoff note (`/shift-handoff`)

Write a handoff note for the place the owner names (ask if they did not; `list_places` shows
the places).

1. Call `what_changed` with that `place` and `include_views: true`, and `place_log` for dates.
2. Look at every check sheet you get. Match each red region to an object you can see in the
   older photo (top left) and its absence in the newer splat (bottom left).
3. Write the note in `docs/handoff/<place>-<newer commit>.md`, under 150 words:
   - **Removed**: what is gone, largest region first.
   - **Added**: what is new.
   - **Not checked**: areas the newer video did not cover (grey). Never call these removed.
   - **Confidence**: findings you are unsure of (a region you cannot match to an object, a
     small region, unchanged share under 60 %, newer fit error over 3 %) and whether to re-film.
   - The two commits compared and their videos (`place_log`; its dates are build times, not filming times).
4. Claim nothing the summary and the sheets do not show. The same note is available to any MCP
   client as the server's `shift_handoff` prompt.
