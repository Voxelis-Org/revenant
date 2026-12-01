# Live 3D viewer: loading, failures and focus

The app's commit page (`/c/<commit>`) and diff page (`/d/<older>/<newer>`) draw splats with
`web/viewer.js` (Spark 2.4.0 on three.js 0.180.0). This note covers how the viewer loads files,
what it does when something fails, and how to run its checks. The public demo (`web/demo/3d/`)
has its own viewer and is not covered here.

## Which file loads

| Situation | Loaded | Panel "3D file" says |
|---|---|---|
| A fresh SOG viewing copy exists (`has_view`, `view_files`) | the `.sog` only | Showing the compressed viewing copy |
| The copy fails to download (404, 500, cut off) or to decode | then the `.ply` | The viewing copy could not be loaded; showing the full PLY instead (button: **Try the viewing copy again**) |
| **Show the full PLY** pressed | the `.ply` only | Showing the full PLY |
| No viewing copy | the `.ply`; no switch | — |

A download whose length header is shorter than the stream, as a gzip proxy sends, is accepted.
A plain answer that stops early counts as failed.

## Superseded loads

Each new load (a diff tab, the quality switch, Retry) supersedes the one before it. The old
download is aborted, and a mesh still decoding is freed when it finishes. A late answer or late
failure from the old load never changes the view, the HUD or the message. Pressing the tab that
is already loading does not restart it.

## Failures

Every failure shows a message over the stage with buttons:

- **Retry**: draw the same view again (a new WebGL renderer, new downloads).
- **Show the viewing copy**: when the full PLY failed and a copy exists.
- **Open the check sheets**: on a diff with check sheets, opens the first one. The others are in
  the panel's **Check sheets** strip.

Covered: failed downloads (with the server's message), files that do not decode, the Spark
library failing to load from jsDelivr, WebGL unavailable (the message suggests turning on
hardware acceleration), and a lost WebGL context while drawing. A lost context drops the view;
its canvas is removed. Losing a context that the viewer freed itself is ignored. If the diff or
commit report itself cannot be fetched, **Retry** rebuilds the page.

## Focus and feedback

- The diff tabs form one tab stop. Use the arrow keys, Home and End to move between them, and
  Enter or Space to open one. Moving between tabs never starts a download.
- The quality switch is updated in place, so focus stays on it while the other file loads.
- When a message button is used and the message closes, focus moves to the open tab (diff) or to
  the stage (commit), never to the page body. If a retry fails again, focus moves to the new
  **Retry**.
- Check sheets in the panel can be focused and open with Enter or Space. The enlarged sheet has a
  **Close** button (or press Escape), and focus then returns to whatever opened it.
- The HUD shows download progress. A screen-reader live region announces loading, shown and
  failed states (failures assertively), and the view has `aria-busy` while loading.

## Checks

`scripts/check.sh` runs them through `tests/test_viewer_live.py`. To run them alone (Node 22.15 or
newer, with no npm packages):

```
node --import ./tests/js/register.mjs --test tests/js/
```

`tests/js/register.mjs` maps the page's imports to fakes: a small DOM (`fake_dom.mjs`), three.js,
OrbitControls, Spark and navigation (`fakes/`). The real `web/api.js` and `web/viewer.js` run
unchanged. Fixtures in `helpers.mjs` are synthetic: a few bytes of text stand in for each splat.
`BAD…` fails to decode, `HOLD…` waits until the test releases it, and `slow()` holds an HTTP
answer. These tests show the logic, not rendering. They have not been run in a real browser on
real splats or on a real GPU context loss.
