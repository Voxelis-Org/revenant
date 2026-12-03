# Web app (build order step 4)

Run `revenant gui` in a [local project](local.md) to open it in your browser, or run `uv run revenant serve` and open the [local app](http://127.0.0.1:8780/) or the [demo](http://127.0.0.1:8780/demo/index.html), which is also live at [revenant.voxelis.in](https://revenant.voxelis.in/). The 3D views need WebGL and access to the pinned renderer on jsDelivr: Spark 2.4.0 on three.js 0.180.0 in the app (the public demo keeps its own GaussianSplats3D viewer). When a commit or diff has SOG viewing copies (made after cleaning by splat-transform; quantised, base colours only, many times smaller than the PLY), the app loads those first and falls back to the PLY; **Show the full PLY** in the panel switches to the PLYs with view-dependent colour. [HTTP API](api.md) · [Demo deployment](demo-deployment.md)

## Pages

| Path | Shows |
|---|---|
| `/` | places, a form to create one (adopting finished commits), commits in no place, all diffs |
| `/demo/index.html`, `/demo/3d/index.html` | the still and the interactive diff with two saved viewpoints |
| `/p/<place>` | the timeline, oldest first: base, status, Gaussians, latest job, a diff chip between neighbours; forms to diff two commits (with an optional repeat capture of the older state; ineligible repeats are listed with the reason) and to add a commit (upload a video) |
| `/c/<commit>` | the commit's splat in 3D, with its report, camera coverage advice and the number of splats discarded outside capture coverage |
| `/d/<older>/<newer>` | the diff in 3D: added green, removed red, unfilmed grey |
| `/review/index.html?older=<older>&newer=<newer>` | compare aligned check-sheet views and download an offline evidence file with a handoff note |
| `/jobs`, `/j/<job_id>` | the job list; one job with its timings, command and log tail |

A place page polls every 3 s while one of its jobs is queued or running, a job page every 2 s.
"Remove from place" only edits the place's list; the commit's files in `outputs/` stay.
In **Add a commit**, choose **Standard**, **Depth priors**, or **Depth + wall refinement**. The commit page shows the mode used and any fallback. [Geometry priors](reconstruction-notes.md#optional-geometry-priors)

## Local and Modal jobs

Run `revenant gui` from an initialized project to open the app in local GPU mode. Uploads and
diffs use the workstation, and the header shows **Local GPU**. [Workstation setup](local.md)

For a Modal server, viewing is free. To accept commit and diff jobs, start the server with
`REVENANT_APPROVED_SPEND=1 uv run revenant serve`. The app checks `/health` before starting a
job. The server header shows approval and the remaining job count. `--max-jobs` defaults to
five for Modal.

## 3D controls

- **Orbit** supports drag, pan, and zoom. **Walk** looks around in place and adds movement buttons on touch screens.
- Focus the viewer, then use WASD or arrows to move, Q / E for height, or Space to play and pause. Scrub the camera path or jump to a **Check-sheet camera** when the recorded solve matches the diff.
- A failed file, splat library or WebGL context shows **Retry** (and the viewing copy or check sheets when there are any); arrow keys move between diff tabs. [Live viewer](live-viewer.md)

## Export evidence

Open **Review and export evidence**, select a check sheet, and use **Wipe** to compare the aligned views. **Download evidence** saves the sheet, provenance, and a handoff note as one HTML file. Review the source photo in the export before sharing.
