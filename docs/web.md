# Web app (build order step 4)

Run `uv run revenant serve` and open http://127.0.0.1:8780/. In a fresh checkout, open
[/demo/index.html](http://127.0.0.1:8780/demo/index.html) for the bundled, owner-redacted comparison.
The 3D views need WebGL and access to the pinned renderer on jsDelivr. [HTTP API](api.md)

## Pages

| Path | Shows |
|---|---|
| `/` | places, a form to create one (adopting finished commits), commits in no place, all diffs |
| `/demo/index.html`, `/demo/3d/index.html` | the redacted still and the interactive diff with two saved viewpoints |
| `/p/<place>` | the timeline, oldest first: base, status, Gaussians, latest job, a diff chip between neighbours; forms to diff two commits and to add a commit (upload a video) |
| `/c/<commit>` | the commit's splat in 3D, with its report, camera coverage advice and the number of splats discarded outside capture coverage |
| `/d/<older>/<newer>` | the diff in 3D: added green, removed red, unfilmed grey |
| `/review/index.html?older=<older>&newer=<newer>` | compare aligned check-sheet views and download an offline evidence file with a handoff note |
| `/jobs`, `/j/<job_id>` | the job list; one job with its timings, command and log tail |

A place page polls every 3 s while one of its jobs is queued or running, a job page every 2 s.
"Remove from place" only edits the place's list; the commit's files in `outputs/` stay.
In **Add a commit**, choose **Standard**, **Depth priors**, or **Depth + wall refinement**. The commit page shows the mode used and any fallback. [Geometry priors](reconstruction-notes.md#optional-geometry-priors)

## What needs spend approval

Viewing never spends money. Uploading a video (a commit job) and starting a diff run on Modal,
so the server must be started with `REVENANT_APPROVED_SPEND=1 uv run revenant serve`. Before an
upload the page asks `/health` and sends nothing when paid jobs are off or no jobs are left
(`--max-jobs`, default 5); the header shows which.

## 3D controls

- Left drag: orbit. Scroll: zoom. Right drag: pan.
- W A S D: move forward, left, back, right. Q / E: down / up. Shift: faster.

## Export evidence

On a diff with check sheets, open **Review and export evidence**, select an angle and use **Wipe**.
**Download evidence** saves one HTML file with the selected sheet, provenance, and a handoff note.
The export contains the source photo from that sheet. Review it before sharing.
