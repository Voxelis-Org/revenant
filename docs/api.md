# API (build order step 4)

`revenant serve [--port 8780] [--max-jobs 5]` serves the API on **127.0.0.1 only**. It reads
and writes `outputs/` and runs `revenant commit` / `revenant diff` as child processes, one at a
time. There are no accounts (out of scope); the guards below keep other web pages and other
machines from using it.

## Spend

Commit and diff jobs run on Modal and spend money. The server checks the Spend_Gate once at
start: `REVENANT_APPROVED_SPEND=1 uv run revenant serve` accepts jobs, without it every
job request gets `403 spend_not_approved` before any upload is read. Child processes inherit
the server's environment. `--max-jobs` caps the jobs one server process accepts (follow-up
diffs count); past it requests get `429 job_limit`. Tests never set the variable: they pass
`approved=True` to `JobQueue` with a fake launcher.

## Storage

```
outputs/_places/<place>.json    {"place", "created_at", "commits": [names, oldest first]}
outputs/_uploads/<commit>/video<ext>   the uploaded video (.mp4 .mov .m4v .webm .mkv)
outputs/_jobs/<job_id>.json     one job record; <job_id>.log is the child's stdout + stderr
```

A place is the git repo, its first commit the base. A commit belongs to at most one place.
Place names follow the Commit_Name rule. Commits made before the API (test2-a, test2-b) can be
adopted into a place.

## Guards

- `Host` must be `127.0.0.1`, `localhost` or `[::1]` (any port), else `403 forbidden`
  (DNS rebinding).
- `POST`, `PUT` and `DELETE` need the header `X-Revenant: 1`, else `403 forbidden`. Other
  sites cannot send it without a CORS preflight, which the server never grants.
- Errors are JSON: `{"error": {"code": "...", "message": "..."}}` with the status of the
  `api.common` error class (400 bad_request, 403 forbidden / spend_not_approved,
  404 not_found, 405 method_not_allowed, 409 conflict, 413 too_large, 429 job_limit,
  500 internal). A 500 never includes a traceback.
- JSON responses carry `Cache-Control: no-store`.

## Endpoints (prefix `/api/v1`)

| Method and path | Body | Answer |
|---|---|---|
| GET `/health` | | `{"ok": true, "spend_approved": bool, "jobs_left": int, "max_upload_bytes": int}` |
| GET `/places` | | `{"places": [place_item]}` |
| POST `/places` | `{"place": str, "commits": [str]}` (commits optional, existing completed commits) | 201 place_detail |
| GET `/places/<place>` | | place_detail, each commit with `"job"`: its latest job or null |
| PUT `/places/<place>/commits/<commit>` | raw video bytes. `diff=0` skips the follow-up. Optional `priors` accepts `none`, `depth` or `walls`. | 202 `{"commit": commit_summary, "job": job}` |
| DELETE `/places/<place>/commits/<commit>` | | 200 place_detail (manifest only; outputs stay) |
| GET `/commits` | | `{"commits": [commit_summary]}` |
| GET `/commits/<commit>` | | the Report with step seconds, `loss_log`, `dropped_names`, `has_splat`, capture coverage and training `geometry` when available |
| GET `/commits/<commit>/sparse` | | camera solve as JSON (points capped at 60,000) |
| GET `/commits/<commit>/files/<path>` | | `splat/clean.ply`, `scene/images/<img>`, `frames/<img>`, `reports/<step>.json` |
| GET `/diffs` | | `{"diffs": [diff_summary]}` |
| POST `/diffs` | `{"older": str, "newer": str}` (both completed) | 202 job |
| GET `/diffs/<older>/<newer>` | | the diff's report.json with `views` containing the published check sheet filenames |
| GET `/diffs/<older>/<newer>/files/<name>` | | `diff.ply`, `newer_aligned.ply`, `older_shown.ply`, `views/<n>.png` |
| GET `/jobs` | | `{"jobs": [job]}`, newest first (50) |
| GET `/jobs/<job_id>` | | job plus `"log_tail"` (last 8 KiB of the log) |

Upload rules (PUT commit): place exists (404), commit name valid and free of `__` (400; diff
folders join two names with `__`, so `a__b` + `c` and `a` + `b__c` would share one), name unused: no
`outputs/<commit>/` folder and not in any place (409), a supported geometry mode (400 for an invalid
or repeated `priors` value), spend approved and job limit not reached
(403 / 429), `Content-Length` present (400) and at most 2 GiB (413), all checked before the body
is read. The body is streamed to `_uploads/<commit>/video<ext>` (extension from
`Content-Type`: video/mp4 .mp4, video/quicktime .mov, video/x-m4v .m4v, video/webm .webm,
video/x-matroska .mkv; otherwise from the `X-Filename` header's extension when allowed;
otherwise .mp4). A short body leaves no file (400). Then the commit is appended to the place
and a commit job queued; its follow-up diff is against the place's previous commit. If the job
is refused at that point (the limit reached by another upload meanwhile), the video and the
manifest entry are removed again. Two uploads of one name at once: the second gets 409.
A refused upload's body is never read, so a browser may see the connection close instead of the
JSON answer: clients check `/health` (`spend_approved`, `jobs_left`) before sending a video.

### Upload a capture with wall refinement

With the server started with spend approved and a place named `workshop` already created, send
the video as the request body. The example disables the automatic follow-up diff.

```sh
curl --fail-with-body -X PUT \
  -H 'X-Revenant: 1' -H 'Content-Type: video/mp4' \
  --data-binary @after.mp4 \
  'http://127.0.0.1:8780/api/v1/places/workshop/commits/shift-after?priors=walls&diff=0'
```

The `202` response includes a job ID. Poll `/api/v1/jobs/<job_id>` until it finishes, then read
`/api/v1/commits/shift-after`. Its `geometry` field is the training report's `counts.geometry`.
Look at `requested`, `used`, and `warning` for the selected mode and any fallback. The report also
records `prior_frames`, `seeds`, `supervised_steps`, and available `depth` and `walls` results.
Commit reports created before geometry reporting return `geometry: null`. [Geometry priors](reconstruction-notes.md#optional-geometry-priors)

## Shapes

- **place_item**: `{"place", "created_at", "base": first commit or null, "commits": [names]}`
- **place_detail**: `{"place", "created_at", "base", "commits": [commit_summary + "job"],
  "diffs": [diff_summary of every existing diff between two of its commits, older first]}`
- **commit_summary**: `{"name", "place": str|null, "status": Report status or "pending",
  "has_splat", "run_id", "started_at", "finished_at", "cleaned_gaussians", "video_name",
  "failure"}` (missing Report fields are null)
- **diff_summary**: `{"older", "newer", "status": "diff"|"no_diff", "reason", "seconds",
  "has_ply", "counts": {"added", "removed", "unfilmed", "same_share", "region_counts"}}`
  (missing counts are null)
- **job**: `{"id", "kind": "commit"|"diff", "commit", "older", "newer", "place",
  "state": "queued"|"running"|"succeeded"|"failed", "exit_code", "error", "note",
  "created_at", "started_at", "finished_at", "args", "then_diff", "parent", "followup"}`.
  `args` is the command after `revenant`. Queued diff jobs request three rendered camera views.
  A render failure leaves the 3D comparison available. A commit job succeeds on exit 0 with Report status
  `completed`; a diff job on exit 0, or exit 1 with a `no_diff` report written after it
  started. Only a succeeded commit job queues its follow-up diff (`then_diff` = older commit,
  `parent` on the diff = commit job id, `followup` on the commit job = the diff job's id);
  when the job limit is reached the follow-up is skipped, `followup` stays null and `note`
  says so. Jobs left queued or running by a stopped server are marked
  failed at the next start, never rerun. `/jobs` lists jobs in submission order (jobs of earlier
  servers by `created_at`, then id). A commit's `"job"` in place_detail is its latest job, so after
  the commit job it is the follow-up diff job.

## Modules

All functions take `root`, the outputs folder (`pipeline.paths.outputs_root()` in the server,
`tmp_path` in tests), and raise `api.common` errors.

**`api/store.py`** (manifest writes behind one `threading.Lock`, `atomic_write_json`):
`list_places(root) -> list[dict]`, `read_place(root, place) -> dict`,
`create_place(root, place, commits=()) -> dict`, `add_commit(root, place, commit) -> dict`,
`remove_commit(root, place, commit) -> dict`, `place_of(root, commit) -> str | None`,
`commit_summary(root, name) -> dict`, `list_commits(root) -> list[dict]` (folders with a Report
plus pending place commits, by name), `commit_report(root, name) -> dict`,
`commit_sparse(root, name) -> dict`, `commit_file(root, name, rel) -> Path`,
`diff_summary(root, older, newer) -> dict`, `list_diffs(root) -> list[dict]`,
`diff_report(root, older, newer) -> dict`, `diff_file(root, older, newer, rel) -> Path`,
`upload_path(root, commit, ext) -> Path`.

**`api/jobs.py`**: `JobQueue(root, launcher, *, approved: bool, max_jobs: int = 5,
env: Mapping[str, str] | None = None, clock=time.time)` with `approved` (property),
`jobs_left() -> int`, `check_can_submit()` (SpendRefused / JobLimit),
`submit_commit(commit, video, *, place=None, then_diff=None, priors="none") -> dict`,
`submit_diff(older, newer, *, parent=None) -> dict` (409 when the same commit or pair already has
a queued or running job), `get(job_id) -> dict`, `list(limit=50) -> list[dict]`,
`latest_for(commit) -> dict | None` (commit jobs by `commit`, diff jobs by `newer`),
`log_tail(job_id, max_bytes=8192) -> str`, `run_next() -> dict | None` (runs the oldest queued
job in the caller's thread), `start()` / `stop()` (one worker thread).
`SubprocessLauncher().launch(args, env, log_path, cwd) -> int` runs
`python -m pipeline.cli <args>` with stdout and stderr in `log_path`.

**`api/app.py`**: `make_app(root, jobs, *, max_upload_bytes=2 << 30, web_dir=None)` returns the
WSGI callable. With `web_dir`, other GET paths serve its files (`index.html` for `/` and for
paths without a dot); without it `/` answers `{"api": "/api/v1"}`.

**`api/server.py`**: `serve(root, port, max_jobs, env) -> int`, a threading `wsgiref` server on
127.0.0.1; `revenant serve` calls it. It binds the port before building the JobQueue, so a second
server on a busy port exits 1 without marking the first one's jobs failed.

`scripts/view.py` (the developer preview) now reads reports and camera solves through
`api.store`.
