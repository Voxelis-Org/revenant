# API (build order step 4)

`revenant serve [--port 8780] [--max-jobs 5]` serves the API on **127.0.0.1 only**. It reads
and writes `outputs/` and runs `revenant commit` / `revenant diff` as child processes, one at a
time. In a local project it uses `.revenant/outputs/`. There are no accounts (out of scope); the guards below keep other web pages and other
machines from using it.

## Job backends

Outside a project, the server defaults to Modal for commit and diff jobs. The server checks the Spend_Gate once at
start: `REVENANT_APPROVED_SPEND=1 uv run revenant serve` accepts jobs, without it every
job request gets `403 spend_not_approved` before any upload is read. Child processes inherit
the server's environment. `--max-jobs` caps the jobs one server process accepts (follow-up
diffs count); past it requests get `429 job_limit`. Tests never set the variable: they pass
`approved=True` to `JobQueue` with a fake launcher. A local project or `serve --local` runs jobs
on the workstation without spend approval or a default job limit. Local child commands include
`--local` in their recorded arguments. [Local GPU setup](local.md)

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
  404 not_found, 405 method_not_allowed, 409 conflict or repeat_ineligible, 413 too_large, 429 job_limit,
  500 internal). A 500 never includes a traceback.
- JSON responses carry `Cache-Control: no-store`.

## Endpoints (prefix `/api/v1`)

| Method and path | Body | Answer |
|---|---|---|
| GET `/health` | | `{"ok": true, "backend": "local" or "modal", "spend_approved": bool, "jobs_left": int or null, "max_upload_bytes": int}` (`null` means unlimited) |
| GET `/places` | | `{"places": [place_item]}` |
| POST `/places` | `{"place": str, "commits": [str]}` (commits optional, existing completed commits) | 201 place_detail |
| GET `/places/<place>` | | place_detail, each commit with `"job"`: its latest job or null |
| PUT `/places/<place>/commits/<commit>` | raw video bytes. `diff=0` skips the follow-up. Optional `priors` accepts `none`, `depth` or `walls`. | 202 `{"commit": commit_summary, "job": job}` |
| DELETE `/places/<place>/commits/<commit>` | | 200 place_detail (manifest only; outputs stay) |
| GET `/commits` | | `{"commits": [commit_summary]}` |
| GET `/commits/<commit>` | | the Report with step seconds, `loss_log`, `dropped_names`, `has_splat`, `has_view` (a `splat/clean.sog` viewing copy not older than the PLY), capture coverage and training `geometry` when available |
| GET `/commits/<commit>/sparse` | | camera solve as JSON (points capped at 60,000), with centres and forward and picture-up vectors in sorted frame order |
| GET `/commits/<commit>/files/<path>` | | `splat/clean.ply`, `splat/clean.sog` (`application/zip`), `scene/images/<img>`, `frames/<img>`, `reports/<step>.json` |
| GET `/diffs` | | `{"diffs": [diff_summary]}` |
| POST `/diffs` | `{"older": str, "newer": str, "repeat_before": str or null}` (both completed; `repeat_before` optional, see below) | 202 job |
| GET `/diffs/<older>/<newer>` | | the diff's report.json with `views` containing the published check sheet filenames |
| GET `/diffs/<older>/<newer>/repeat-candidates` | optional `place` query: only that place's commits (default: every commit) | `{"older", "newer", "backend", "candidates": [{"commit", "eligible", "code", "reason"}]}` |
| GET `/diffs/<older>/<newer>/files/<name>` | | `diff.ply`, `newer_aligned.ply`, `older_shown.ply`, their `.sog` viewing copies (listed in the diff report's `view_files` when not older than their PLY), `views/<n>.png` |
| GET `/jobs` | | `{"jobs": [job]}`, newest first (50) |
| GET `/jobs/<job_id>` | | job plus `"log_tail"` (last 8 KiB of the log) |

Upload rules (PUT commit): place exists (404), commit name valid and free of `__` (400; diff
folders join two names with `__`, so `a__b` + `c` and `a` + `b__c` would share one), name unused: no
`outputs/<commit>/` folder and not in any place (409), a supported geometry mode (400 for an invalid
or repeated `priors` value), spend approved for Modal and any job limit not reached
(403 / 429), `Content-Length` present (400) and at most 2 GiB (413), all checked before the body
is read. The body is streamed to `_uploads/<commit>/video<ext>` (extension from
`Content-Type`: video/mp4 .mp4, video/quicktime .mov, video/x-m4v .m4v, video/webm .webm,
video/x-matroska .mkv; otherwise from the `X-Filename` header's extension when allowed;
otherwise .mp4). A short body leaves no file (400). Then the commit is appended to the place
and a commit job queued; its follow-up diff is against the place's previous commit. If the job
is refused at that point (the limit reached by another upload meanwhile), the video and the
manifest entry are removed again. Two uploads of one name at once: the second gets 409.
A refused upload's body is never read, so a browser may see the connection close instead of the
JSON answer: clients check `/health` (`backend`, `spend_approved`, `jobs_left`) before sending a video.

### Diff with a repeat capture

`repeat_before` names a third, independently filmed commit of the older state that is already
aligned to the older commit on this server's backend (`revenant diff <older> <repeat>`, with
`--local` on a local server). The job runs `revenant diff <older> <newer> --views 3
--repeat-before <repeat>` and records `"repeat"`. Omitting the field, or sending `null`, is the
two-capture diff exactly as before. The server checks the repeat before queueing, from local
files only (`pipeline/repeat.py`, the same check as the CLI), in this order:

1. Names: `repeat_before` must be a valid commit name, differ from `older` and `newer`, and form
   the alignment folder `<older>__<repeat>` (400 `bad_request`).
2. `older` and `newer` completed (409 `conflict`, as before).
3. The repeat (409 `repeat_ineligible`; the message names the reason code and the fix):
   `missing` (no report), `not_completed`, `same_capture` (it records the same video as the older
   or newer commit), `not_aligned` (no alignment summary, or the alignment did not place it),
   `other_backend` (aligned on Modal for a local server, or the reverse), `stale_alignment` (the
   alignment was made from earlier runs of the older commit or the repeat, a newer Modal
   `registration.json` replaced it, or the local `_local/placed` cache is missing or from another
   registration).
4. Spend approved and the job limit (403 / 429, as before).
5. One active job per pair (409, with or without a repeat, as before), and no queued or running
   alignment job `<older>` -> `<repeat>` (409: submit after it finishes).

The CLI checks the repeat again when the job starts, so a change in between fails the job with the
same message instead of using an outdated placement. `repeat-candidates` runs the check for each
commit (except `older` and `newer`) without queueing anything; the web app's diff form uses it to
list eligible repeats and say why the others are not. `diff_summary` names the repeat in
`repeat_before` (null for two-capture diffs and reports written before repeat checks), and the
diff report keeps the CLI's `repeat_before` object and `counts.repeat_rejected`.

```sh
curl --fail-with-body -X POST -H 'X-Revenant: 1' -H 'Content-Type: application/json' \
  -d '{"older": "bedroom-before", "newer": "bedroom-after", "repeat_before": "bedroom-control"}' \
  http://127.0.0.1:8780/api/v1/diffs
```

### Upload a capture with wall refinement

With a local server or a Modal server started with spend approved, create a place named `workshop` and send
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

## Files

Every file answer (`/commits/<commit>/files/...`, `/diffs/<older>/<newer>/files/...` and the web
app's files) supports byte ranges and revalidation (`api/ranges.py`, RFC 9110). That way videos can
seek, a broken splat download can resume, and the web app does not download the same splat again
on every route change.

| Request | Answer |
|---|---|
| plain GET | 200, `Accept-Ranges: bytes`, `ETag`, `Content-Length` |
| `Range: bytes=a-b`, `bytes=a-` or `bytes=-n` (one range) | 206 with `Content-Range: bytes a-b/size` and that range's `Content-Length`. The end is clamped to the last byte |
| a range that starts at or past the end, or `bytes=-0` | 416 `range_not_satisfiable` (JSON) with `Content-Range: bytes */size` |
| a malformed range, another unit or several ranges | the whole file, 200 (RFC 9110 lets a server ignore Range) |
| `If-None-Match` naming the current ETag (weak comparison), or `*` | 304, no body, checked before Range |
| `If-Range` equal to the current ETag | the range (206). A different ETag, a weak one or a date gets the whole file (200) |
| HEAD | the headers GET would send, with no body. HEAD works on every GET path, and the Host guard still applies |

The ETag is strong: `"<inode>-<size>-<mtime_ns>"` in hex. It changes whenever the file is
replaced, because outputs are always written atomically (temp file, then `os.replace`). A partial
body is read and sent in 1 MiB pieces, and a full one through `wsgi.file_wrapper`. A file is
never read into memory whole.

Caching: `.json` files (step reports, which change while a job runs) keep
`Cache-Control: no-store`, like every JSON answer. Everything else (`.ply`, `.png`, `.jpg`,
videos, the web app's HTML and JS) gets `Cache-Control: no-cache`. The browser keeps the file but
revalidates it with `If-None-Match` before each use, which costs one 304 with no body. We do not
use `max-age`/`immutable` because a commit folder can be rebuilt under the same name, and the web
app's files change during development. A stale splat would show the wrong place. `no-cache` with
an ETag avoids that and still skips the download.

## Shapes

- **place_item**: `{"place", "created_at", "base": first commit or null, "commits": [names]}`
- **place_detail**: `{"place", "created_at", "base", "commits": [commit_summary + "job"],
  "diffs": [diff_summary of every existing diff between two of its commits, older first]}`
- **commit_summary**: `{"name", "place": str|null, "status": Report status or "pending",
  "has_splat", "has_view", "run_id", "started_at", "finished_at", "cleaned_gaussians", "video_name",
  "failure"}` (missing Report fields are null)
- **diff_summary**: `{"older", "newer", "status": "diff"|"no_diff", "reason", "seconds",
  "has_ply", "counts": {"added", "removed", "unfilmed", "same_share", "region_counts"},
  "repeat_before": str|null}` (missing counts are null)
- **job**: `{"id", "kind": "commit"|"diff", "commit", "older", "newer", "place",
  "state": "queued"|"running"|"succeeded"|"failed", "exit_code", "error", "note",
  "created_at", "started_at", "finished_at", "args", "then_diff", "parent", "followup", "repeat"}`.
  `repeat` is the diff's repeat capture or null (also for records written before it existed).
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
`submit_diff(older, newer, *, parent=None, repeat=None) -> dict` (409 when the same commit or pair
already has a queued or running job, or a repeat's alignment `older` -> `repeat` has one; the
caller checks the repeat's eligibility first), `get(job_id) -> dict`, `list(limit=50) -> list[dict]`,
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
On POSIX, Ctrl-C, SIGTERM and SIGHUP stop the server and forward SIGTERM to its active job.
The server waits up to 30 seconds for the child to finish cleanup and save its status. Queued
jobs are marked failed when the server next starts and can then be submitted again.

`scripts/view.py` (the developer preview) now reads reports and camera solves through
`api.store`.
