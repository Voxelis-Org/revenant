# Hosted site (accounts, uploads and diffs on Modal)

The hosted site lets invited users upload their own videos and see the diff in the browser,
without a checkout. It is the local web app (docs/web.md) behind accounts, running in Modal
containers the way omnisplat.voxelis.in does. **Deployed on 2026-12-04** in the Modal workspace
`joshiaarsh4311alt` (`https://joshiaarsh4311alt--revenant.us-east.modal.run`, behind the Cloudflare
Worker). One hosted commit has run end to end there; a hosted diff has not run yet.

| Address | Serves |
|---|---|
| https://revenant.voxelis.in/ | the public homepage with the desk diff (Cloudflare, static, docs/demo-deployment.md) |
| https://app.revenant.voxelis.in/ | the hosted site (Cloudflare Worker `revenant-app` → Modal `revenant-site`) |

## How it runs

`infra/modal/site.py` defines the Modal app `revenant-site`:

- `web`: 0.5 CPU, 1 GB, at most one container, scales to zero after 5 idle minutes. It serves
  `api/site.py`: sign-in pages, `/auth/*`, `/admin/*`, and each account's `/api/v1` (docs/api.md)
  over that account's own folder `users/<id>/outputs/` on the Volume `revenant-site-data`.
- `run_job`: one 2-CPU container per commit or diff job, up to 5 hours. It runs `revenant commit`
  or `revenant diff` in-process (`api/site_jobs.py`), and the CLI calls the GPU and CPU functions
  by name in the same deployed app (`REVENANT_MODAL_APP`, infra/modal/client.py). Those functions
  are the unchanged `revenant-recon` and `revenant-geometry` ones, added with `app.include`.
- `set_account`: sets one account's state; `scripts/site_admin.py` calls it.

A job record is written by the web container, the Volume is committed, then `run_job` is spawned.
The job container writes the record, the log and the outputs back to the Volume; the web container
reloads it at most every 2 s. A succeeded commit spawns its follow-up diff the same way.

## Accounts and limits

Owner decisions, set in `SITE_ENV` in infra/modal/site.py:

| Setting | Value | Why |
|---|---|---|
| Sign-up | `closed` | admins issue accounts from `/admin` |
| Jobs per account per 24 h | 3 | a commit with its follow-up diff counts once; every commit trains on an H100 |
| Jobs at once, whole site | 4 | `train` keeps `max_containers=1`, so more would only queue |
| Upload size | 95 MB | Cloudflare in front of app.revenant.voxelis.in refuses request bodies over 100 MB; trim or export at 1080p |

An admin opens **Create an account** on `/admin`, enters an account name, email and initial password,
and shares the login details privately. The new account can upload right away within the job limits.
Existing accounts can still sign in with their email and password. Existing pending accounts can
be approved from the same admin page.

Passwords are salted scrypt hashes. Sessions are signed `HttpOnly; Secure; SameSite=Lax` cookies
valid for 14 days; signing out or disabling an account invalidates all of its cookies. Writes need
the `X-Revenant: 1` header. Sign-in is limited to 10 failed tries per login or IP address per 15
minutes. Commit names are unique across the site, because
Modal's run folders are named after them. Accounts never see each other's places or jobs.

The spend approval of a hosted job is the approved account that queued it: `run_job` sets
`REVENANT_APPROVED_SPEND=1` in that job's own environment only, never in an image, a Secret or a file.

## First deploy (owner only, paid)

1. Create the session secret once, typing a long random value in your own terminal:
   `uv run modal secret create revenant-site REVENANT_SESSION_SECRET=<64 random characters>`
2. Deploy: `REVENANT_APPROVED_SPEND=1 MODAL_PROFILE=joshiaarsh4311alt uv run modal deploy infra/modal/site.py`. The images are the
   recon images already cached in the workspace plus one small CPU image.
3. Point the Cloudflare Worker at the printed `web` host and deploy it:
   `npx wrangler@4.169.1 deploy --config deploy/cloudflare/app-proxy/wrangler.jsonc`.
4. For a new Volume, set `REVENANT_SITE_SIGNUP` to `approval` in `SITE_ENV` for the first deploy.
   Create the owner account at `/signup`, then promote it with
   `REVENANT_APPROVED_SPEND=1 uv run python scripts/site_admin.py you@example.com admin`.
   Restore `closed` and redeploy. When reusing the existing Volume, sign in with the current admin account.

Stop everything with `uv run modal app stop revenant-site`; the Volume and the Secret stay.
