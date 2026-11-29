"""The Revenant API (build order step 4): places, commits, diffs and jobs over HTTP.

See docs/api.md. `store` reads and writes outputs/, `jobs` runs `revenant commit` and
`revenant diff` one at a time, `app` is the WSGI application, `server` serves it on
127.0.0.1. Nothing here imports `infra/`, torch, gsplat or modal.
"""
