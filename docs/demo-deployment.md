# Deploying the public demo

Open a pull request to `main` with your changes. **Demo CI and deploy** runs `scripts/check.sh` and checks the bundle with Wrangler. When the change reaches `main` and passes those checks, GitHub Actions publishes it to the `revenant` Cloudflare Worker. Run the workflow from `main` in the Actions tab to redeploy manually. [GitHub Actions](https://github.com/Voxelis-Org/revenant/actions/workflows/demo-ci.yml)

The deploy script packages the files listed in `scripts/stage_demo.sh`. Update that list when adding public demo assets. The homepage's bedroom diff (`web/demo/room/`) comes from `uv run python scripts/export_room_demo.py`. A new import map on a page needs its hash in `deploy/cloudflare/_headers`; the tests check it. The hosted app at app.revenant.voxelis.in is separate: [docs/site.md](site.md)

## GitHub environment setup

Restrict `demo-production` to the `main` branch and add `CLOUDFLARE_ACCOUNT_ID` and `CLOUDFLARE_API_TOKEN` as environment secrets. Scope the token to the Worker or its account with Workers write access. Changes to routes or custom domains also require Workers Routes Write on the affected zone. [GitHub environment settings](https://github.com/Voxelis-Org/revenant/settings/environments) · [Cloudflare permissions](https://developers.cloudflare.com/workers/authorization/workers/)
