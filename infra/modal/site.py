"""The hosted Revenant site on Modal (docs/site.md): `revenant-site`, the web app with accounts,
plus one job container per commit or diff. Set up like omnisplat.voxelis.in's `omnisplat-dev-web`.

- `web`: a small CPU container serving api.site (sign-in, each account's places, the web app).
  At most one container, so the sign-in limiter and the accounts file lock live in one process.
- `run_job`: one CPU container per job. It runs `revenant commit` or `revenant diff` in-process
  (api.site_jobs.InProcessLauncher), and the CLI calls this app's GPU and CPU functions by name
  (infra.modal.client `REVENANT_MODAL_APP`). The reconstruction functions come from
  `revenant-recon` and `revenant-geometry` through `app.include`, unchanged.
- `set_account`: changes one account's state; scripts/site_admin.py calls it to make the first admin.

Every account's outputs live on the Volume `revenant-site-data` under `users/<id>/outputs/`, the
accounts in `_site/accounts.json`. The session secret comes from the Modal Secret `revenant-site`
(REVENANT_SESSION_SECRET); docs/site.md says how to create it.

Deploying builds images and every job afterwards spends money, so this module refuses to load
locally without the Spend_Gate:

    REVENANT_APPROVED_SPEND=1 uv run modal deploy infra/modal/site.py
    uv run modal app stop revenant-site
"""

import os
import re
import time
from pathlib import Path

from pipeline.spend_gate import ENV_VAR, require_approved

if os.environ.get("MODAL_IS_REMOTE") != "1":
    require_approved(os.environ)  # raises SpendNotApproved before `import modal`
import modal  # noqa: E402

from infra.modal import app as recon  # noqa: E402
from infra.modal import geometry  # noqa: E402
from infra.modal.pins import PYTHON  # noqa: E402

APP_NAME = "revenant-site"
DATA_VOLUME = "revenant-site-data"
DATA_MOUNT = "/data"
SECRET = "revenant-site"  # REVENANT_SESSION_SECRET, made with `modal secret create` (docs/site.md)
WEB_MOUNT = "/app/web"
JOB_TIMEOUT_S = 5 * 3600  # a long commit (cameras ~15 min, H100 training ~40 min) plus queueing for the one H100
_REPO = Path(__file__).resolve().parents[2]
_ID = re.compile(r"^u[0-9a-f]{12}$")
_JOB = re.compile(r"^j-[0-9]{8}-[0-9]{6}-[0-9a-f]{6}$")

# Owner decisions (docs/site.md "Limits"), read by the web container.
SITE_ENV = {
    "REVENANT_SITE_SIGNUP": "approval",  # anyone may sign up; an admin approves before any job runs
    "REVENANT_SITE_DAILY_JOBS": "3",
    "REVENANT_SITE_MAX_ACTIVE": "4",
    "REVENANT_SITE_MAX_UPLOAD_MB": "95",  # Cloudflare (app.revenant.voxelis.in) caps request bodies at 100 MB
}

image = (
    modal.Image.debian_slim(python_version=PYTHON)
    .apt_install("ffmpeg")  # `revenant commit` probes the video before sending it to Modal
    .pip_install("numpy==2.2.6", "scipy==1.15.3", "pillow==12.3.0")  # as in pyproject.toml
    .env(SITE_ENV)
    .add_local_python_source("pipeline", "infra", "api")
    .add_local_dir(str(_REPO / "web"), WEB_MOUNT, ignore=["**/.DS_Store"])
)

data_volume = modal.Volume.from_name(DATA_VOLUME, create_if_missing=True, version=2)
app = modal.App(APP_NAME)
app.include(recon.app)
app.include(geometry.app)


def _spawn(uid: str, job_id: str) -> None:
    run_job.spawn(uid, job_id)


@app.function(
    image=image,
    volumes={DATA_MOUNT: data_volume},
    secrets=[modal.Secret.from_name(SECRET)],
    cpu=0.5,
    memory=1024,
    max_containers=1,  # one process: the sign-in limiter and the accounts lock live in memory
    timeout=600,
    scaledown_window=300,
)
@modal.concurrent(max_inputs=50)
@modal.wsgi_app(label="revenant")
def web():
    from api.site import SiteSettings, make_site

    settings = SiteSettings(
        signup=os.environ["REVENANT_SITE_SIGNUP"],
        daily_jobs=int(os.environ["REVENANT_SITE_DAILY_JOBS"]),
        max_active=int(os.environ["REVENANT_SITE_MAX_ACTIVE"]),
        max_upload_bytes=int(os.environ["REVENANT_SITE_MAX_UPLOAD_MB"]) << 20,
        stale_after_s=JOB_TIMEOUT_S + 1800,
    )
    return make_site(
        Path(DATA_MOUNT),
        os.environ["REVENANT_SESSION_SECRET"],
        web_dir=Path(WEB_MOUNT),
        dispatch=_spawn,
        settings=settings,
        volume=data_volume,
    )


@app.function(
    image=image,
    volumes={DATA_MOUNT: data_volume},
    cpu=2.0,
    memory=8192,
    timeout=JOB_TIMEOUT_S,
    retries=0,
    max_containers=8,
)
def run_job(uid: str, job_id: str) -> dict:
    """Run one queued job of account `uid` and commit the Volume. Returns the final job record."""
    from api.site_jobs import InProcessLauncher, SiteJobQueue
    from infra.modal.client import DEPLOYED_APP_ENV
    from pipeline.project import OUTPUTS_ENV

    if not _ID.fullmatch(uid) or not _JOB.fullmatch(job_id):
        raise ValueError("bad account or job id")
    root = Path(DATA_MOUNT) / "users" / uid / "outputs"
    record = root / "_jobs" / f"{job_id}.json"
    for _ in range(30):  # the web container committed before spawning; allow for propagation
        data_volume.reload()
        if record.is_file():
            break
        time.sleep(2)
    else:
        raise RuntimeError(f"job record {job_id} never appeared on the volume")

    def follow_up(next_id: str) -> None:
        data_volume.commit()
        run_job.spawn(uid, next_id)

    # The approval for this job's spend is the approved account that queued it (docs/site.md);
    # the variable exists only in this container's job environment, never in an image or a file.
    env = {**os.environ, OUTPUTS_ENV: str(root), ENV_VAR: "1", DEPLOYED_APP_ENV: APP_NAME}
    queue = SiteJobQueue(root, InProcessLauncher(), approved=True, dispatch=follow_up, runner=True, env=env)
    try:
        return queue.run_job(job_id)
    finally:
        data_volume.commit()


@app.function(image=image, volumes={DATA_MOUNT: data_volume}, cpu=0.25, memory=512, timeout=120, retries=0)
def set_account(email: str, state: str) -> dict:
    """Set the state (pending, approved, admin, disabled) of the account with this email."""
    from api.accounts import AccountStore

    data_volume.reload()
    store = AccountStore(Path(DATA_MOUNT) / "_site" / "accounts.json")
    account = store.find(email)
    if account is None:
        raise ValueError("no account with that email; sign up on the site first")
    changed = store.set_state(account.id, state)
    data_volume.commit()
    return changed.public()
