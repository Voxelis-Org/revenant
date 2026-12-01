"""`revenant serve`: the API on 127.0.0.1 with a threading `wsgiref` server (docs/api.md).

The Spend_Gate is read once before allowing Modal jobs. The port is bound before the JobQueue is
built, because building it marks jobs left
queued or running as failed: a second server started on a busy port must not touch the first
one's jobs. Requests are logged only when they answer 4xx or 5xx.
"""

from __future__ import annotations

import os
import socketserver
import sys
import threading
import webbrowser
from collections.abc import Callable, Mapping
from contextlib import ExitStack
from pathlib import Path
from typing import Any
from wsgiref.simple_server import WSGIRequestHandler, WSGIServer

from api.app import make_app
from api.jobs import JobQueue, SubprocessLauncher
from pipeline.fsutil import file_lock
from pipeline.project import OUTPUTS_ENV
from pipeline.spend_gate import ENV_VAR, approved

HOST = "127.0.0.1"
JOB_SHUTDOWN_TIMEOUT = 30  # give the CLI time to disconnect from Modal and write its report
_PACKAGE_DIR = Path(__file__).resolve().parent
_BUNDLED_WEB = _PACKAGE_DIR / "_web"
WEB_DIR = _BUNDLED_WEB if _BUNDLED_WEB.is_dir() else _PACKAGE_DIR.parent / "web"


class ThreadingWSGIServer(socketserver.ThreadingMixIn, WSGIServer):
    """One daemon thread per request, so a long upload never blocks the job list."""

    daemon_threads = True

    def server_bind(self) -> None:
        """As WSGIServer.server_bind, minus the reverse DNS lookup HTTPServer does for SERVER_NAME."""
        socketserver.TCPServer.server_bind(self)
        host, port = self.server_address[:2]
        self.server_name = host
        self.server_port = port
        self.setup_environ()


class QuietHandler(WSGIRequestHandler):
    def log_request(self, code: int | str = "-", size: int | str = "-") -> None:
        if str(code)[:1] in ("4", "5"):
            super().log_request(code, size)


def make_server(app: Callable[..., Any] | None, port: int) -> ThreadingWSGIServer:
    """A server bound to 127.0.0.1:`port` (0 picks a free port) and listening; not serving yet."""
    server = ThreadingWSGIServer((HOST, port), QuietHandler)
    server.set_app(app)
    return server


def serve(
    root: Path,
    port: int,
    max_jobs: int | None,
    env: Mapping[str, str],
    *,
    local: bool = False,
    open_browser: bool = False,
) -> int:
    """Serve the API over `root` (the outputs folder) until Ctrl-C; 0 then, 1 when the port is taken."""
    try:
        server = make_server(None, port)  # bound before the JobQueue reads _jobs/ (module docstring)
    except OSError as exc:
        print(f"cannot listen on {HOST}:{port}: {exc.strerror or exc}", file=sys.stderr)
        return 1
    with server, ExitStack() as stack:
        if local and os.name == "posix":
            try:
                stack.enter_context(file_lock(root / "_locks" / "server", blocking=False))
            except BlockingIOError:
                print(f"A local Revenant server already uses {root}", file=sys.stderr)
                return 1
        return _serve(server, root, max_jobs, env, local=local, open_browser=open_browser)


def _serve(
    server: ThreadingWSGIServer,
    root: Path,
    max_jobs: int | None,
    env: Mapping[str, str],
    *,
    local: bool,
    open_browser: bool,
) -> int:
    spend = not local and approved(env)
    child_env = {**env, OUTPUTS_ENV: str(root.resolve())}
    if local:
        child_env.pop(ENV_VAR, None)
    queue = JobQueue(root, SubprocessLauncher(), approved=spend, max_jobs=max_jobs, env=child_env, local=local)
    web_dir = WEB_DIR if WEB_DIR.is_dir() else None
    server.set_app(make_app(root, queue, web_dir=web_dir))
    accepts = (
        f"paid jobs are accepted (up to {max_jobs})"
        if spend
        else f"paid jobs are refused; to accept them: {ENV_VAR}=1 uv run revenant serve"
    )
    if local:
        accepts = "local GPU mode" if max_jobs is None else f"local GPU mode, up to {max_jobs} jobs"
    base = f"http://{HOST}:{server.server_port}"
    if web_dir is not None:  # the address to open in a browser first, the API after it
        print(f"Revenant on {base}/ (API: {base}/api/v1; {accepts})", flush=True)
    else:
        print(f"Revenant API on {base}/api/v1 ({accepts})", flush=True)
    queue.start()
    if open_browser and web_dir is not None:
        threading.Thread(target=webbrowser.open, args=(f"{base}/",), daemon=True).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        if not queue.stop(timeout=JOB_SHUTDOWN_TIMEOUT, interrupt_running=True):
            print("The active Revenant job is still shutting down.", file=sys.stderr)
    return 0
