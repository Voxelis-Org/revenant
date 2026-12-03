"""Set an account's state on the deployed hosted site (docs/site.md), e.g. make the first admin.

    REVENANT_APPROVED_SPEND=1 uv run python scripts/site_admin.py you@example.com admin
    REVENANT_APPROVED_SPEND=1 uv run python scripts/site_admin.py someone@example.com approved

Calls `set_account` in the deployed `revenant-site` app (a 0.25-CPU container for a few seconds),
with your own Modal login. Sign up on the site first; states: pending, approved, admin, disabled.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pipeline.spend_gate import require_approved  # noqa: E402

STATES = ("pending", "approved", "admin", "disabled")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("email")
    parser.add_argument("state", choices=STATES)
    args = parser.parse_args(argv)
    require_approved(os.environ)  # a (tiny) Modal function call, so the Spend_Gate applies
    import modal

    account = modal.Function.from_name("revenant-site", "set_account").remote(args.email, args.state)
    print(f"{account['email']}: {account['state']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
