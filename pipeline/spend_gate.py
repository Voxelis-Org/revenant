"""The Spend_Gate: Modal work runs only when REVENANT_APPROVED_SPEND is exactly "1".

Requirements 9.2, 9.5, 9.7. This module reads the mapping it is given and never writes to it.
"""

from __future__ import annotations

from collections.abc import Mapping

from pipeline.errors import SpendNotApproved

ENV_VAR = "REVENANT_APPROVED_SPEND"


def approved(env: Mapping[str, str]) -> bool:
    """True only when `env[ENV_VAR]` is the one-character string "1"."""
    return env.get(ENV_VAR) == "1"


def require_approved(env: Mapping[str, str]) -> None:
    """Raise SpendNotApproved unless the gate passes."""
    if not approved(env):
        raise SpendNotApproved(f"{ENV_VAR} must be set to 1 to approve Modal spend for this run")
