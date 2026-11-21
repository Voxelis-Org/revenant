#!/usr/bin/env python3
"""Hook guard-spend: runs before shell and file-write tools. Exit 2 blocks the call.

Blocks, with the reason on stderr:
  * `modal run`, `modal deploy`, `modal serve` unless REVENANT_APPROVED_SPEND=1 is set in
    the environment this hook runs in (an inline `REVENANT_APPROVED_SPEND=1 modal run ...` in
    the command does not count: the owner sets it, the agent does not);
  * writes to .env files (the *.example, *.sample and *.template files are allowed);
  * content that looks like an API key or private key. The match is never echoed back.

Standard library only. The event arrives as JSON on stdin.
"""

from __future__ import annotations

import json
import os
import re
import sys
import time
from pathlib import Path

LOG = Path(os.environ.get("REVENANT_HOOK_LOG") or Path(__file__).resolve().parents[2] / "outputs" / "hooks.log")

# Only the new content of a call is scanned, so removing a leaked key is never blocked.
CONTENT_KEYS = ("command", "text", "newStr", "content", "file_text", "new_str")
PATH_KEYS = ("path", "file_path", "filePath")

MODAL_SPEND = re.compile(r"(?<![\w-])modal\s+(run|deploy|serve)\b")
ENV_NAME = re.compile(r"^\.env(\..+)?$")
ENV_SAFE_SUFFIXES = (".example", ".sample", ".template")
# A shell command that writes to a .env file: redirect, tee, cp, mv, sed -i.
ENV_SHELL_WRITE = re.compile(
    r"(?:>>?|\btee\b(?:\s+-\w+)*|\bcp\b[^|;&\n]*?|\bmv\b[^|;&\n]*?|\bsed\s+-i\S*[^|;&\n]*?)"
    r"\s*['\"]?(?:[^\s'\"|;&<>]*/)?(\.env(?:\.[\w.-]+)?)['\"]?(?=\s|$|[;&|])"
)

SECRET_PATTERNS = {
    "OpenAI/Anthropic-style key": re.compile(r"\bsk-[A-Za-z0-9_-]{20,}"),
    "AWS access key id": re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"),
    "GitHub token": re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9]{36,}|github_pat_[A-Za-z0-9_]{40,})"),
    "Slack token": re.compile(r"\bxox[abprs]-[A-Za-z0-9-]{10,}"),
    "Google API key": re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b"),
    "Modal token": re.compile(r"\b(?:ak|as)-[A-Za-z0-9]{20,}\b"),
    "private key block": re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    "key assigned a long literal": re.compile(
        r"""(?i)\b\w*(?:api[_-]?key|secret|token|passwd|password)\w*\s*[=:]\s*['"][A-Za-z0-9_\-+/=.]{20,}['"]"""
    ),
}


def log(decision: str, detail: str) -> None:
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with LOG.open("a") as f:
        f.write(f"{time.strftime('%Y-%m-%dT%H:%M:%S')} guard-spend {decision} {detail}\n")


def block(tool: str, reasons: list[str]) -> int:
    log("BLOCKED", f"{tool}: {'; '.join(reasons)}")
    print("guard-spend blocked this call:", file=sys.stderr)
    for reason in reasons:
        print(f"  - {reason}", file=sys.stderr)
    return 2


def is_blocked_env_path(path: str) -> bool:
    name = Path(path).name
    return bool(ENV_NAME.match(name)) and not name.endswith(ENV_SAFE_SUFFIXES)


def check(tool: str, tool_input: dict) -> list[str]:
    reasons: list[str] = []
    command = tool_input.get("command")
    if isinstance(command, str):
        if MODAL_SPEND.search(command) and os.environ.get("REVENANT_APPROVED_SPEND") != "1":
            reasons.append(
                "modal run/deploy/serve spends money: the owner must set REVENANT_APPROVED_SPEND=1 "
                "in the environment first (AGENTS.md rule 2)"
            )
        for match in ENV_SHELL_WRITE.finditer(command):
            if is_blocked_env_path(match.group(1)):
                reasons.append(f"writing to {match.group(1)} is not allowed: secrets stay out of the repo")
                break

    has_content = any(isinstance(tool_input.get(k), str) for k in CONTENT_KEYS if k != "command")
    for key in PATH_KEYS:
        path = tool_input.get(key)
        if isinstance(path, str) and has_content and is_blocked_env_path(path):
            reasons.append(f"writing to {Path(path).name} is not allowed: secrets stay out of the repo")

    for key in CONTENT_KEYS:
        value = tool_input.get(key)
        if not isinstance(value, str):
            continue
        for label, pattern in SECRET_PATTERNS.items():
            if pattern.search(value):
                reasons.append(f"the {key} contains what looks like a {label}; use the environment or a Modal Secret")
    return list(dict.fromkeys(reasons))


def main() -> int:
    try:
        event = json.load(sys.stdin)
    except (json.JSONDecodeError, ValueError):
        log("allow", "no readable event on stdin")
        return 0
    tool = str(event.get("tool_name", "?"))
    tool_input = event.get("tool_input")
    if not isinstance(tool_input, dict):
        log("allow", f"{tool}: no tool_input")
        return 0
    reasons = check(tool, tool_input)
    if reasons:
        return block(tool, reasons)
    log("allow", tool)
    return 0


if __name__ == "__main__":
    sys.exit(main())
