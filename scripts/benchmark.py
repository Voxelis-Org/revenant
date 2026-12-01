"""Offline benchmark manifests and comparisons: uv run python scripts/benchmark.py --help

Reads finished runs' reports and scene camera files only (no training, no Modal, no video).
See docs/benchmark.md for the commands and how to read the result.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pipeline.benchmark import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
