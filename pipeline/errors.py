"""Errors shared by the pipeline steps (Requirements 1.5, 6.5, 9.7, 12.4)."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

Stage = Literal["probe", "frames", "cameras", "train", "clean", "check"]
ToolFailureKind = Literal["missing", "exit", "timeout", "no_output"]


class StageError(Exception):
    """A failure the Owner can hit: names the Stage, what happened and plain capture advice."""

    def __init__(self, stage: Stage, description: str, advice: str) -> None:
        super().__init__(f"{stage}: {description}")
        self.stage: Stage = stage
        self.description = description
        self.advice = advice


class UsageError(Exception):
    """A bad command line or Run_Folder; the CLI exits 2 before any step. The message goes to stderr."""


class ColmapFormatError(ValueError):
    """A COLMAP model file that Model_IO refuses. Names the file (Requirements 6.5-6.7)."""

    def __init__(self, path: Path, message: str) -> None:
        super().__init__(f"{path}: {message}")
        self.path = Path(path)
        self.message = message


class PlyFormatError(ValueError):
    """A Splat_PLY file that PLY_IO refuses. Names the file and the first fault (Requirements 12.4-12.7)."""

    def __init__(self, path: Path, message: str) -> None:
        super().__init__(f"{path}: {message}")
        self.path = Path(path)
        self.message = message


class ToolFailure(Exception):
    """Raised by a real tool (ffprobe, ffmpeg, COLMAP); the calling step turns it into a StageError."""

    def __init__(
        self,
        kind: ToolFailureKind,
        command: str,
        exit_code: int | None = None,
        seconds: float = 0.0,
    ) -> None:
        detail = {
            "missing": "the program was not found",
            "exit": f"exit code {exit_code}",
            "timeout": f"timed out after {seconds:.1f} s",
            "no_output": "it produced no output",
        }[kind]
        super().__init__(f"{command}: {detail}")
        self.kind: ToolFailureKind = kind
        self.command = command
        self.exit_code = exit_code
        self.seconds = seconds


class SpendNotApproved(RuntimeError):
    """The Spend_Gate failed: REVENANT_APPROVED_SPEND is not exactly "1" (Requirement 9.7)."""
