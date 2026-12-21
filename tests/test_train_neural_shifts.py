"""Argument parsing for the neural-shifts training script."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPT = REPO_ROOT / "scripts" / "train_neural_shifts.py"


def test_help_works_and_has_no_experimental_data_flag() -> None:
    result = subprocess.run(
        [sys.executable, str(SCRIPT), "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "--experimental-data" not in result.stdout
    assert "--epochs" in result.stdout


def test_experimental_data_flag_is_rejected() -> None:
    """The no-op flag is gone: passing it is an error, not a silent no-op."""
    result = subprocess.run(
        [sys.executable, str(SCRIPT), "--experimental-data"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 2
    assert "unrecognized arguments" in result.stderr
