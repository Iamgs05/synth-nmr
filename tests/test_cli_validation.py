import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any


def run_cli_commands(commands: Any, cwd: Any = None) -> tuple[str, str]:
    """Run a series of commands in the synth-nmr-cli and return the output."""
    process = subprocess.Popen(
        [sys.executable, "-m", "synth_nmr.synth_nmr_cli"] + commands,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        cwd=cwd or os.getcwd(),
        env={**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1])},
    )
    stdout, stderr = process.communicate()
    return stdout, stderr


def test_cli_validate_structure() -> None:
    """Test 'validate structure' command in the CLI."""
    pdb_file_path = os.path.abspath("tests/data/test.pdb")
    commands = ["read", "pdb", pdb_file_path, "validate", "structure"]
    stdout, stderr = run_cli_commands(commands)

    assert "Structural Validation (C-beta deviations):" in stdout
    assert "Total residues checked:" in stdout
    assert "Error" not in stderr


def test_cli_validate_shifts(tmp_path: Any) -> None:
    """Test 'validate shifts' command in the CLI.

    The CLI runs in a subprocess, so patching download_bmrb_file in this process
    would do nothing. Instead the subprocess runs in a temporary directory with
    the BMRB entry already in its ./data cache, so download_bmrb_file returns the
    local copy: no network, and nothing written into the repository.
    """
    cache = tmp_path / "data"
    cache.mkdir()
    shutil.copy(Path(__file__).parent / "data" / "bmr17769.str", cache / "bmr17769.str")

    pdb_file_path = os.path.abspath("tests/data/test.pdb")
    commands = ["read", "pdb", pdb_file_path, "validate", "shifts", "17769"]
    stdout, stderr = run_cli_commands(commands, cwd=str(tmp_path))

    assert "Validation against BMRB 17769:" in stdout
    assert "Chemical Shift R-factor (CA):" in stdout
    assert "Traceback" not in stderr


def test_cli_validate_no_pdb_error() -> None:
    """Test that 'validate' command fails without loading a PDB."""
    commands = ["validate", "structure"]
    stdout, stderr = run_cli_commands(commands)
    assert "Error: No PDB file loaded" in stdout


def test_cli_validate_unknown_subcommand() -> None:
    """Test 'validate' with unknown subcommand."""
    pdb_file_path = os.path.abspath("tests/data/test.pdb")
    commands = ["read", "pdb", pdb_file_path, "validate", "unknown"]
    stdout, stderr = run_cli_commands(commands)
    # With argparse, 'unknown' is an invalid choice for the 'validate' subparser
    assert "invalid choice" in stderr or "Error: Unknown validate subcommand" in stdout
