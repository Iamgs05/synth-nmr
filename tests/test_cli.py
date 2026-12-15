import os
import shutil
import subprocess

import pytest


def run_cli_commands(commands: list[str]) -> tuple[str, str]:
    """Run a series of commands in the synth-nmr-cli and return the output."""
    process = subprocess.Popen(
        ["python", "-m", "synth_nmr.synth_nmr_cli"] + commands,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        cwd=os.getcwd(),
    )
    stdout, stderr = process.communicate()
    return stdout, stderr


def test_cli_read_pdb() -> None:
    """Test the 'read pdb' command in the CLI."""
    pdb_file_path = os.path.abspath("tests/data/test.pdb")
    commands = ["read", "pdb", pdb_file_path]
    stdout, stderr = run_cli_commands(commands)
    assert f"Read PDB file: {pdb_file_path}" in stdout
    assert "Error" not in stderr


def test_cli_calculate_rdc() -> None:
    """Test the 'calculate rdc' command in the CLI."""
    pdb_file_path = os.path.abspath("tests/data/test.pdb")
    commands = ["read", "pdb", pdb_file_path, "calculate", "rdc"]
    stdout, stderr = run_cli_commands(commands)
    assert "ResID" in stdout
    assert "RDC" in stdout
    assert "Error" not in stderr


def test_cli_predict_shifts() -> None:
    """Test the 'predict shifts' command in the CLI."""
    pdb_file_path = os.path.abspath("tests/data/test.pdb")
    commands = ["read", "pdb", pdb_file_path, "predict", "shifts"]
    stdout, stderr = run_cli_commands(commands)
    assert "Chain" in stdout
    assert "ResID" in stdout
    assert "Error" not in stderr


def test_cli_calculate_j_coupling() -> None:
    """Test the 'calculate j-coupling' command in the CLI."""
    pdb_file_path = os.path.abspath("tests/data/test.pdb")
    commands = ["read", "pdb", pdb_file_path, "calculate", "j-coupling"]
    stdout, stderr = run_cli_commands(commands)
    assert "Chain" in stdout
    assert "ResID" in stdout
    assert "3J_HNHa" in stdout
    assert "Error" not in stderr


@pytest.mark.skipif(
    shutil.which("synth-nmr-cli") is None,
    reason="synth-nmr-cli is not installed (run: pip install -e .)",
)
@pytest.mark.parametrize(
    ("commands", "expected_output"),
    [
        (["calculate", "rdc", "10.0", "0.5"], "RDC"),
        (["predict", "shifts"], "ResID"),
        (["calculate", "j-coupling"], "3J_HNHa"),
    ],
)
def test_installed_cli_entrypoint(commands: list[str], expected_output: str) -> None:
    """Test the installed command used by the README examples."""
    pdb_file_path = os.path.abspath("tests/data/test.pdb")
    result = subprocess.run(
        ["synth-nmr-cli", "read", "pdb", pdb_file_path, *commands],
        capture_output=True,
        text=True,
        check=True,
    )
    assert expected_output in result.stdout
    assert "Error" not in result.stderr


def test_cli_no_pdb_error() -> None:
    """Test that an error is raised if no PDB is read."""
    commands = ["calculate", "rdc"]
    stdout, stderr = run_cli_commands(commands)
    assert "Error: No PDB file loaded" in stdout


def test_cli_bad_da_error() -> None:
    """Test that an error is raised with a bad Da value."""
    pdb_file_path = os.path.abspath("tests/data/test.pdb")
    commands = ["read", "pdb", pdb_file_path, "calculate", "rdc", "bad_value"]
    stdout, stderr = run_cli_commands(commands)
    assert "invalid float value" in stderr or "Error: Invalid value for Da" in stdout


def test_cli_bad_r_error() -> None:
    """Test that an error is raised with a bad R value."""
    pdb_file_path = os.path.abspath("tests/data/test.pdb")
    commands = ["read", "pdb", pdb_file_path, "calculate", "rdc", "10.0", "bad_value"]
    stdout, stderr = run_cli_commands(commands)
    assert "invalid float value" in stderr or "Error: Invalid value for R" in stdout


def test_cli_nonexistent_pdb() -> None:
    """Test that an error is raised with a nonexistent PDB file."""
    commands = ["read", "pdb", "nonexistent.pdb"]
    stdout, stderr = run_cli_commands(commands)
    assert "Error: Could not read" in stdout
