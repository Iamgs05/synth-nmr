"""The source guide script bundles the current files into one document."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPT = REPO_ROOT / "scripts" / "build_source_guide.py"


def test_build_source_guide_produces_expected_sections(tmp_path: Path) -> None:
    output = tmp_path / "build" / "source_guide.md"
    result = subprocess.run(
        [sys.executable, str(SCRIPT), "--output", str(output)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr

    guide = output.read_text(encoding="utf-8")
    assert len(guide) > 10_000

    # Every bundled file is present under a heading naming its source.
    assert "# synth-nmr source guide" in guide
    assert "# README.md" in guide
    assert "# ROADMAP.md" in guide
    science_pages = sorted((REPO_ROOT / "docs" / "science").glob("*.md"))
    assert science_pages
    for page in science_pages:
        assert f"# docs/science/{page.name}" in guide

    # The core modules contribute their public API docstrings.
    for module in (
        "chemical_shifts",
        "relaxation",
        "nmr",
        "j_coupling",
        "rdc",
        "trajectory",
    ):
        assert f"# API docstrings: synth_nmr.{module}" in guide
        assert f"Source: `synth_nmr/{module}.py`" in guide
    # A real docstring from the API, not just the headings.
    assert "## `predict_chemical_shifts`" in guide


def test_default_output_path_is_gitignored() -> None:
    gitignore = (REPO_ROOT / ".gitignore").read_text(encoding="utf-8")
    assert "build/" in gitignore.splitlines()
