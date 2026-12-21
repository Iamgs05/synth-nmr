"""Keep CITATION.cff in step with the package version at each release."""

import re
from pathlib import Path

import tomllib

ROOT = Path(__file__).resolve().parents[1]


def test_citation_version_matches_pyproject() -> None:
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    citation = (ROOT / "CITATION.cff").read_text(encoding="utf-8")
    match = re.search(r"^version:\s*\"?([^\"\s]+)\"?\s*$", citation, re.MULTILINE)
    assert match is not None, "CITATION.cff has no version field"
    assert match.group(1) == project["project"]["version"], (
        "Update version and date-released in CITATION.cff when bumping the release"
    )


def test_citation_date_matches_changelog() -> None:
    """CITATION.cff's date must match the CHANGELOG entry for the same version.

    Both are written by hand, ahead of the release, and then the release slips.
    0.12.0 was prepared on 2026-12-15 and went out on the 20th with the old
    date still in both files, which is what a citation would have reported.
    """
    citation = (ROOT / "CITATION.cff").read_text(encoding="utf-8")
    version = re.search(r"^version:\s*\"?([^\"\s]+)\"?\s*$", citation, re.MULTILINE)
    released = re.search(r"^date-released:\s*\"?([0-9]{4}-[0-9]{2}-[0-9]{2})\"?", citation, re.M)
    assert version is not None and released is not None

    changelog = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    entry = re.search(
        rf"^## \[{re.escape(version.group(1))}\] - ([0-9]{{4}}-[0-9]{{2}}-[0-9]{{2}})",
        changelog,
        re.MULTILINE,
    )
    assert entry is not None, f"CHANGELOG has no dated entry for {version.group(1)}"
    assert entry.group(1) == released.group(1), (
        f"CITATION.cff says {released.group(1)}, CHANGELOG says {entry.group(1)}"
    )
