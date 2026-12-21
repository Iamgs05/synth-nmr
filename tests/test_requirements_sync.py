"""Keep the requirements files in step with pyproject.toml.

pyproject.toml is what pip installs from, so a requirement listed only in a
requirements file is never enforced, and a version cap that appears in one but
not the other is a trap: requirements.txt carried `numpy<2.0` while the package
itself allowed NumPy 2 and CI tested it.
"""

from pathlib import Path

import tomllib

ROOT = Path(__file__).resolve().parents[1]


def _parse(path: Path) -> dict[str, str]:
    """Map requirement name to its version specifier, ignoring comments."""
    out: dict[str, str] = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        name = line
        for char in "<>=!~[":
            name = name.split(char, 1)[0]
        out[name.strip().lower().replace("_", "-")] = line.replace(" ", "")
    return out


def _pyproject_requirements() -> dict[str, dict[str, str]]:
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    groups = {"runtime": project["dependencies"]}
    groups.update({name: deps for name, deps in project.get("optional-dependencies", {}).items()})
    parsed = {}
    for group, deps in groups.items():
        entry: dict[str, str] = {}
        for dep in deps:
            name = dep
            for char in "<>=!~[":
                name = name.split(char, 1)[0]
            entry[name.strip().lower().replace("_", "-")] = dep.replace(" ", "")
        parsed[group] = entry
    return parsed


def test_requirements_txt_matches_runtime_dependencies() -> None:
    assert _parse(ROOT / "requirements.txt") == _pyproject_requirements()["runtime"], (
        "requirements.txt and the [project] dependencies in pyproject.toml disagree"
    )


def test_requirements_dev_matches_dev_extra() -> None:
    declared = _parse(ROOT / "requirements-dev.txt")
    dev = _pyproject_requirements()["dev"]
    # requirements-dev.txt may add tools the extra does not need for an
    # install, but every pin in the extra has to appear here unchanged.
    for name, spec in dev.items():
        assert name in declared, (
            f"{name} is in the [dev] extra but missing from requirements-dev.txt"
        )
        assert declared[name] == spec, (
            f"{name} is pinned as {spec} in pyproject.toml but {declared[name]} in requirements-dev.txt"
        )
