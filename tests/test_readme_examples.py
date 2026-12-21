import re
from pathlib import Path
from typing import Any


def test_readme_quick_start_runs() -> None:
    """Keep the README's Python quick start runnable against a bundled structure."""
    base_dir = Path(__file__).resolve().parents[1]
    readme = (base_dir / "README.md").read_text(encoding="utf-8")
    quick_start = readme.split("## Quick Start", maxsplit=1)[1].split(
        "## Requirements", maxsplit=1
    )[0]
    match = re.search(r"```python\s*\n(.*?)\n```", quick_start, re.DOTALL)
    assert match is not None

    sample_structure = base_dir / "tests" / "data" / "test.pdb"
    code = match.group(1).replace(
        'strucio.load_structure("protein.pdb")',
        f"strucio.load_structure({str(sample_structure)!r})",
    )
    namespace: dict[str, Any] = {}
    exec(compile(code, str(base_dir / "README.md"), "exec"), namespace)

    for result_name in ("noes", "relaxation", "shifts", "j_couplings", "rdcs"):
        assert namespace[result_name]


def test_readme_images_exist() -> None:
    """Every image the README points at must be present in images/.

    The README references images by their raw.githubusercontent URL so they
    render on PyPI as well as GitHub, which means a typo or a renamed file
    shows up as a broken image for every visitor rather than as a failure
    here. This checks the file each URL names is actually committed.
    """
    base_dir = Path(__file__).resolve().parents[1]
    readme = (base_dir / "README.md").read_text(encoding="utf-8")
    referenced = set(re.findall(r"/master/images/([A-Za-z0-9_.-]+)", readme))
    assert referenced, "no images referenced from the README"
    # Compared against the directory listing rather than with Path.is_file():
    # macOS is case-insensitive, so is_file() accepts hero_shifts_LIGHT.png for
    # hero_shifts_light.png and the test would pass while GitHub, which is
    # case-sensitive, serves a broken image.
    present = {p.name for p in (base_dir / "images").iterdir() if p.is_file()}
    missing = sorted(name for name in referenced if name not in present)
    assert not missing, f"README references images that do not exist: {missing}"
