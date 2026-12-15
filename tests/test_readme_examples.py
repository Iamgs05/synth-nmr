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
