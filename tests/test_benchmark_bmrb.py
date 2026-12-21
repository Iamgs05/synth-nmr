"""Offline tests for scripts/benchmark_bmrb.py (no network access)."""

import importlib.util
import math
import sys
from pathlib import Path
from typing import Any

import pytest

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "benchmark_bmrb.py"
_spec = importlib.util.spec_from_file_location("benchmark_bmrb", _SCRIPT)
assert _spec is not None and _spec.loader is not None
bench = importlib.util.module_from_spec(_spec)
sys.modules["benchmark_bmrb"] = bench  # dataclasses resolve annotations via sys.modules
_spec.loader.exec_module(bench)

STAR = """\
data_test
save_shifts
   loop_
      _Atom_chem_shift.ID
      _Atom_chem_shift.Entity_ID
      _Atom_chem_shift.Seq_ID
      _Atom_chem_shift.Comp_ID
      _Atom_chem_shift.Atom_ID
      _Atom_chem_shift.Val
      _Atom_chem_shift.Assigned_chem_shift_list_ID

      1 1 1 MET N   38.9  1
      2 1 2 GLY HA2 3.90  1
      3 1 2 GLY HA3 4.10  1
      4 1 2 GLY CA  45.0  1
      5 1 2 GLY CG  99.0  1
      6 1 3 ALA CA  52.0  2
      7 2 3 ALA CA  70.0  1
      8 1 3 ALA "CB" 19.0 1
   stop_
save_
"""


def test_parse_uses_first_list_first_entity_and_averages_glycine(tmp_path: Any) -> None:
    path = tmp_path / "entry.str"
    path.write_text(STAR)
    exp = bench.parse_nmrstar_shifts(path)

    assert exp.shift_list_id == "1"
    assert exp.shifts[1] == {"N": 38.9}
    assert exp.shifts[2] == {"HA": pytest.approx(4.0), "CA": 45.0}  # CG ignored
    # list 2 and entity 2 are skipped; the quoted atom name is still read
    assert exp.shifts[3] == {"CB": 19.0}
    assert exp.residues == {1: "MET", 2: "GLY", 3: "ALA"}


def test_map_residues_handles_numbering_offset() -> None:
    bmrb = {1: "MET", 2: "GLN", 3: "ILE", 4: "PHE", 5: "VAL"}
    pdb = [(101, "MET"), (102, "GLN"), (103, "ILE"), (104, "PHE"), (105, "VAL")]
    mapping, identity = bench.map_residues(bmrb, pdb)
    assert mapping == {1: 101, 2: 102, 3: 103, 4: 104, 5: 105}
    assert identity == 1.0


def test_map_residues_flags_unrelated_proteins() -> None:
    bmrb = {i + 1: r for i, r in enumerate(["MET", "GLN", "ILE", "PHE", "VAL", "LYS", "THR"])}
    pdb = [(i + 1, r) for i, r in enumerate(["ALA", "GLY", "SER", "TRP", "ASP", "GLU", "PRO"])]
    _, identity = bench.map_residues(bmrb, pdb)
    assert identity < bench.MIN_IDENTITY


def test_summarize_metrics() -> None:
    m = bench.summarize([(1.0, 2.0), (2.0, 2.0), (3.0, 5.0)])
    assert m["n"] == 3
    assert m["rmse"] == pytest.approx(math.sqrt(5 / 3))
    assert m["mae"] == pytest.approx(1.0)
    assert m["bias"] == pytest.approx(1.0)
    assert -1.0 <= m["r"] <= 1.0
    assert bench.summarize([])["n"] == 0
