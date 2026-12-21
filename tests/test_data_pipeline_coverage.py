from typing import Any
from unittest.mock import patch

import biotite.structure as struc
import biotite.structure.io.pdb as pdb_io
import numpy as np
import pytest

from synth_nmr.data_pipeline import (
    download_bmrb_file,
    download_pdb_file,
    ensure_data_dir_exists,
    load_matched_dataset,
    parse_bmrb_j_couplings,
    parse_bmrb_shifts,
)


def test_ensure_data_dir_exists(tmp_path: Any) -> None:
    test_dir = tmp_path / "test_data_dir"
    ensure_data_dir_exists(str(test_dir))
    assert test_dir.exists()
    assert test_dir.is_dir()
    # Test when dir already exists
    ensure_data_dir_exists(str(test_dir))
    assert test_dir.exists()


@patch("urllib.request.urlretrieve")
def test_download_bmrb_file(mock_urlretrieve: Any, tmp_path: Any) -> None:
    test_dir = tmp_path / "data"
    test_dir.mkdir()

    # Not existing -> downloads
    res = download_bmrb_file(17769, str(test_dir))
    assert res == str(test_dir / "bmr17769.str")
    mock_urlretrieve.assert_called_once()

    # Create the file so it exists
    with open(res, "w") as f:
        f.write("dummy")

    # Exists -> doesn't download
    mock_urlretrieve.reset_mock()
    res2 = download_bmrb_file(17769, str(test_dir))
    assert res2 == res
    mock_urlretrieve.assert_not_called()


@patch("urllib.request.urlretrieve", side_effect=Exception("Network error"))
def test_download_bmrb_file_error(mock_urlretrieve: Any, tmp_path: Any) -> None:
    res = download_bmrb_file(99999, str(tmp_path))
    assert res is None


@patch("urllib.request.urlretrieve")
def test_download_pdb_file(mock_urlretrieve: Any, tmp_path: Any) -> None:
    test_dir = tmp_path / "data"
    test_dir.mkdir()

    # Not existing -> downloads
    res = download_pdb_file("1D3Z", str(test_dir))
    assert res == str(test_dir / "1D3Z.pdb")
    mock_urlretrieve.assert_called_once()

    # Create the file so it exists
    with open(res, "w") as f:
        f.write("dummy")

    # Exists -> doesn't download
    mock_urlretrieve.reset_mock()
    res2 = download_pdb_file("1D3Z", str(test_dir))
    assert res2 == res
    mock_urlretrieve.assert_not_called()


@patch("urllib.request.urlretrieve", side_effect=Exception("Network error"))
def test_download_pdb_file_error(mock_urlretrieve: Any, tmp_path: Any) -> None:
    res = download_pdb_file("ERROR", str(tmp_path))
    assert res is None


def test_parse_bmrb_shifts(tmp_path: Any) -> None:
    bmrb_content = """
data_17769
save_shift_list
   loop_
      _Atom_chem_shift.ID
      _Atom_chem_shift.Seq_ID
      _Atom_chem_shift.Comp_index_ID
      _Atom_chem_shift.Atom_ID
      _Atom_chem_shift.Atom_type
      _Atom_chem_shift.Val
      1    1    MET    H     H      8.2
      2    1    MET    CA    C      55.3
      3    1    MET    HA2   H      4.2
      4    1    MET    HA3   H      4.4
      5    2    GLN    N     N      120.1
   stop_
save_
"""
    bmrb_file = tmp_path / "test.str"
    bmrb_file.write_text(bmrb_content)

    shifts = parse_bmrb_shifts(str(bmrb_file))

    assert 1 in shifts
    assert 2 in shifts

    assert shifts[1]["H"] == 8.2
    assert shifts[1]["CA"] == 55.3
    # HA2 and HA3 should average to (4.2+4.4)/2 = 4.3
    assert shifts[1]["HA"] == pytest.approx(4.3)

    assert shifts[2]["N"] == 120.1


def test_parse_bmrb_shifts_io_error() -> None:
    shifts = parse_bmrb_shifts("non_existent_file.str")
    assert shifts == {}


def _write_star(path: Any, residues: Any, offset: Any = 0) -> None:
    """Minimal NMR-STAR file assigning N and CA to each residue."""
    header = [
        "data_test",
        "save_shifts",
        "   loop_",
        "      _Atom_chem_shift.Seq_ID",
        "      _Atom_chem_shift.Comp_ID",
        "      _Atom_chem_shift.Atom_ID",
        "      _Atom_chem_shift.Atom_type",
        "      _Atom_chem_shift.Val",
        "",
    ]
    rows = []
    for i, name in enumerate(residues, start=1):
        rows.append(f"      {i + offset} {name} N N 120.0")
        rows.append(f"      {i + offset} {name} CA C 55.0")
    path.write_text("\n".join(header + rows + ["   stop_", "save_", ""]))


def _structure(residues: Any, first_res_id: Any = 1, chain: Any = "A") -> struc.AtomArray:
    """Build a one-atom-per-residue AtomArray for the given residue names."""
    atoms = struc.AtomArray(len(residues))
    atoms.coord = np.zeros((len(residues), 3), dtype=np.float32)
    atoms.chain_id = np.array([chain] * len(residues))
    atoms.res_id = np.arange(first_res_id, first_res_id + len(residues))
    atoms.res_name = np.array(list(residues))
    atoms.atom_name = np.array(["CA"] * len(residues))
    atoms.element = np.array(["C"] * len(residues))
    return atoms


UBQ_START = ["MET", "GLN", "ILE", "PHE", "VAL", "LYS", "THR", "LEU", "THR", "GLY"]


def _patch_downloads(monkeypatch: Any, pdb_path: Any, star_path: Any) -> None:
    monkeypatch.setattr("synth_nmr.data_pipeline.download_pdb_file", lambda *a, **k: str(pdb_path))
    monkeypatch.setattr(
        "synth_nmr.data_pipeline.download_bmrb_file", lambda *a, **k: str(star_path)
    )


def _write_pdb(path: Any, atoms: Any) -> None:
    pdb_file = pdb_io.PDBFile()
    pdb_file.set_structure(atoms)
    pdb_file.write(str(path))


PAIRS = [("TEST", "A", 12345, "Test protein")]


def test_load_matched_dataset_renumbers_shifts_onto_structure(
    tmp_path: Any, monkeypatch: Any
) -> None:
    """Shifts come back keyed by PDB residue ID even when BMRB numbers differ."""
    star_path = tmp_path / "entry.str"
    pdb_path = tmp_path / "entry.pdb"
    # BMRB numbers this protein 101..110; the structure numbers it 1..10.
    _write_star(star_path, UBQ_START, offset=100)
    _write_pdb(pdb_path, _structure(UBQ_START, first_res_id=1))
    _patch_downloads(monkeypatch, pdb_path, star_path)

    dataset = load_matched_dataset(str(tmp_path), pairs=PAIRS)

    assert len(dataset) == 1
    _, shifts = dataset[0]
    assert sorted(shifts) == list(range(1, 11))
    assert shifts[1]["CA"] == pytest.approx(55.0)


def test_load_matched_dataset_refuses_mismatched_protein(
    tmp_path: Any, monkeypatch: Any, caplog: Any
) -> None:
    """A BMRB entry for a different protein is refused, not returned."""
    star_path = tmp_path / "entry.str"
    pdb_path = tmp_path / "entry.pdb"
    _write_star(star_path, UBQ_START)
    _write_pdb(pdb_path, _structure(["ALA", "GLY", "SER", "TRP", "ASP", "GLU", "PRO", "ARG"]))
    _patch_downloads(monkeypatch, pdb_path, star_path)

    dataset = load_matched_dataset(str(tmp_path), pairs=PAIRS)

    assert dataset == []
    assert "refused" in caplog.text


def test_load_matched_dataset_selects_requested_chain(tmp_path: Any, monkeypatch: Any) -> None:
    """Only the named chain is returned, so labels cannot land on a second copy."""
    star_path = tmp_path / "entry.str"
    pdb_path = tmp_path / "entry.pdb"
    _write_star(star_path, UBQ_START)
    chain_a = _structure(UBQ_START, first_res_id=1, chain="A")
    chain_b = _structure(UBQ_START, first_res_id=1, chain="B")
    _write_pdb(pdb_path, chain_a + chain_b)
    _patch_downloads(monkeypatch, pdb_path, star_path)

    dataset = load_matched_dataset(str(tmp_path), pairs=PAIRS)

    assert len(dataset) == 1
    structure, _ = dataset[0]
    assert set(structure.chain_id) == {"A"}


@patch("synth_nmr.data_pipeline.download_pdb_file")
@patch("synth_nmr.data_pipeline.download_bmrb_file")
def test_load_matched_dataset_download_fail(
    mock_download_bmrb: Any, mock_download_pdb: Any, tmp_path: Any
) -> None:
    mock_download_pdb.return_value = None
    mock_download_bmrb.return_value = None

    dataset = load_matched_dataset(str(tmp_path), pairs=PAIRS)
    assert len(dataset) == 0


@patch("synth_nmr.data_pipeline.download_pdb_file")
@patch("synth_nmr.data_pipeline.download_bmrb_file")
def test_load_matched_dataset_parse_fail(
    mock_download_bmrb: Any, mock_download_pdb: Any, tmp_path: Any
) -> None:
    mock_download_pdb.return_value = "dummy.pdb"
    mock_download_bmrb.return_value = "dummy.str"

    # exception on pdB read
    with patch("biotite.structure.io.pdb.PDBFile.read", side_effect=Exception("Read Error")):
        dataset = load_matched_dataset(str(tmp_path), pairs=PAIRS)

    assert len(dataset) == 0


def test_training_pairs_are_four_tuples() -> None:
    """Each entry carries the chain and a name, as load_matched_dataset expects."""
    from synth_nmr.data_pipeline import TRAINING_PAIRS

    assert TRAINING_PAIRS
    for pdb_id, chain, bmrb_id, name in TRAINING_PAIRS:
        assert len(pdb_id) == 4 and pdb_id.isupper()
        assert chain and isinstance(chain, str)
        assert isinstance(bmrb_id, int)
        assert name


def test_training_and_benchmark_sets_are_disjoint() -> None:
    """Benchmark accuracy must not be reported on training proteins."""
    from synth_nmr.data_pipeline import TRAINING_PAIRS

    benchmark_pdb_ids = {"1UBQ", "1PGA", "1IGD", "5PTI", "1CEX"}
    training_pdb_ids = {pdb_id for pdb_id, _, _, _ in TRAINING_PAIRS}
    assert training_pdb_ids.isdisjoint(benchmark_pdb_ids)


def test_parse_bmrb_shifts_invalid_data(tmp_path: Any) -> None:
    from synth_nmr.data_pipeline import parse_bmrb_shifts

    csv_path = tmp_path / "test.csv"

    # Create a mock CSV that has the columns but bad data that triggers the ValueError exception block inside the data parser
    csv_path.write_text(
        """loop_
_Atom_chem_shift.ID
_Atom_chem_shift.Comp_index_ID
_Atom_chem_shift.Seq_ID
_Atom_chem_shift.Atom_ID
_Atom_chem_shift.Atom_type
_Atom_chem_shift.Val
_Atom_chem_shift.Value_err
1 ALA 1 H H INVALID_FLOAT 0.0
2 ALA 1 CA C 50.0 0.0
3 ALA 1 CB C 15.0 0.0
4 ALA 1 C C 170.0 0.0
stop_
"""
    )

    shifts = parse_bmrb_shifts(str(csv_path))

    # Verify the shifts map successfully grabbed the CA, CB, and C and skipped the invalid H
    assert 1 in shifts
    assert "CA" in shifts[1]
    assert "CB" in shifts[1]
    assert "C" in shifts[1]
    assert "H" not in shifts[1]


def test_parse_bmrb_j_couplings(tmp_path: Any) -> None:
    bmrb_content = """
data_17769
save_coupling_list
   loop_
      _Coupling_constant.ID
      _Coupling_constant.Seq_ID_1
      _Coupling_constant.Comp_index_ID_1
      _Coupling_constant.Atom_ID_1
      _Coupling_constant.Seq_ID_2
      _Coupling_constant.Comp_index_ID_2
      _Coupling_constant.Atom_ID_2
      _Coupling_constant.Code
      _Coupling_constant.Val
      1    1    MET    H     1    MET    HA     3JHNHA    7.5
      2    2    GLN    CA    2    GLN    CB     3JHAHB    4.2
   stop_
save_
"""
    bmrb_file = tmp_path / "test_j.str"
    bmrb_file.write_text(bmrb_content)

    couplings = parse_bmrb_j_couplings(str(bmrb_file))

    assert 1 in couplings
    assert "3JHNHA" in couplings[1]
    assert couplings[1]["3JHNHA"] == 7.5

    assert 2 in couplings
    assert "3JHAHB" in couplings[2]
    assert couplings[2]["3JHAHB"] == 4.2


def test_parse_bmrb_j_couplings_io_error() -> None:
    from synth_nmr.data_pipeline import parse_bmrb_j_couplings

    couplings = parse_bmrb_j_couplings("non_existent_j.str")
    assert couplings == {}


def test_parse_bmrb_shifts_atom_types(tmp_path: Any) -> None:
    from synth_nmr.data_pipeline import parse_bmrb_shifts

    bmrb_content = """
loop_
_Atom_chem_shift.ID
_Atom_chem_shift.Seq_ID
_Atom_chem_shift.Atom_ID
_Atom_chem_shift.Atom_type
_Atom_chem_shift.Val
1 5 N N 115.0
2 5 H H 8.5
stop_
"""
    bmrb_file = tmp_path / "test_atoms.str"
    bmrb_file.write_text(bmrb_content)

    shifts = parse_bmrb_shifts(str(bmrb_file))
    assert 5 in shifts
    assert shifts[5]["N"] == 115.0
    assert shifts[5]["H"] == 8.5


def test_parse_bmrb_restraints(tmp_path: Any) -> None:
    from synth_nmr.data_pipeline import parse_bmrb_restraints

    bmrb_content = """
data_restraints
save_dist_constraints
   loop_
      _Gen_dist_constraint.ID
      _Gen_dist_constraint.Seq_ID_1
      _Gen_dist_constraint.Atom_ID_1
      _Gen_dist_constraint.Seq_ID_2
      _Gen_dist_constraint.Atom_ID_2
      _Gen_dist_constraint.Target_value
      1    1    H     10    HA    5.0
      2    5    N     15    H     4.5
   stop_
save_
"""
    bmrb_file = tmp_path / "test_restraints.str"
    bmrb_file.write_text(bmrb_content)

    restraints = parse_bmrb_restraints(str(bmrb_file))

    assert len(restraints) == 2
    assert restraints[0]["seq_1"] == 1
    assert restraints[0]["atom_1"] == "H"
    assert restraints[0]["seq_2"] == 10
    assert restraints[0]["atom_2"] == "HA"
    assert restraints[0]["dist"] == 5.0

    assert restraints[1]["seq_1"] == 5
    assert restraints[1]["atom_1"] == "N"
    assert restraints[1]["seq_2"] == 15
    assert restraints[1]["atom_2"] == "H"
    assert restraints[1]["dist"] == 4.5


def test_parse_bmrb_restraints_io_error() -> None:
    from synth_nmr.data_pipeline import parse_bmrb_restraints

    restraints = parse_bmrb_restraints("non_existent_restraints.str")
    assert restraints == []
