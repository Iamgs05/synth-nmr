"""
Data pipeline utility for downloading and parsing experimental BMRB chemical shifts.

This module provides functions to download NMR-STAR files from BMRB and PDB files
from RCSB, and parse them into a format suitable for training the Neural Shift Predictor.
"""

import logging
import os
import re
import urllib.request
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

import biotite.sequence as seq
import biotite.sequence.align as align
import biotite.structure as struc
import biotite.structure.io.pdb as pdb_io
import numpy as np

from synth_nmr.structure_utils import get_residue_info

logger = logging.getLogger(__name__)

# Matched structure/shift pairs used to train the neural shift predictor.
# Format: (PDB_ID, chain, BMRB_ID, protein name)
#
# Every pair was checked three ways before being listed here:
#   1. The BMRB entity sequence aligns to the named PDB chain at >= MIN_IDENTITY.
#      load_matched_dataset re-checks this on load and refuses pairs that fail,
#      so a wrong pairing cannot quietly become training labels.
#   2. The BMRB entry itself was read. Solid-state (magic-angle spinning),
#      urea-denatured, peptide-fragment and ligand-complex entries were rejected:
#      their shifts do not describe the folded, free protein the structure shows.
#      Sequence identity alone does not catch these, as such entries exist for
#      most of these proteins.
#   3. The structure is an X-ray structure of the same construct, and the protein
#      has no paramagnetic centre (which would dominate nearby shifts).
#
# These proteins are deliberately disjoint from the validation set in
# scripts/benchmark_bmrb.py (ubiquitin, GB1, GB3, BPTI, cutinase), so that
# benchmark accuracy is never reported on training data.
TRAINING_PAIRS = [
    ("1A2P", "A", 4964, "Barnase"),
    ("7RSA", "A", 4031, "Ribonuclease A"),
    ("2RN2", "A", 1657, "Ribonuclease H"),
    ("1POH", "A", 2371, "HPr"),
    ("1MJC", "A", 4296, "Cold-shock protein A"),
    ("1EY0", "A", 16585, "Staphylococcal nuclease"),
    ("3CHY", "A", 4083, "CheY"),
    ("1QLP", "A", 17804, "Alpha-1-antitrypsin"),
]

# A pair is refused when fewer than this fraction of aligned residues are
# identical, or when less than this fraction of the assigned BMRB residues map
# onto the structure.
MIN_IDENTITY = 0.95
MIN_COVERAGE = 0.80


def ensure_data_dir_exists(data_dir: str = "data") -> None:
    """Ensure that the data directory exists."""
    if not os.path.exists(data_dir):
        os.makedirs(data_dir)


def download_bmrb_file(bmrb_id: int, data_dir: str = "data") -> Optional[str]:
    """Downloads an NMR-STAR file from BMRB."""
    ensure_data_dir_exists(data_dir)
    filename = os.path.join(data_dir, f"bmr{bmrb_id}.str")

    if os.path.exists(filename):
        return filename

    url = f"https://bmrb.io/rest/bmrb/{bmrb_id}/nmr-star3"
    try:
        urllib.request.urlretrieve(url, filename)
        logger.info(f"Downloaded BMRB {bmrb_id} to {filename}")
        return filename
    except Exception as e:
        logger.error(f"Failed to download BMRB {bmrb_id}: {e}")
        return None


def download_pdb_file(pdb_id: str, data_dir: str = "data") -> Optional[str]:
    """Downloads a PDB file from RCSB."""
    ensure_data_dir_exists(data_dir)
    filename = os.path.join(data_dir, f"{pdb_id}.pdb")

    if os.path.exists(filename):
        return filename

    url = f"https://files.rcsb.org/download/{pdb_id}.pdb"
    try:
        urllib.request.urlretrieve(url, filename)
        logger.info(f"Downloaded PDB {pdb_id} to {filename}")
        return filename
    except Exception as e:
        logger.error(f"Failed to download PDB {pdb_id}: {e}")
        return None


def _iter_atom_chem_shift_rows(filepath: str) -> Iterator[Dict[str, str]]:
    """
    Yield each row of an NMR-STAR _Atom_chem_shift loop as {tag: value}.

    Note: scripts/benchmark_bmrb.py carries a stricter NMR-STAR tokenizer that
    also honours quoted values and multi-line text blocks. This reader splits on
    whitespace and keeps only rows whose field count matches the loop header,
    which is enough for the entries in TRAINING_PAIRS but skips rows containing
    quoted values with spaces.
    """
    try:
        with open(filepath) as f:
            lines = f.readlines()
    except OSError:
        logger.error(f"Could not read {filepath}")
        return

    in_atom_chem_shift_loop = False
    loop_headers: List[str] = []

    for line in lines:
        line = line.strip()
        if line == "loop_":
            in_atom_chem_shift_loop = False
            loop_headers = []

        elif line.startswith("_Atom_chem_shift.") and not in_atom_chem_shift_loop:
            loop_headers.append(line.split(".")[-1].strip())

        elif line == "stop_":
            in_atom_chem_shift_loop = False

        elif (
            len(loop_headers) > 0
            and not in_atom_chem_shift_loop
            and not line.startswith("save_")
            and not line.startswith("data_")
        ):
            in_atom_chem_shift_loop = True

        if (
            in_atom_chem_shift_loop
            and not (
                line.startswith("save_")
                or line.startswith("loop_")
                or line.startswith("stop_")
                or line.startswith("data_")
            )
            and len(line) > 0
        ):
            parts = re.split(r"\s+", line)
            if len(parts) == len(loop_headers):
                yield dict(zip(loop_headers, parts))


def parse_bmrb_residue_names(filepath: str) -> Dict[int, str]:
    """
    Parses an NMR-STAR file and extracts the residue type of each assigned residue.

    These names are what makes it possible to align a BMRB entry against a
    structure (see map_residues), rather than trusting that the two files number
    their residues the same way.

    Returns:
        A dictionary mapping: {seq_id: three_letter_residue_name}
    """
    residues: Dict[int, str] = {}
    for data in _iter_atom_chem_shift_rows(filepath):
        try:
            seq_id = int(data["Seq_ID"])
            comp_id = data["Comp_ID"]
        except (ValueError, KeyError):
            continue
        residues[seq_id] = comp_id.upper()
    return residues


def map_residues(
    bmrb_residues: Dict[int, str], pdb_residues: Sequence[Tuple[int, str]]
) -> Tuple[Dict[int, int], float]:
    """
    Align a BMRB entry to a structure and map BMRB seq_id -> PDB res_id.

    BMRB sequence IDs and PDB residue IDs frequently disagree: entries may number
    from the expression construct, from the mature protein, or with an offset of
    their own, and several otherwise valid entries share no residue numbers at all
    with the matching structure. Matching on residue number alone therefore
    attaches shifts to the wrong residues without any visible error.

    Only positions that align to an identical amino acid are mapped.

    Args:
        bmrb_residues: {seq_id: three_letter_name}, as parse_bmrb_residue_names gives.
        pdb_residues: (res_id, three_letter_name) per residue, in chain order.

    Returns:
        (mapping, identity), where identity is the fraction of aligned positions
        holding the same residue type. A low identity means the two files do not
        describe the same protein.
    """
    if not bmrb_residues or len(pdb_residues) == 0:
        return {}, 0.0

    bmrb_ids = sorted(bmrb_residues)
    bmrb_seq = seq.ProteinSequence("".join(_one_letter_code(bmrb_residues[i]) for i in bmrb_ids))
    pdb_seq = seq.ProteinSequence("".join(_one_letter_code(name) for _, name in pdb_residues))

    matrix = align.SubstitutionMatrix.std_protein_matrix()
    alignment = align.align_optimal(
        bmrb_seq,
        pdb_seq,
        matrix,
        gap_penalty=(-10, -1),
        terminal_penalty=False,
        max_number=1,
    )[0]

    mapping: Dict[int, int] = {}
    aligned = 0
    for i, j in alignment.trace:
        if i == -1 or j == -1:
            continue
        aligned += 1
        if str(bmrb_seq[i]) == str(pdb_seq[j]):
            mapping[bmrb_ids[i]] = pdb_residues[j][0]
    identity = len(mapping) / aligned if aligned else 0.0
    return mapping, identity


def _one_letter_code(res_name: str) -> str:
    """Three-letter residue name to one-letter code, 'X' for anything unknown."""
    try:
        return str(seq.ProteinSequence.convert_letter_3to1(res_name))
    except KeyError:
        return "X"


def parse_bmrb_shifts(filepath: str) -> Dict[int, Dict[str, float]]:
    """
    Parses an NMR-STAR file and extracts actual experimental chemical shifts.

    The keys are BMRB sequence IDs, which are not necessarily the residue IDs of
    the matching structure; use map_residues before comparing against predictions.

    Returns:
        A dictionary mapping: {seq_id: {atom_name: shift_value_ppm}}
    """
    experimental_shifts: Dict[int, Dict[str, float]] = {}

    # Store all values, then average if there are multiple (e.g. HA2/HA3 -> HA)
    experimental_shifts_collected: Dict[int, Dict[str, List[float]]] = {}

    for data in _iter_atom_chem_shift_rows(filepath):
        try:
            seq_id = int(data["Seq_ID"])
            atom_id_bmrb = data["Atom_ID"]
            atom_element_bmrb = data["Atom_type"]
            val = float(data["Val"])
        except (ValueError, KeyError):
            continue

        # Map BMRB atom names to standard NMR predictor names
        common_atom_name = None
        if atom_element_bmrb == "H" and atom_id_bmrb.startswith("HA"):
            common_atom_name = "HA"
        elif atom_element_bmrb == "C" and atom_id_bmrb == "CA":
            common_atom_name = "CA"
        elif atom_element_bmrb == "C" and atom_id_bmrb == "CB":
            common_atom_name = "CB"
        elif atom_element_bmrb == "C" and atom_id_bmrb == "C":
            common_atom_name = "C"
        elif atom_element_bmrb == "N" and atom_id_bmrb == "N":
            common_atom_name = "N"
        elif atom_element_bmrb == "H" and atom_id_bmrb == "H":
            common_atom_name = "H"

        if common_atom_name:
            if seq_id not in experimental_shifts_collected:
                experimental_shifts_collected[seq_id] = {}
            if common_atom_name not in experimental_shifts_collected[seq_id]:
                experimental_shifts_collected[seq_id][common_atom_name] = []
            experimental_shifts_collected[seq_id][common_atom_name].append(val)

    # Process collected shifts (average stereopairs like HA2/HA3)
    for seq_id, atom_data in experimental_shifts_collected.items():
        experimental_shifts[seq_id] = {}
        for common_atom_name, values in atom_data.items():
            if values:
                experimental_shifts[seq_id][common_atom_name] = float(np.mean(values))

    return experimental_shifts


def parse_bmrb_j_couplings(filepath: str) -> Dict[int, Dict[str, float]]:
    """
    Parses an NMR-STAR file and extracts actual experimental scalar J-couplings.

    Returns:
        A dictionary mapping: {seq_id: {coupling_code: value_hz}}
        Common codes: '3JHNHA', '3JHAHB', '3JCCG'
    """
    experimental_couplings: Dict[int, Dict[str, float]] = {}

    try:
        with open(filepath) as f:
            lines = f.readlines()
    except OSError:
        logger.error(f"Could not read {filepath}")
        return experimental_couplings

    in_coupling_loop = False
    loop_headers: List[str] = []

    for line in lines:
        line = line.strip()
        if line == "loop_":
            in_coupling_loop = False
            loop_headers = []

        elif line.startswith("_Coupling_constant.") and not in_coupling_loop:
            loop_headers.append(line.split(".")[-1].strip())

        elif line == "stop_":
            in_coupling_loop = False

        elif (
            len(loop_headers) > 0
            and not in_coupling_loop
            and not line.startswith("save_")
            and not line.startswith("data_")
        ):
            in_coupling_loop = True

        if (
            in_coupling_loop
            and not (
                line.startswith("save_")
                or line.startswith("loop_")
                or line.startswith("stop_")
                or line.startswith("data_")
            )
            and len(line) > 0
        ):
            parts = re.split(r"\s+", line)
            if len(parts) == len(loop_headers):
                data = dict(zip(loop_headers, parts))

                try:
                    # Some files use Seq_ID_1, others use Seq_ID
                    seq_id = int(data.get("Seq_ID_1", data.get("Seq_ID", 0)))
                    code = data.get("Code", "UNKNOWN").upper().replace("-", "").replace("_", "")
                    val = float(data["Val"])
                except (ValueError, KeyError):  # pragma: no cover
                    continue  # pragma: no cover

                if seq_id > 0:
                    if seq_id not in experimental_couplings:
                        experimental_couplings[seq_id] = {}
                    experimental_couplings[seq_id][code] = val

    return experimental_couplings


def parse_bmrb_restraints(filepath: str) -> List[Dict]:
    """
    Parses an NMR-STAR file and extracts distance restraints (NOEs).

    EDUCATIONAL BACKGROUND — NOE Restraints in NMR-STAR
    ───────────────────────────────────────────────────────────────────
    In the BMRB (BioMagResBank), NOE data is typically stored in
    distance_restraint loops. These loops define pairs of atoms and an
    upper distance bound (e.g., 5.0 Å) derived from the NOE intensity.

    This function extracts:
    1. Res ID and Atom Name for both atoms in the pair.
    2. The Target Value (distance) and Upper Limit.

    These are essential for calculating RPF (Recall, Precision, F-measure)
    scores, which assess how well a structure satisfies experimental NOEs.

    Returns:
        List[Dict]: List of restraints in a format compatible with RPF calculation.
    """
    restraints: List[Dict] = []

    try:
        with open(filepath) as f:
            lines = f.readlines()
    except OSError:
        logger.error(f"Could not read {filepath}")
        return restraints

    in_restraint_loop = False
    loop_headers: List[str] = []

    for line in lines:
        line = line.strip()
        if line == "loop_":
            in_restraint_loop = False
            loop_headers = []

        elif (
            line.startswith("_Gen_dist_constraint.") or line.startswith("_Dist_constraint.")
        ) and not in_restraint_loop:
            loop_headers.append(line.split(".")[-1].strip())

        elif line == "stop_":
            in_restraint_loop = False

        elif (
            len(loop_headers) > 0
            and not in_restraint_loop
            and not line.startswith("save_")
            and not line.startswith("data_")
        ):
            in_restraint_loop = True

        if (
            in_restraint_loop
            and not (
                line.startswith("save_")
                or line.startswith("loop_")
                or line.startswith("stop_")
                or line.startswith("data_")
            )
            and len(line) > 0
        ):
            parts = re.split(r"\s+", line)
            if len(parts) == len(loop_headers):
                data = dict(zip(loop_headers, parts))

                try:
                    # Map NMR-STAR 3.1 names to our internal dictionary
                    # Note: Field names can vary slightly between BMRB entries
                    seq_1 = int(data.get("Seq_ID_1", data.get("Entity_assembly_index_1", 0)))
                    seq_2 = int(data.get("Seq_ID_2", data.get("Entity_assembly_index_2", 0)))
                    restraint = {
                        "seq_1": seq_1,
                        "atom_1": data.get("Atom_ID_1", "H"),
                        "seq_2": seq_2,
                        "atom_2": data.get("Atom_ID_2", "H"),
                        "dist": float(
                            data.get("Target_value", data.get("Distance_upper_bound_val", 5.0))
                        ),
                    }
                    if seq_1 > 0 and seq_2 > 0:
                        restraints.append(restraint)
                except (ValueError, KeyError):  # pragma: no cover
                    continue  # pragma: no cover

    logger.info(f"Parsed {len(restraints)} distance restraints from {filepath}")
    return restraints


def load_matched_dataset(
    data_dir: str = "data",
    pairs: Optional[Sequence[Tuple[str, str, int, str]]] = None,
) -> List[Tuple[struc.AtomArray, Dict[int, Dict[str, float]]]]:
    """
    Downloads and prepares a list of (Structure, ExperimentalShifts) pairs.

    The shifts are keyed by the residue IDs *of the returned structure*, not by
    the BMRB sequence IDs, because the two numbering schemes often differ (see
    map_residues). The sequences are aligned, only residues that align to an
    identical amino acid keep their shifts, and a pair whose sequences disagree
    is refused instead of being handed back with mismatched labels.

    Args:
        data_dir: Directory used to cache downloaded PDB and BMRB files.
        pairs: (PDB_ID, chain, BMRB_ID, name) tuples; defaults to TRAINING_PAIRS.

    Returns:
        A list of (structure of the named chain, {res_id: {atom_name: ppm}}).
    """
    dataset = []

    for pdb_id, chain, bmrb_id, name in TRAINING_PAIRS if pairs is None else pairs:
        pdb_path = download_pdb_file(pdb_id, data_dir)
        bmrb_path = download_bmrb_file(bmrb_id, data_dir)

        if not pdb_path or not bmrb_path:
            logger.warning(f"Skipping pair ({pdb_id}, {bmrb_id}) due to download failure.")
            continue

        label = f"{name} ({pdb_id}:{chain}/bmr{bmrb_id})"
        try:
            struct = pdb_io.PDBFile.read(pdb_path).get_structure(model=1)
            # Pre-filter for the protein of the requested chain
            struct = struct[struc.filter_amino_acids(struct) & (struct.chain_id == chain)]
            if struct.array_length() == 0:
                logger.warning(f"{label}: no protein atoms found in chain {chain}.")
                continue

            shifts = parse_bmrb_shifts(bmrb_path)
            bmrb_residues = parse_bmrb_residue_names(bmrb_path)
            # structure_utils.get_residue_info is annotated, unlike
            # struc.get_residues, whose biotite 2.x return type carries an
            # unsolvable type variable that mypy cannot infer here.
            _, res_ids, res_names, _ = get_residue_info(struct)
            mapping, identity = map_residues(
                bmrb_residues, list(zip(res_ids.tolist(), res_names.tolist()))
            )

            assigned = [sid for sid, atoms in shifts.items() if atoms]
            coverage = sum(1 for sid in assigned if sid in mapping) / max(len(assigned), 1)
            if identity < MIN_IDENTITY or coverage < MIN_COVERAGE:
                logger.error(
                    f"{label} refused: sequence identity {identity:.2f}, coverage "
                    f"{coverage:.2f} (need {MIN_IDENTITY:.2f} / {MIN_COVERAGE:.2f}). "
                    "The entry and the structure do not describe the same protein."
                )
                continue

            mapped_shifts = {
                mapping[sid]: atoms for sid, atoms in shifts.items() if sid in mapping and atoms
            }
            if mapped_shifts:
                dataset.append((struct, mapped_shifts))
                logger.info(
                    f"Loaded {label}: {struc.get_residue_count(struct)} residues, "
                    f"{len(mapped_shifts)} assigned residues "
                    f"(identity {identity:.2f}, coverage {coverage:.2f})"
                )
        except Exception as e:
            logger.warning(f"Error parsing pair ({pdb_id}, {bmrb_id}): {e}")

    return dataset
