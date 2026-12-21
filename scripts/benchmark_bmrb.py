"""
Benchmark synth-nmr chemical shift predictions against experimental BMRB data.

For each (PDB, BMRB) pair in the benchmark set this script:

1. Downloads the PDB coordinates and the NMR-STAR entry (cached on disk).
2. Reads the first assigned chemical shift list of the BMRB entry.
3. Aligns the BMRB sequence to the PDB chain sequence and refuses the pair if
   they do not describe the same protein (the main way a benchmark like this
   silently goes wrong: a wrong pairing still produces numbers).
4. Predicts backbone shifts with each requested method.
5. Reports N, RMSE, MAE, mean error (bias) and Pearson r per nucleus, overall
   and per protein.

A large per-protein bias for one nucleus (e.g. CA/CB off by ~2 ppm together)
usually means a referencing problem in the BMRB entry rather than a predictor
error; consider re-referencing (e.g. with LACS or PANAV) before drawing
conclusions from such an entry.

Usage:
    python scripts/benchmark_bmrb.py
    python scripts/benchmark_bmrb.py --methods empirical neural
    python scripts/benchmark_bmrb.py --pairs my_pairs.csv --markdown results.md --json results.json

The pairs CSV needs the columns pdb_id, chain, bmrb_id and name.

TODO (to turn this scaffold into a publishable validation):
- Expand the benchmark set to a standard test set (e.g. the SPARTA+ or SHIFTX2
  test proteins), keeping only X-ray structures at <= 2.0 A resolution.
- Make sure no benchmark protein appears in the neural model's training set.
- Re-reference entries with a systematic CA/CB offset.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import re
import sys
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Iterable, Iterator, Sequence

import biotite.structure as struc
import biotite.structure.io.pdb as pdb_io
import numpy as np

from synth_nmr.data_pipeline import MIN_COVERAGE, MIN_IDENTITY, map_residues

logger = logging.getLogger("benchmark_bmrb")

NUCLEI = ("N", "H", "CA", "CB", "C", "HA")

# Seed benchmark set: X-ray structures (1.0-2.1 A) paired with solution-state
# shifts of the folded protein. Each pair was checked for sequence identity AND
# by reading the BMRB entry: identity alone does not catch solid-state (MAS),
# denatured (urea) or peptide-fragment entries, all of which exist for these
# proteins and would distort the benchmark. Expand with the same care.
DEFAULT_PAIRS: tuple[tuple[str, str, int, str], ...] = (
    ("1UBQ", "A", 5387, "Ubiquitin"),
    ("1PGA", "A", 7280, "GB1"),
    ("1IGD", "A", 18531, "GB3"),
    ("5PTI", "A", 4968, "BPTI"),
    ("1CEX", "A", 4101, "Cutinase"),
)

DEFAULT_CACHE = (
    Path(os.environ.get("SYNTH_NMR_CACHE", Path.home() / ".cache" / "synth-nmr")) / "bmrb-benchmark"
)

PDB_URL = "https://files.rcsb.org/download/{pdb_id}.pdb"
BMRB_URL = "https://bmrb.io/ftp/pub/bmrb/entry_directories/bmr{bmrb_id}/bmr{bmrb_id}_3.str"


# --------------------------------------------------------------------------- data


@dataclass(frozen=True)
class BenchmarkPair:
    pdb_id: str
    chain: str
    bmrb_id: int
    name: str


@dataclass
class ExperimentalShifts:
    """Shifts from one assigned chemical shift list of a BMRB entry."""

    # seq_id -> three-letter residue name
    residues: dict[int, str]
    # seq_id -> {nucleus: ppm}
    shifts: dict[int, dict[str, float]]
    shift_list_id: str


@dataclass
class PairResult:
    pair: BenchmarkPair
    identity: float
    coverage: float
    # method -> nucleus -> list of (experimental, predicted)
    values: dict[str, dict[str, list[tuple[float, float]]]] = field(default_factory=dict)


# ----------------------------------------------------------------------- download


def fetch(url: str, path: Path) -> Path:
    """Download url to path unless it is already cached."""
    if path.exists() and path.stat().st_size > 0:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    logger.info("Downloading %s", url)
    tmp = path.with_suffix(path.suffix + ".part")
    with urllib.request.urlopen(url, timeout=60) as response, open(tmp, "wb") as out:
        out.write(response.read())
    tmp.replace(path)
    return path


# ---------------------------------------------------------------- NMR-STAR parsing


# A STAR value is single-quoted, double-quoted, or bare. A quote only closes the
# value when whitespace (or end of line) follows it, so apostrophes inside values
# -- common in BMRB author names and in "O5'" style atom names -- are kept.
# shlex cannot express that rule and fails on such entries.
_TOKEN_RE = re.compile(
    r"""'(?P<sq>(?:[^']|'(?=\S))*)'(?=\s|$)
      | "(?P<dq>(?:[^"]|"(?=\S))*)"(?=\s|$)
      | (?P<bare>\S+)""",
    re.VERBOSE,
)


def _tokenize(lines: Iterable[str]) -> Iterator[str]:
    """Split NMR-STAR text into tokens, honouring quotes and ';' text blocks."""
    in_block = False
    block: list[str] = []
    for raw in lines:
        if in_block:
            if raw.startswith(";"):
                yield "\n".join(block)
                block = []
                in_block = False
                remainder = raw[1:].strip()
            else:
                block.append(raw.rstrip("\n"))
                continue
        else:
            if raw.startswith(";"):
                in_block = True
                first = raw[1:].rstrip("\n")
                block = [first] if first.strip() else []
                continue
            remainder = raw.strip()
        if not remainder or remainder.startswith("#"):
            continue
        for match in _TOKEN_RE.finditer(remainder):
            yield next(g for g in match.groups() if g is not None)


def _iter_loops(lines: Iterable[str], category: str) -> Iterator[tuple[list[str], list[list[str]]]]:
    """Yield (tags, rows) for every loop whose tags belong to category."""
    tokens = _tokenize(lines)
    for token in tokens:
        if token != "loop_":
            continue
        tags: list[str] = []
        values: list[str] = []
        for token in tokens:  # noqa: B020 - walking the same token stream
            if token == "stop_":
                break
            if token.startswith("_") and not values:
                tags.append(token)
            else:
                values.append(token)
        if not tags or not tags[0].startswith(f"_{category}."):
            continue
        width = len(tags)
        rows = [values[i : i + width] for i in range(0, len(values) - width + 1, width)]
        yield [t.split(".", 1)[1] for t in tags], rows


def _common_nucleus(atom_id: str) -> str | None:
    """Map a BMRB atom name onto the nuclei the predictors report."""
    if atom_id in ("N", "H", "CA", "CB", "C"):
        return atom_id
    if atom_id in ("HA", "HA2", "HA3"):  # glycine HA2/HA3 are averaged
        return "HA"
    return None


def parse_nmrstar_shifts(path: Path, shift_list_id: str | None = None) -> ExperimentalShifts:
    """Read backbone shifts from the first (or the given) assigned shift list."""
    with open(path, encoding="utf-8", errors="replace") as handle:
        lines = handle.readlines()

    collected: dict[int, dict[str, list[float]]] = {}
    residues: dict[int, str] = {}
    chosen_list: str | None = shift_list_id

    for tags, rows in _iter_loops(lines, "Atom_chem_shift"):
        col = {t: i for i, t in enumerate(tags)}
        for row in rows:
            list_id = row[col["Assigned_chem_shift_list_ID"]]
            if chosen_list is None:
                chosen_list = list_id
            if list_id != chosen_list:
                continue
            # Only the first entity (the protein of interest in single-chain entries).
            if "Entity_ID" in col and row[col["Entity_ID"]] not in ("1", "."):
                continue
            nucleus = _common_nucleus(row[col["Atom_ID"]])
            if nucleus is None:
                continue
            try:
                seq_id = int(row[col["Seq_ID"]])
                value = float(row[col["Val"]])
            except ValueError:
                continue
            residues[seq_id] = row[col["Comp_ID"]].upper()
            collected.setdefault(seq_id, {}).setdefault(nucleus, []).append(value)

    shifts = {
        sid: {nuc: float(np.mean(vals)) for nuc, vals in atoms.items()}
        for sid, atoms in collected.items()
    }
    return ExperimentalShifts(residues=residues, shifts=shifts, shift_list_id=chosen_list or "?")


# ---------------------------------------------------------------- sequence mapping

# map_residues, MIN_IDENTITY and MIN_COVERAGE live in the package so that the
# training pipeline and this benchmark refuse mismatched pairs by the same rule.


# --------------------------------------------------------------------- predictors

ShiftDict = dict[str, dict[int, dict[str, float]]]
Predictor = Callable[[struc.AtomArray], ShiftDict]


def _empirical(structure: struc.AtomArray) -> ShiftDict:
    from synth_nmr.chemical_shifts import predict_empirical_shifts

    return predict_empirical_shifts(structure)


def _default(structure: struc.AtomArray) -> ShiftDict:
    """What users get from predict_chemical_shifts (SHIFTX2 if installed)."""
    from synth_nmr.chemical_shifts import predict_chemical_shifts

    return predict_chemical_shifts(structure)


def _neural(structure: struc.AtomArray) -> ShiftDict:
    from synth_nmr.neural_shifts import NeuralShiftPredictor

    return NeuralShiftPredictor().predict(structure)


PREDICTORS: dict[str, Predictor] = {
    "empirical": _empirical,
    "default": _default,
    "neural": _neural,
}


# ------------------------------------------------------------------------ metrics


def summarize(pairs: Sequence[tuple[float, float]]) -> dict[str, float]:
    """N, RMSE, MAE, mean error (predicted - experimental) and Pearson r."""
    if not pairs:
        return {
            "n": 0,
            "rmse": float("nan"),
            "mae": float("nan"),
            "bias": float("nan"),
            "r": float("nan"),
        }
    exp, pred = np.asarray(pairs, dtype=float).T
    err = pred - exp
    r = float(np.corrcoef(exp, pred)[0, 1]) if len(exp) > 2 and np.std(pred) > 0 else float("nan")
    return {
        "n": int(len(err)),
        "rmse": float(np.sqrt(np.mean(err**2))),
        "mae": float(np.mean(np.abs(err))),
        "bias": float(np.mean(err)),
        "r": r,
    }


# --------------------------------------------------------------------------- run


def load_pairs(path: Path | None) -> list[BenchmarkPair]:
    if path is None:
        return [BenchmarkPair(*row) for row in DEFAULT_PAIRS]
    with open(path, newline="") as handle:
        return [
            BenchmarkPair(r["pdb_id"].upper(), r["chain"], int(r["bmrb_id"]), r["name"])
            for r in csv.DictReader(handle)
        ]


def evaluate_pair(pair: BenchmarkPair, methods: Sequence[str], cache: Path) -> PairResult | None:
    pdb_path = fetch(PDB_URL.format(pdb_id=pair.pdb_id), cache / f"{pair.pdb_id}.pdb")
    star_path = fetch(BMRB_URL.format(bmrb_id=pair.bmrb_id), cache / f"bmr{pair.bmrb_id}_3.str")

    structure = pdb_io.PDBFile.read(str(pdb_path)).get_structure(model=1)
    structure = structure[struc.filter_amino_acids(structure) & (structure.chain_id == pair.chain)]
    if structure.array_length() == 0:
        logger.error("%s: no protein atoms in chain %s", pair.pdb_id, pair.chain)
        return None

    experimental = parse_nmrstar_shifts(star_path)
    res_ids, res_names = struc.get_residues(structure)
    mapping, identity = map_residues(
        experimental.residues, list(zip(res_ids.tolist(), res_names.tolist()))
    )
    with_shifts = [sid for sid in experimental.shifts if experimental.shifts[sid]]
    coverage = sum(1 for sid in with_shifts if sid in mapping) / max(len(with_shifts), 1)

    label = f"{pair.name} ({pair.pdb_id}:{pair.chain} / bmr{pair.bmrb_id})"
    if identity < MIN_IDENTITY or coverage < MIN_COVERAGE:
        logger.error(
            "%s refused: identity %.2f, coverage %.2f (need %.2f / %.2f)",
            label,
            identity,
            coverage,
            MIN_IDENTITY,
            MIN_COVERAGE,
        )
        return None
    logger.info(
        "%s: identity %.2f, coverage %.2f, shift list %s",
        label,
        identity,
        coverage,
        experimental.shift_list_id,
    )

    # Chain termini are excluded: the N-terminal NH3+ and C-terminal COO- are not
    # backbone amides/carbonyls and no predictor here models them.
    terminal = {int(res_ids[0]), int(res_ids[-1])}
    mapping = {b: p for b, p in mapping.items() if p not in terminal}

    result = PairResult(pair=pair, identity=identity, coverage=coverage)
    for method in methods:
        predicted = PREDICTORS[method](structure).get(pair.chain, {})
        per_nucleus: dict[str, list[tuple[float, float]]] = {n: [] for n in NUCLEI}
        for bmrb_id, pdb_id in mapping.items():
            exp_atoms = experimental.shifts.get(bmrb_id, {})
            pred_atoms = predicted.get(pdb_id, {})
            for nucleus in NUCLEI:
                if nucleus in exp_atoms and nucleus in pred_atoms:
                    per_nucleus[nucleus].append((exp_atoms[nucleus], float(pred_atoms[nucleus])))
        result.values[method] = per_nucleus
    return result


def build_report(results: Sequence[PairResult], methods: Sequence[str]) -> dict:
    report: dict = {"proteins": [], "overall": {}}
    for result in results:
        report["proteins"].append(
            {
                **asdict(result.pair),
                "identity": result.identity,
                "coverage": result.coverage,
                "metrics": {
                    m: {n: summarize(v) for n, v in result.values[m].items()} for m in methods
                },
            }
        )
    for method in methods:
        report["overall"][method] = {
            n: summarize([v for r in results for v in r.values[method][n]]) for n in NUCLEI
        }
    return report


def _fmt(x: float, digits: int = 2) -> str:
    return "–" if x != x else f"{x:.{digits}f}"  # NaN check


def to_markdown(report: dict, methods: Sequence[str]) -> str:
    out = ["## Overall (all proteins pooled)", ""]
    out += ["| Method | Nucleus | N | RMSE (ppm) | MAE (ppm) | Bias (ppm) | Pearson r |"]
    out += ["|---|---|---:|---:|---:|---:|---:|"]
    for method in methods:
        for nucleus, m in report["overall"][method].items():
            out.append(
                f"| {method} | {nucleus} | {m['n']} | {_fmt(m['rmse'])} | {_fmt(m['mae'])} "
                f"| {_fmt(m['bias'])} | {_fmt(m['r'], 3)} |"
            )
    out += ["", "## Per protein (RMSE in ppm, N in parentheses)", ""]
    for method in methods:
        out += [f"### {method}", ""]
        out += ["| Protein | PDB | BMRB | Identity | " + " | ".join(NUCLEI) + " |"]
        out += ["|---|---|---:|---:|" + "---:|" * len(NUCLEI)]
        for p in report["proteins"]:
            cells = [
                f"{_fmt(p['metrics'][method][n]['rmse'])} ({p['metrics'][method][n]['n']})"
                for n in NUCLEI
            ]
            out.append(
                f"| {p['name']} | {p['pdb_id']}:{p['chain']} | {p['bmrb_id']} "
                f"| {p['identity']:.2f} | " + " | ".join(cells) + " |"
            )
        out.append("")
    return "\n".join(out)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--pairs", type=Path, help="CSV with pdb_id, chain, bmrb_id, name")
    parser.add_argument(
        "--methods",
        nargs="+",
        default=["empirical"],
        choices=sorted(PREDICTORS),
        help="Predictors to evaluate (default: empirical)",
    )
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--markdown", type=Path, help="Write the report as Markdown")
    parser.add_argument("--json", type=Path, help="Write the full metrics as JSON")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(levelname)s: %(message)s",
    )
    logger.setLevel(logging.INFO)  # always show pair accept/refuse decisions

    results = []
    for pair in load_pairs(args.pairs):
        try:
            result = evaluate_pair(pair, args.methods, args.cache_dir)
        except Exception as exc:  # keep going: one bad entry should not sink the run
            logger.error("%s / bmr%s failed: %s", pair.pdb_id, pair.bmrb_id, exc)
            result = None
        if result is not None:
            results.append(result)

    if not results:
        logger.error("No benchmark pairs could be evaluated.")
        return 1

    report = build_report(results, args.methods)
    markdown = to_markdown(report, args.methods)
    print(markdown)
    if args.markdown:
        args.markdown.write_text(markdown + "\n", encoding="utf-8")
    if args.json:
        args.json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
