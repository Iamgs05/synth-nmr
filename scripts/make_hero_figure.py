"""
Draw the README figure: predicted against experimental backbone shifts.

The data comes from scripts/benchmark_bmrb.py, which is imported rather than
reimplemented here, so the figure and the Validation section of the README can
never disagree about what was measured. Those proteins are disjoint from
TRAINING_PAIRS, which a test enforces, so every point is held out.

Two files are written, for GitHub's light and dark themes; the README selects
between them with a <picture> element.

Usage
-----
  python scripts/make_hero_figure.py
  python scripts/make_hero_figure.py --method neural --out-dir images

Requires matplotlib, which is not a dependency of the package:

  pip install matplotlib
"""

from __future__ import annotations

import argparse
import importlib.util
import logging
import math
import sys
from pathlib import Path
from typing import Any, Sequence

logger = logging.getLogger("make_hero_figure")

ROOT = Path(__file__).resolve().parents[1]

# Panels, in reading order: the three carbons, then nitrogen, then the two
# protons. Grouping by nucleus keeps like scales together. Each nucleus needs
# its own panel because 1H spans a few ppm where 13C spans tens.
PANELS = ("CA", "CB", "C", "N", "H", "HA")

# Slot 1 of the reference categorical palette, stepped for each surface. One
# series per panel, so no further slots and no legend are needed.
THEMES = {
    "light": {
        "surface": "#ffffff",
        "series": "#257de0",
        "text_primary": "#191919",
        "text_secondary": "#666666",
        "grid": "#e6e6e6",
    },
    "dark": {
        "surface": "#191919",
        "series": "#338ced",
        "text_primary": "#efefef",
        "text_secondary": "#9c9c9c",
        "grid": "#383838",
    },
}


def _load_benchmark() -> Any:
    """Import scripts/benchmark_bmrb.py as a module."""
    path = ROOT / "scripts" / "benchmark_bmrb.py"
    spec = importlib.util.spec_from_file_location("benchmark_bmrb", path)
    if spec is None or spec.loader is None:  # pragma: no cover - defensive
        raise RuntimeError(f"cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    # Registered before execution so the module's dataclasses can resolve their
    # own annotations.
    sys.modules["benchmark_bmrb"] = module
    spec.loader.exec_module(module)
    return module


def collect(method: str, cache: Path) -> tuple[dict[str, list[tuple[float, float]]], list[str]]:
    """Return per-nucleus (experimental, predicted) pairs and the protein names."""
    bench = _load_benchmark()
    pooled: dict[str, list[tuple[float, float]]] = {n: [] for n in PANELS}
    names: list[str] = []
    for pair in bench.DEFAULT_PAIRS:
        result = bench.evaluate_pair(bench.BenchmarkPair(*pair), [method], cache)
        if result is None:
            logger.warning("%s: refused, left out of the figure", pair[3])
            continue
        names.append(pair[3])
        for nucleus, values in result.values[method].items():
            if nucleus in pooled:
                pooled[nucleus].extend(values)
    return pooled, names


def _stats(values: Sequence[tuple[float, float]]) -> tuple[int, float, float]:
    """Return n, RMSE and Pearson r for (experimental, predicted) pairs."""
    n = len(values)
    if n == 0:
        return 0, math.nan, math.nan
    exp = [v[0] for v in values]
    pred = [v[1] for v in values]
    rmse = math.sqrt(sum((p - e) ** 2 for e, p in values) / n)
    mean_e = sum(exp) / n
    mean_p = sum(pred) / n
    cov = sum((e - mean_e) * (p - mean_p) for e, p in values)
    var_e = sum((e - mean_e) ** 2 for e in exp)
    var_p = sum((p - mean_p) ** 2 for p in pred)
    r = cov / math.sqrt(var_e * var_p) if var_e > 0 and var_p > 0 else math.nan
    return n, rmse, r


def draw(
    pooled: dict[str, list[tuple[float, float]]],
    theme: str,
    out_path: Path,
    subtitle: str,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    c = THEMES[theme]
    fig, axes = plt.subplots(2, 3, figsize=(10.5, 7.0), dpi=200)
    fig.patch.set_facecolor(c["surface"])

    for ax, nucleus in zip(axes.flat, PANELS):
        values = pooled.get(nucleus, [])
        n, rmse, r = _stats(values)
        ax.set_facecolor(c["surface"])

        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(c["grid"])
            ax.spines[side].set_linewidth(1.0)
        ax.grid(True, color=c["grid"], linewidth=1.0, linestyle="-")
        ax.set_axisbelow(True)
        ax.tick_params(colors=c["text_secondary"], labelsize=8, length=0)

        if n:
            exp = [v[0] for v in values]
            pred = [v[1] for v in values]
            lo = min(min(exp), min(pred))
            hi = max(max(exp), max(pred))
            pad = (hi - lo) * 0.06
            lo, hi = lo - pad, hi + pad
            # y = x, the line a perfect prediction would sit on: a reference
            # line, so dashed and in the secondary text colour, never a series
            # colour.
            ax.plot(
                [lo, hi],
                [lo, hi],
                color=c["text_secondary"],
                linewidth=1.5,
                linestyle=(0, (6, 4)),
                zorder=1,
            )
            # Several hundred points per panel, so small and part-transparent:
            # a marker large enough to read on its own would merge into a blob
            # here, and the shape of the cloud is the thing being shown.
            ax.scatter(
                exp,
                pred,
                s=9,
                color=c["series"],
                alpha=0.55,
                linewidths=0,
                zorder=2,
            )
            ax.set_xlim(lo, hi)
            ax.set_ylim(lo, hi)
            ax.set_aspect("equal", adjustable="box")
            stats = f"RMSE {rmse:.2f} ppm\nr = {r:.3f}\nn = {n}"
        else:  # pragma: no cover - only if a pair is refused
            stats = "no data"

        ax.set_title(
            f"$^{{{'15' if nucleus == 'N' else '13' if nucleus in ('CA', 'CB', 'C') else '1'}}}$"
            f"{nucleus}",
            color=c["text_primary"],
            fontsize=12,
            pad=8,
            loc="left",
        )
        ax.text(
            0.04,
            0.96,
            stats,
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=8,
            color=c["text_secondary"],
            linespacing=1.5,
        )

    fig.supxlabel("Experimental shift (ppm)", color=c["text_secondary"], fontsize=10)
    fig.supylabel("Predicted shift (ppm)", color=c["text_secondary"], fontsize=10)
    # Title and subtitle are placed by hand rather than with suptitle, which
    # leaves no room for a second line and overlaps it.
    fig.text(
        0.5,
        0.975,
        "Predicted vs experimental backbone chemical shifts",
        ha="center",
        va="top",
        color=c["text_primary"],
        fontsize=16,
    )
    fig.text(
        0.5,
        0.932,
        subtitle,
        ha="center",
        va="top",
        color=c["text_secondary"],
        fontsize=9.5,
    )

    fig.tight_layout(rect=(0.01, 0.01, 1, 0.90))
    fig.savefig(out_path, facecolor=c["surface"], bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)
    logger.info("wrote %s", out_path)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--method",
        default="empirical",
        help="Predictor to plot: empirical, neural or default (default: empirical)",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT / "images",
        help="Where to write the PNGs (default: images/)",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path.home() / ".cache" / "synth-nmr-benchmark",
        help="Where downloaded PDB and BMRB files are kept",
    )
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    pooled, names = collect(args.method, args.cache_dir)
    if not any(pooled.values()):
        logger.error("no data collected; nothing written")
        return 1

    total = sum(len(v) for v in pooled.values())
    subtitle = (
        f"{args.method} model  ·  {total:,} shifts from {len(names)} held-out proteins  ·  "
        + ", ".join(names)
    )
    for theme in ("light", "dark"):
        draw(pooled, theme, args.out_dir / f"hero_shifts_{theme}.png", subtitle)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
