# SPDX-License-Identifier: Apache-2.0
"""Verdict beside confidence: a table of how often picks were right, by the precedent verdict and by the model's own score.

Input: one row per pick with its generator, its precedent band (agree / between / disagree, from precedent_check.py), the
model's own confidence score and, once you have them, your own right-or-wrong labels. Picks without a band (no precedent,
fragments you choose to leave out, failed poses) are not counted.

Thirds: within each generator, over the picks that carry a band, the score is cut at its 1/3 and 2/3 quantiles (linear
interpolation); a score equal to an edge goes to the lower third. Scores of different generators are never compared.

Table: for each third x band cell, the number of picks and, if labels are given, the number right with the exact
(Clopper-Pearson) 95% interval, plus the right and total counts of each generator in that cell, because the generators are
usually not balanced across the bands. Without labels the table gives cell sizes only. The interval assumes the picks
in a cell are independent; compounds of one series are not, so read it as optimistic.

The table is intended to describe where picks were right. It does not test whether agreement with precedent adds anything
beyond the model's own score: that needs a comparison fixed in advance and enough picks in each cell.

Use as a library (thirds_within, assign_thirds, build_table, exact_interval) or from the command line:
  python confidence_thirds.py --picks picks.csv [--out table.json]
See README.md for the CSV columns.

Rewritten from the card's build scripts, which are not part of this release (see README.md).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
from typing import Optional, Sequence

import numpy as np
from scipy.stats import beta

BANDS = ("agree", "between", "disagree")
ALIASES = {"agree": "agree", "between": "between", "disagree": "disagree", "contradict": "disagree"}
THIRDS = (1, 2, 3)
THIRD_NAMES = {1: "lowest third", 2: "middle third", 3: "highest third"}


def thirds_within(values: Sequence[float]) -> tuple[np.ndarray, tuple[float, float]]:
    """Third (1, 2 or 3) of each value and the two edges: 1 + (v > q1) + (v > q2), q at 1/3 and 2/3 (linear)."""
    v = np.asarray(values, float)
    if v.size == 0:
        return np.zeros(0, int), (float("nan"), float("nan"))
    q1, q2 = np.quantile(v, [1 / 3, 2 / 3])
    return 1 + (v > q1).astype(int) + (v > q2).astype(int), (float(q1), float(q2))


def exact_interval(k: int, n: int, level: float = 0.95) -> tuple[float, float]:
    """Clopper-Pearson interval for k successes out of n (NaN, NaN for n = 0)."""
    if not 0 < level < 1:
        raise ValueError(f"level must be between 0 and 1, got {level}")
    if n <= 0:
        return float("nan"), float("nan")
    a = 1 - level
    lo = 0.0 if k == 0 else float(beta.ppf(a / 2, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(1 - a / 2, k + 1, n - k))
    return lo, hi


def normalise_band(b) -> Optional[str]:
    return ALIASES.get(str(b).strip().lower()) if b is not None else None


def parse_label(x) -> Optional[int]:
    s = str(x).strip().lower() if x is not None else ""
    if s in ("1", "1.0", "true", "yes", "right"):
        return 1
    if s in ("0", "0.0", "false", "no", "wrong"):
        return 0
    if s in ("", "nan", "none", "na"):
        return None
    raise ValueError(f"label not understood: {x!r}")


def assign_thirds(picks: Sequence[dict]) -> tuple[list[dict], dict]:
    """Picks with a band get a 'third' within their generator. Returns (banded picks with 'third', edges per generator)."""
    banded = []
    for p in picks:
        b = normalise_band(p.get("band"))
        if b is None:
            continue
        try:
            c = float(p["confidence"])
        except (TypeError, ValueError, KeyError):
            c = float("nan")
        if not math.isfinite(c):
            raise ValueError(f"pick {p.get('id')!r} has a band but no finite confidence: {p.get('confidence')!r}")
        banded.append({**p, "band": b, "confidence": c, "right": parse_label(p.get("right"))})
    edges = {}
    for g in sorted({p["generator"] for p in banded}):
        sub = [p for p in banded if p["generator"] == g]
        t, e = thirds_within([p["confidence"] for p in sub])
        for p, ti in zip(sub, t):
            p["third"] = int(ti)
        edges[g] = {"q33": e[0], "q67": e[1], "n": len(sub)}
    return banded, edges


def build_table(picks: Sequence[dict], level: float = 0.95) -> dict:
    """Third x band table. Right counts and intervals appear only if every banded pick has a label."""
    if not 0 < level < 1:
        raise ValueError(f"level must be between 0 and 1, got {level}")
    banded, edges = assign_thirds(picks)
    labelled = bool(banded) and all(p["right"] is not None for p in banded)
    gens = sorted(edges)
    cells = {}
    for t in THIRDS:
        for b in BANDS:
            sub = [p for p in banded if p["third"] == t and p["band"] == b]
            cell = {"n": len(sub), "by_generator": {g: {"n": sum(1 for p in sub if p["generator"] == g)} for g in gens}}
            if labelled:
                k = sum(p["right"] for p in sub)
                lo, hi = exact_interval(k, len(sub), level)
                cell.update(right=k, interval=[lo, hi] if sub else None)       # None (JSON null) for an empty cell
                for g in gens:
                    cell["by_generator"][g]["right"] = sum(p["right"] for p in sub if p["generator"] == g)
            cells[f"{t}|{b}"] = cell
    return {"labelled": labelled, "level": level, "n_picks": len(banded), "generators": edges, "cells": cells,
            "note": ("Picks right out of picks in each cell, by the model's own score (thirds within each generator) and by the "
                     "precedent band, with the exact interval. A description, not a test of whether agreement adds anything "
                     "beyond the score." if labelled else
                     "Cell sizes only: labels are missing for at least one pick.")}


def format_table(table: dict) -> str:
    """Plain-text rendering, one row per third, one column per band."""
    head = "Model's own score\t" + "\t".join(b.upper() for b in BANDS)
    lines = [head]
    for t in THIRDS:
        out = []
        for b in BANDS:
            c = table["cells"][f"{t}|{b}"]
            if table["labelled"]:
                per = ", ".join(f"{g} {v['right']}/{v['n']}" for g, v in c["by_generator"].items())
                rng = f" [{c['interval'][0]:.2f}, {c['interval'][1]:.2f}]" if c["n"] else ""
                out.append(f"{c['right']}/{c['n']}{rng} ({per})")
            else:
                out.append(str(c["n"]))
        lines.append(THIRD_NAMES[t] + "\t" + "\t".join(out))
    return "\n".join(lines) + "\n" + table["note"]


def read_picks(csv_path) -> list[dict]:
    """Picks CSV: id, generator, band, confidence, and optionally right (1/0, true/false; blank = not known yet)."""
    with open(csv_path, newline="") as f:
        return [dict(r) for r in csv.DictReader(f)]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--picks", required=True, help="picks CSV: id, generator, band, confidence[, right]")
    ap.add_argument("--level", type=float, default=0.95, help="interval level (default 0.95)")
    ap.add_argument("--out", help="table JSON (never overwritten)")
    a = ap.parse_args(argv)
    table = build_table(read_picks(a.picks), a.level)
    print(format_table(table))
    if a.out:
        if os.path.exists(a.out):
            raise FileExistsError(f"refusing to overwrite {a.out}")
        with open(a.out, "w") as f:
            json.dump(table, f, indent=1, allow_nan=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
