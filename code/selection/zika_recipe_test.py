"""Zika recipe test, exactly as PREREG-zikarecipe-2026-10-20.md (tune only; holdout never read).

Generators (all Modal L40S, 5 samples): b42 = Boltz-2 potentials seed 42, b43 = seed 43, chai = Chai-1 seed 7,
px = Protenix v1.0.0 seed 101. Arms: R0 = b42 + b43, R1 = b42 + chai, R2 = b42 + px, R1-single = b42.
Selection: PoseBusters 22-check gate (pipeline's redock + SMILES reference), then the highest per-generator
calibrated confidence (isotonic on full success, leave-cluster-out on tune); raw-confidence ablation.
Primary: selected full success, lenient scorer (official alongside). Paired vs R0: gained/lost, exact sign test,
cluster bootstrap CI, Holm over R1 and R2. Secondary: oracle, fragments vs lead-like, C6 quality filter.

Usage (from openbind-zika/):  .venv/bin/python -I scripts/zika_recipe_test.py > logs/zika_recipe_test.txt
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.isotonic import IsotonicRegression

sys.path.insert(0, str(Path(__file__).resolve().parent))
from trust_common import LDDT_CUT, RMSD_CUT, ROOT  # noqa: E402

GENS = {"b42": "devset_tune_potentials_modal", "b43": "devset_tune_potentials_modal_s43",
        "chai": "chai_tune", "px": "protenix_tune"}
ARMS = {"R0": ["b42", "b43"], "R1": ["b42", "chai"], "R2": ["b42", "px"], "R1-single": ["b42"]}
N_BOOT = 2000


def load() -> pd.DataFrame:
    dev = pd.read_csv(ROOT / "data/devset/devset.csv").set_index("Molecule_Name")
    tune = set(dev.index[dev.split == "tune"])
    rows = []
    for g, run in GENS.items():
        d = ROOT / "predictions" / run
        s = pd.read_csv(d / "scores_ost.csv").merge(pd.read_csv(d / "posebusters_samples.csv"), on=["Molecule_Name", "sample"], validate="1:1")
        assert set(s.Molecule_Name) <= tune, f"{run}: non-tune compounds present"
        assert s.Molecule_Name.nunique() == 63, f"{run}: {s.Molecule_Name.nunique()} compounds"
        s["gen"] = g
        rows.append(s)
    df = pd.concat(rows, ignore_index=True)
    for v, sfx in (("len", "_lenient"), ("off", "")):
        df[f"y_{v}"] = ((df[f"BiSyRMSD{sfx}"].fillna(99) < RMSD_CUT) & (df[f"LDDT-PLI{sfx}"].fillna(0) > LDDT_CUT)
                        & df.pb_pass).astype(int)
    df["cluster"] = df.Molecule_Name.map(dev.cluster)
    df["fragment"] = df.Molecule_Name.map(dev.hvy <= 16)
    df["quality_ok"] = df.Molecule_Name.map((dev.n_altlocs == 0) & (dev.lig_occ_min >= 0.7))
    return df


def calibrate(df: pd.DataFrame, y: str) -> pd.Series:
    """Per generator isotonic of y on confidence, leave-cluster-out (no compound's label calibrates its own pick)."""
    p = pd.Series(np.nan, index=df.index)
    for _, g in df.groupby("gen"):
        for c in g.cluster.unique():
            tr, te = g[g.cluster != c], g[g.cluster == c]
            iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(tr.confidence, tr[y])
            p.loc[te.index] = iso.predict(te.confidence)
    return p + 1e-6 * df.confidence


def arm_table(df: pd.DataFrame, gens: list[str], y: str, score: str) -> pd.DataFrame:
    d = df[df.gen.isin(gens)]
    out = {}
    for name, g in d.groupby("Molecule_Name"):
        gate = g[g.pb_pass] if g.pb_pass.any() else g
        out[name] = {"sel": gate.loc[gate[score].idxmax(), y], "oracle": g[y].max(), "cluster": g.cluster.iloc[0],
                     "fragment": g.fragment.iloc[0], "quality_ok": g.quality_ok.iloc[0]}
    return pd.DataFrame(out).T.infer_objects()


def boot_ci(d: np.ndarray, cl: np.ndarray, rng) -> tuple[float, float]:
    ids, inv = np.unique(cl, return_inverse=True)
    s, c = np.bincount(inv, weights=d), np.bincount(inv)
    p = rng.integers(0, len(ids), (N_BOOT, len(ids)))
    return tuple(np.percentile(s[p].sum(1) / c[p].sum(1), [2.5, 97.5]))


def main() -> None:
    df = load()
    rng = np.random.default_rng(0)
    print("Zika recipe test (PREREG-zikarecipe-2026-10-20.md), 63 tune compounds, Modal L40S for every generator")
    print("  per-sample full success (lenient): " + ", ".join(f"{g} {df[df.gen == g].y_len.mean():.1%} (PB {df[df.gen == g].pb_pass.mean():.0%})" for g in GENS))
    for y, lab in (("y_len", "LENIENT (primary)"), ("y_off", "official")):
        df["p_cal"] = calibrate(df, y)
        print(f"\n=== {lab} ===")
        for score, slab in (("p_cal", "calibrated"), ("confidence", "raw (ablation)")):
            tabs = {a: arm_table(df, g, y, score) for a, g in ARMS.items()}
            ref = tabs["R0"]
            print(f"  [{slab} selection]")
            pv = {}
            for a, t in tabs.items():
                t = t.loc[ref.index]
                line = f"    {a:10s} selected {int(t.sel.sum()):2d}/63  oracle {int(t.oracle.sum()):2d}/63"
                if a in ("R1", "R2"):
                    gained, lost = int(((t.sel == 1) & (ref.sel == 0)).sum()), int(((t.sel == 0) & (ref.sel == 1)).sum())
                    p = binomtest(gained, gained + lost, 0.5).pvalue if gained + lost else 1.0
                    pv[a] = p
                    lo, hi = boot_ci((t.sel - ref.sel).to_numpy(float), t.cluster.to_numpy(), rng)
                    line += f" | vs R0: gained {gained}, lost {lost}, sign p {p:.2f}, diff {100 * (t.sel - ref.sel).mean():+.1f} pp [{100 * lo:+.1f}, {100 * hi:+.1f}]"
                print(line)
            order = sorted(pv, key=pv.get)
            holm, run = {}, 0.0
            for i, a in enumerate(order):
                run = max(run, (len(order) - i) * pv[a])
                holm[a] = round(min(1.0, run), 3)
            print(f"    Holm-adjusted sign-test p vs R0: {holm}")
            if score == "p_cal":
                for a in ("R0", "R1", "R2"):
                    t = tabs[a]
                    print(f"      {a} strata: fragments {int(t[t.fragment].sel.sum())}/{int(t.fragment.sum())}, lead-like "
                          f"{int(t[~t.fragment].sel.sum())}/{int((~t.fragment).sum())}, quality_ok {int(t[t.quality_ok].sel.sum())}/{int(t.quality_ok.sum())}")


if __name__ == "__main__":
    main()
