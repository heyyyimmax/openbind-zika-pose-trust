"""Trust v2 freeze, exactly as PREREG-trustv2-2026-10-21.md (label-free on holdout and blind).

Trust P v2 = logistic on [logit p_m2, agree, disagree] (standardised, C = 1), fitted on the 63 tune picks of the final
pipeline (lenient and official twins); agree / disagree = core RMSD of the pick vs the anchor's crystal core <= 1.5 /
> 2.0 A (scripts/analogue.py). Picks are the frozen v1 picks (data/forecast/final_<set>_2026-10-20.csv); nothing about
the pick or the zip changes. Writes data/forecast/trustv2_<set>_2026-10-21.{csv,json} once.

Usage (from openbind-zika/):  .venv/bin/python -I scripts/trust_v2_freeze.py {holdout|blind}
"""
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFMCS
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analogue as an  # noqa: E402
import zika_recipe_test as zr  # noqa: E402
import zika_trust_check as zt  # noqa: E402
from final_pipeline import BANDS, CSVS, SETS, logit  # noqa: E402
from gentest_anchors import FP, MIN_CORE, MIN_FRAC  # noqa: E402
from select_boltz_samples import ligand_and_protein  # noqa: E402
from trust_common import ROOT  # noqa: E402

RDLogger.DisableLog("rdApp.*")
TAG, N_BOOT, C = "2026-10-21", 2000, 1.0


def anchors_for(queries: dict, library: list, excl_cluster: dict) -> dict:
    d = an.dev()
    lib = {a: an.ref_ligand(a, d.SMILES[a]) for a in library}
    lib = {a: v for a, v in lib.items() if v is not None}
    lmols = {a: Chem.MolFromSmiles(d.SMILES[a]) for a in lib}
    lfps = {a: FP.GetFingerprint(m) for a, m in lmols.items()}
    out = {}
    for q, smi in queries.items():
        qm = Chem.MolFromSmiles(smi)
        fq = FP.GetFingerprint(qm)
        cands = [a for a in lib if excl_cluster.get(q) is None or d.cluster[a] != excl_cluster[q]]
        for a in sorted(cands, key=lambda a: -DataStructs.TanimotoSimilarity(fq, lfps[a])):
            m = rdFMCS.FindMCS([qm, lmols[a]], timeout=5, ringMatchesRingOnly=True, completeRingsOnly=True)
            if m.numAtoms < MIN_CORE or m.numAtoms < MIN_FRAC * qm.GetNumHeavyAtoms():
                continue
            patt = Chem.MolFromSmarts(m.smartsString)
            amol, prot = lib[a]
            a_core = amol.GetSubstructMatch(patt)
            if not a_core or not qm.GetSubstructMatch(patt):
                continue
            out[q] = {"anchor": a, "tanimoto": DataStructs.TanimotoSimilarity(fq, lfps[a]), "smarts": m.smartsString,
                      "a_core_xyz": amol.GetConformer().GetPositions()[list(a_core)], "a_lig_xyz": amol.GetConformer().GetPositions(),
                      "ref_prot": prot}
            break
    return out


def bands_of(core: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    return (core <= an.AGREE).to_numpy(float), (core > an.DISAGREE).to_numpy(float)


def main() -> None:
    which = sys.argv[1]
    if which == "holdout":
        for run in SETS["holdout"].values():
            assert not (ROOT / "predictions" / run / "scores_ost.csv").exists(), f"{run} already scored; freeze must come first"
    out_csv = ROOT / f"data/forecast/trustv2_{which}_{TAG}.csv"
    assert not out_csv.exists(), f"{out_csv} exists; frozen files are never overwritten"

    # --- tune fit (same tune picks as final_pipeline.py)
    models, isos = zt.rnp_models()
    m2, feats = models["M2"]
    tune_lab = zr.load()
    tune_lab = tune_lab[tune_lab.gen.isin(["b42", "px"])].copy()
    tune_lab["gen"] = tune_lab.gen.map({"b42": "boltz2", "px": "protenix"})
    ts, tposes = zt.zika_samples()
    tt = zt.pool_features(ts, tposes, isos)
    tt["p_m2"] = m2.predict_proba(tt[[f"f_{f}" for f in feats]])[:, 1]
    tt = tt.merge(tune_lab[["gen", "Molecule_Name", "sample", "y_len", "y_off", "cluster", "confidence"]],
                  on=["gen", "Molecule_Name", "sample"], validate="1:1")
    tt["p_rec"] = zr.calibrate(tt, "y_len")
    tpick = pd.DataFrame([(g[g.pb_pass] if g.pb_pass.any() else g).sort_values("p_rec").iloc[-1] for _, g in tt.groupby("Molecule_Name")])
    core_t = pd.read_csv(an.OUT / "core_rmsd_tune.csv")
    core_t["gen"] = core_t.gen.map({"b42": "boltz2", "px": "protenix"})
    tpick = tpick.merge(core_t[["gen", "Molecule_Name", "sample", "core_rmsd"]], on=["gen", "Molecule_Name", "sample"], how="left", validate="1:1")
    ag, dg = bands_of(tpick.core_rmsd)
    Xt = np.column_stack([logit(tpick.p_m2.to_numpy()), ag, dg])
    mu, sd = Xt.mean(0), Xt.std(0)
    sd[sd == 0] = 1

    # --- target picks (frozen v1) and their core RMSD
    pick = pd.read_csv(ROOT / f"data/forecast/final_{which}_2026-10-20.csv").set_index("Molecule_Name")
    meta = pd.read_csv(CSVS[which]).set_index("Molecule_Name")
    d = an.dev()
    if which == "holdout":
        anchors = anchors_for(meta.SMILES[pick.index].to_dict(), list(d.index), d.cluster.to_dict())
    else:
        anchors = anchors_for(meta.SMILES[pick.index].to_dict(), list(d.index), {})
    work = Path(tempfile.mkdtemp())
    core, anc_name, anc_tan = {}, {}, {}
    for q, row in pick.iterrows():
        if q not in anchors:
            continue
        run = SETS[which][row.gen]
        pdb = an.sample_pdb(run, q, int(row["sample"]))
        r, t, _ = an.pocket_transform(anchors[q], pdb.read_text().splitlines(True))
        lp, _ = ligand_and_protein(pdb, meta.SMILES[q], work)
        lig = Chem.MolFromMolFile(str(lp))
        core[q] = an.core_rmsd(lig, lig.GetConformer().GetPositions() @ r + t, anchors[q])
        anc_name[q], anc_tan[q] = anchors[q]["anchor"], round(anchors[q]["tanimoto"], 3)
    pick["anchor"], pick["anchor_tanimoto"], pick["core_rmsd"] = pd.Series(anc_name), pd.Series(anc_tan), pd.Series(core)
    pick["analogue_band"] = [an.band(c) for c in pick.core_rmsd]
    a2, d2 = bands_of(pick.core_rmsd)
    X = np.column_stack([logit(pick.p_m2.to_numpy()), a2, d2])

    summary = {"created_utc": pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds"), "set": which, "prereg": "PREREG-trustv2-2026-10-21.md",
               "n": len(pick), "anchored": int(pick.anchor.notna().sum()), "analogue_bands": pick.analogue_band.value_counts().to_dict(),
               "forecast": {}, "coefficients": {}}
    rng = np.random.default_rng(0)
    for lab, y in (("lenient", "y_len"), ("official", "y_off")):
        model = LogisticRegression(C=C, max_iter=2000).fit((Xt - mu) / sd, tpick[y].to_numpy())
        pick[f"p_{lab}_v2"] = model.predict_proba((X - mu) / sd)[:, 1] * pick.pb_pass.to_numpy()
        summary["coefficients"][lab] = dict(zip(["logit_p_m2", "agree", "disagree", "intercept"],
                                                [round(float(v), 4) for v in [*model.coef_[0], model.intercept_[0]]]))
        yt, cl = tpick[y].to_numpy(), tpick.cluster.to_numpy()
        ids, draws = np.unique(cl), []
        for _ in range(N_BOOT):
            idx = np.concatenate([np.flatnonzero(cl == c) for c in rng.choice(ids, len(ids))])
            if yt[idx].min() == yt[idx].max():
                continue
            pb = LogisticRegression(C=C, max_iter=2000).fit((Xt[idx] - mu) / sd, yt[idx]).predict_proba((X - mu) / sd)[:, 1] * pick.pb_pass.to_numpy()
            draws.append((rng.random(len(pb)) < pb).sum())
        lo, hi = np.percentile(draws, [5, 95])
        pt = float(pick[f"p_{lab}_v2"].sum())
        summary["forecast"][lab] = {"expected_count": round(pt, 1), "expected_pct": round(100 * pt / len(pick), 1), "interval90_count": [float(lo), float(hi)],
                                    "v1_expected_count": round(float(pick[f"p_{lab}"].sum()), 1)}
    pick["band_v2"] = [next(b for th, b in BANDS if p >= th) for p in pick.p_official_v2]
    summary["bands_v2"] = {b: {"n": int((pick.band_v2 == b).sum()), "expected_hit_rate": round(float(pick[pick.band_v2 == b].p_official_v2.mean()), 3)
                               if (pick.band_v2 == b).any() else None} for _, b in BANDS}
    cols = ["gen", "sample", "pb_pass", "p_m2", "p_lenient", "p_official", "band", "anchor", "anchor_tanimoto", "core_rmsd",
            "analogue_band", "p_lenient_v2", "p_official_v2", "band_v2"]
    pick[cols].sort_index().round(4).to_csv(out_csv, index_label="Molecule_Name")
    out_csv.with_suffix(".json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
