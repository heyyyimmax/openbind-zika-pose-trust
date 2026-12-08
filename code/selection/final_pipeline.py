"""Final pipeline, exactly as PREREG-final-2026-10-20.md (blind and holdout; label-free on both).

Pool = Boltz-2 potentials seed 42 + Protenix v1.0.0 seed 101 (Modal L40S), 10 poses per compound.
Pick = PoseBusters 22-check gate, then the highest per-generator calibrated confidence (isotonic on full success,
lenient, fitted on all 63 tune compounds). Trust P = M2 (RnP-trained) recalibrated with 2 parameters on the 63
tune picks (lenient and official twins); P = 0 if the pick fails PB. OpenBind-0 (blind only): ob0_agree, a flag,
and a secondary P with equal-weight cross-model agreement; it never changes the pick.

Writes data/forecast/final_<set>_2026-10-20.csv (+ .json) and, for blind, predictions/final_blind/submission/.
Refuses to run if the holdout has been scored for any final-pool run.

Usage (from openbind-zika/):  .venv/bin/python -I scripts/final_pipeline.py {blind|holdout}
"""
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from posebusters import PoseBusters
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).resolve().parent))
import zika_recipe_test as zr  # noqa: E402
import zika_trust_check as zt  # noqa: E402
from pose_features import PB_FIELDS, Sample, pair_rmsd  # noqa: E402
from trust_common import ROOT, ligand_descriptors  # noqa: E402

SETS = {"blind": {"boltz2": "interim_potentials_modal", "protenix": "protenix_blind"},
        "holdout": {"boltz2": "devset_holdout_potentials_modal", "protenix": "protenix_holdout"}}
CSVS = {"blind": ROOT / "data/raw/openbind-blind-challenge-1-TEST-BLINDED.csv", "holdout": ROOT / "data/devset/devset.csv"}
OB0 = "ob0_blind"
TAG = "2026-10-20"
N_BOOT = 2000
SKIPPED: list = []
BANDS = [(0.6, "act"), (0.3, "re-sample / second look"), (0.0, "get a crystal")]


def samples(runs: dict, smiles: pd.Series) -> tuple[pd.DataFrame, dict]:
    buster = PoseBusters(config="dock")
    rows, poses = [], {}
    for gen, run in runs.items():
        d = ROOT / "predictions" / run
        pb = pd.read_csv(d / "posebusters_samples.csv").set_index(["Molecule_Name", "sample"])
        for pdir in sorted(p for p in d.glob("**/boltz_results_*/predictions/*") if p.is_dir()):
            name = pdir.name
            if name not in smiles.index:
                continue
            for cj in sorted(pdir.glob(f"confidence_{name}_model_*.json")):
                k = int(cj.stem.rsplit("_", 1)[1])
                conf = json.loads(cj.read_text())
                lig, prot = d / "_posebusters" / f"{name}_model_{k}_lig.sdf", d / "_posebusters" / f"{name}_model_{k}_prot.pdb"
                try:
                    poses[(gen, name, k)] = Sample(lig, prot)
                except (OSError, ValueError, AttributeError):
                    # ligand couldn't be rebuilt from the prediction (no valid SDF): it can't pass PoseBusters, so it
                    # is left out of the pool (PREREG-final deviation 1)
                    SKIPPED.append((gen, name, k))
                    continue
                rep = buster.bust([lig], None, prot, full_report=True).iloc[0]
                row = {"gen": gen, "Molecule_Name": name, "sample": k, "f_ranking_score": conf["confidence_score"],
                       "confidence": conf["confidence_score"], "pb_pass": bool(pb.loc[(name, k), "pb_pass"]),
                       "pdb": str(pdir / f"{name}_model_{k}.pdb")}
                row |= {f"f_{c}": v for c, v in zt.iptm_feats(conf).items()}
                row |= {f"f_{new}": rep.get(old, np.nan) for old, new in PB_FIELDS.items()}
                rows.append(row)
    s = pd.DataFrame(rows)
    lig = pd.DataFrame({n: ligand_descriptors(smiles[n]) for n in s.Molecule_Name.unique()}).T
    s = s.join(lig.add_prefix("f_"), on="Molecule_Name")
    s["f_pb_pass"] = s.pb_pass.astype(int)
    s["f_stereo_ok"] = s.pb_pass.astype(int)
    s["f_graph_ok"] = 1
    return s, poses


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def main() -> None:
    which = sys.argv[1]
    runs = SETS[which]
    if which == "holdout":
        for run in runs.values():
            assert not (ROOT / "predictions" / run / "scores_ost.csv").exists(), f"{run} already scored; freeze must come first"
    smiles = pd.read_csv(CSVS[which]).set_index("Molecule_Name").SMILES
    if which == "holdout":
        dev = pd.read_csv(CSVS[which]).set_index("Molecule_Name")
        smiles = smiles[dev.split == "holdout"]
    models, isos = zt.rnp_models()
    m2, feats = models["M2"]

    # --- tune: selection maps (all 63) and the 2-parameter recalibration of M2 on the 63 tune picks
    tune_lab = zr.load()
    tune_lab = tune_lab[tune_lab.gen.isin(["b42", "px"])].copy()
    tune_lab["gen"] = tune_lab.gen.map({"b42": "boltz2", "px": "protenix"})
    sel_iso = {g: IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(d.confidence, d.y_len)
               for g, d in tune_lab.groupby("gen")}
    ts, tposes = zt.zika_samples()
    tt = zt.pool_features(ts, tposes, isos)
    tt["p_m2"] = m2.predict_proba(tt[[f"f_{f}" for f in feats]])[:, 1]
    tt = tt.merge(tune_lab[["gen", "Molecule_Name", "sample", "y_len", "y_off", "cluster", "confidence"]],
                  on=["gen", "Molecule_Name", "sample"], validate="1:1")
    tt["p_rec"] = zr.calibrate(tt, "y_len")  # tune picks as in zika_trust_check (leave-cluster-out)
    tpick = pd.DataFrame([(g[g.pb_pass] if g.pb_pass.any() else g).sort_values("p_rec").iloc[-1] for _, g in tt.groupby("Molecule_Name")])
    recal = {}
    for lab, y in (("lenient", "y_len"), ("official", "y_off")):
        x = logit(tpick.p_m2.to_numpy())
        mu, sd = x.mean(), x.std()
        recal[lab] = (LogisticRegression(C=np.inf, max_iter=1000).fit(((x - mu) / sd)[:, None], tpick[y].to_numpy()), mu, sd, tpick)

    # --- target set
    s, poses = samples(runs, smiles)
    s["p_sel"] = [sel_iso[g].predict([c])[0] + 1e-6 * c for g, c in zip(s.gen, s.confidence)]
    t = zt.pool_features(s, poses, isos)
    t["p_m2"] = m2.predict_proba(t[[f"f_{f}" for f in feats]])[:, 1]
    pick = pd.DataFrame([(g[g.pb_pass] if g.pb_pass.any() else g).sort_values("p_sel").iloc[-1] for _, g in t.groupby("Molecule_Name")])
    pick = pick.set_index("Molecule_Name")
    assert len(pick) == len(smiles), (len(pick), len(smiles))
    for lab, (model, mu, sd, _) in recal.items():
        pick[f"p_{lab}"] = model.predict_proba(((logit(pick.p_m2.to_numpy()) - mu) / sd)[:, None])[:, 1] * pick.pb_pass

    # --- OpenBind-0 rule (blind only; never changes the pick)
    if which == "blind":
        d = ROOT / "predictions" / OB0
        pb0 = pd.read_csv(d / "posebusters_samples.csv")
        agree, mrms = {}, {}
        for name, row in pick.iterrows():
            ok = pb0[(pb0.Molecule_Name == name) & pb0.pb_pass]["sample"].tolist()
            if not ok:
                agree[name], mrms[name] = np.nan, np.nan
                continue
            p_pick = poses[(row.gen, name, int(row["sample"]))]
            r = [pair_rmsd(p_pick, Sample(d / "_posebusters" / f"{name}_model_{k}_lig.sdf", d / "_posebusters" / f"{name}_model_{k}_prot.pdb")) for k in ok]
            r = np.array([99.0 if np.isnan(v) else v for v in r])
            agree[name], mrms[name] = float((r < 2.0).mean()), float(np.minimum(r, 20).mean())
        pick["ob0_agree"], pick["ob0_mean_rmsd"] = pd.Series(agree), pd.Series(mrms)
        pick["ob0_disagrees"] = pick.ob0_agree.eq(0)
        alt = pick.copy()
        has = alt.ob0_agree.notna()
        alt.loc[has, "f_agree_cross"] = (alt.loc[has, "f_agree_cross"] + alt.loc[has, "ob0_agree"]) / 2
        alt.loc[has, "f_mean_rmsd_cross"] = (alt.loc[has, "f_mean_rmsd_cross"] + alt.loc[has, "ob0_mean_rmsd"]) / 2
        p_alt = m2.predict_proba(alt[[f"f_{f}" for f in feats]])[:, 1]
        for lab, (model, mu, sd, _) in recal.items():
            pick[f"p_{lab}_ob0"] = model.predict_proba(((logit(p_alt) - mu) / sd)[:, None])[:, 1] * pick.pb_pass

    pick["band"] = [next(b for th, b in BANDS if p >= th) for p in pick.p_official]

    # --- forecast: refit the recalibration on cluster-bootstrapped tune picks, then Poisson-binomial draws
    rng = np.random.default_rng(0)
    summary = {"created_utc": pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds"), "set": which,
               "prereg": "PREREG-final-2026-10-20.md", "n": len(pick),
               "picked_from": pick.gen.value_counts().to_dict(), "skipped_unreadable_poses": len(SKIPPED), "pick_pb_pass": int(pick.pb_pass.sum()), "forecast": {}}
    for lab, (model, mu, sd, tp) in recal.items():
        y = tp["y_len" if lab == "lenient" else "y_off"].to_numpy()
        x = (logit(tp.p_m2.to_numpy()) - mu) / sd
        xt = (logit(pick.p_m2.to_numpy()) - mu) / sd
        cl = tp.cluster.to_numpy()
        ids = np.unique(cl)
        draws = []
        for _ in range(N_BOOT):
            idx = np.concatenate([np.flatnonzero(cl == c) for c in rng.choice(ids, len(ids))])
            if y[idx].min() == y[idx].max():
                continue
            pb = LogisticRegression(C=np.inf, max_iter=1000).fit(x[idx][:, None], y[idx]).predict_proba(xt[:, None])[:, 1] * pick.pb_pass.to_numpy()
            draws.append((rng.random(len(pb)) < pb).sum())
        lo, hi = np.percentile(draws, [5, 95])
        pt = float(pick[f"p_{lab}"].sum())
        sd_po = (hi - lo) / (2 * 1.645) / len(pick) * 100
        tot = float(np.sqrt(sd_po ** 2 + 6.0 ** 2 + 1.0 ** 2))
        summary["forecast"][lab] = {"expected_count": round(pt, 1), "expected_pct": round(100 * pt / len(pick), 1),
                                    "interval90_count": [float(lo), float(hi)],
                                    "all_sources_90_pct": [round(100 * pt / len(pick) - 1.645 * tot, 1), round(100 * pt / len(pick) + 1.645 * tot, 1)]}
        if which == "blind":
            summary["forecast"][f"{lab}_with_ob0_rule"] = {"expected_count": round(float(pick[f"p_{lab}_ob0"].sum()), 1)}
    summary["bands"] = {b: {"n": int((pick.band == b).sum()), "expected_hit_rate": round(float(pick[pick.band == b].p_official.mean()), 3)
                            if (pick.band == b).any() else None} for _, b in BANDS}
    if which == "blind":
        summary["ob0"] = {"agree_ge_0.6": int((pick.ob0_agree >= 0.6).sum()), "disagrees": int(pick.ob0_disagrees.sum()),
                          "no_pb_passing_ob0_pose": int(pick.ob0_agree.isna().sum())}
    out = ROOT / "data/forecast"
    cols = ["gen", "sample", "pb_pass", "confidence", "p_sel", "p_m2", "p_lenient", "p_official", "band"] + \
           (["ob0_agree", "ob0_mean_rmsd", "ob0_disagrees", "p_lenient_ob0", "p_official_ob0"] if which == "blind" else [])
    csv = out / f"final_{which}_{TAG}.csv"
    assert not csv.exists(), f"{csv} exists; frozen files are never overwritten"
    pick[cols].sort_index().round(4).to_csv(csv, index_label="Molecule_Name")
    (out / f"final_{which}_{TAG}.json").write_text(json.dumps(summary, indent=2) + "\n")
    if which == "blind":
        sub = ROOT / "predictions/final_blind/submission"
        sub.mkdir(parents=True, exist_ok=True)
        for name, row in pick.iterrows():
            shutil.copyfile(row.pdb, sub / f"{name}.pdb")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
