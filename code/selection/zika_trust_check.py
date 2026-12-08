"""Zika trust stage (PREREG-zikarecipe-2026-10-20.md, "Zika trust stage" + deviation 2), tune only, descriptive.

Pool R2 = Boltz-2 potentials seed 42 (Modal) + Protenix v1.0.0 seed 101 (Modal), 63 tune compounds.
1. Refit the RnP mixed-family models M1 (logistic) and M2 (gradient boosting) exactly as scripts/trust_model.py
   (RnP train split only; deterministic), keeping the RnP per-generator isotonic maps.
2. Build the same features on the Zika R2 pool: calibrated confidence via the RnP maps, ranking score, ipTM
   aggregates, ranks/gaps within generator and pool, within- and cross-generator agreement (2 A), mean RMSD to the
   other generator, pool cluster share, PB pass (22-check, so stereo_ok = pb_pass), PB margins, ligand descriptors.
3. The picked pose per compound is the recipe test's R2 pick (PB gate, then leave-cluster-out calibrated
   confidence; scripts/zika_recipe_test.py), separately for lenient and official labels.
4. Task B on that pick: AUROC / Brier, leave-cluster-out 2-parameter recalibration where a fit is needed, for
   M1, M2 (logit), the step-6 interface-ipTM logistic, and B' (the recipe's calibrated confidence x PB gate).
   Paired cluster-bootstrap CIs of AUROC differences vs B'. n = 63: descriptive only; holdout not read.

Usage (from openbind-zika/):  .venv/bin/python -I scripts/zika_trust_check.py > logs/zika_trust_check.txt
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from posebusters import PoseBusters
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import trust_model as tm  # noqa: E402
import zika_recipe_test as zr  # noqa: E402
from pose_features import PB_FIELDS, Sample, pair_rmsd  # noqa: E402
from trust_common import ROOT, ligand_descriptors  # noqa: E402

RUNS = {"boltz2": "devset_tune_potentials_modal", "protenix": "protenix_tune"}
N_BOOT = 2000


def rnp_models():
    df = tm.load()
    df["id_split"] = df.id_cluster.map(tm.split_clusters(df))
    isos = {}
    df["f_cal"] = np.nan
    for gen, g in df.groupby("id_generator"):
        tr = g[g.id_split == "train"]
        isos[gen] = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(tr.f_ranking_score, tr.y_full)
        df.loc[g.index, "f_cal"] = isos[gen].predict(g.f_ranking_score) + 1e-6 * g.f_ranking_score
    pairs = pd.read_csv(tm.TRUST / "rnp_struct_pairs.csv")
    t = pd.concat([tm.pool_table(df, pairs, p, tm.POOLS[p]) for p in ("P1", "P2")], ignore_index=True)
    tr = t[t.id_split == "train"]
    models = {}
    for m in ("M1", "M2"):
        kind, fs = tm.MODELS[m]
        feats = tm.FEATS["mixed"][fs]
        models[m] = (tm.make_model(kind).fit(tr[[f"f_{f}" for f in feats]], tr.y_full), feats)
    return models, isos


def iptm_feats(conf: dict) -> dict:
    pc = conf.get("pair_chains_iptm")
    if pc is not None:  # Boltz layout: dict of dicts, ligand = last chain
        lig = str(len(pc) - 1)
        prot = [c for c in pc if c != lig]
        pl, lp = [pc[p][lig] for p in prot], [pc[lig][p] for p in prot]
    else:  # Protenix: symmetric 3x3 list, chains A, B, ligand
        m = conf["chain_pair_iptm"]
        pl = lp = [m[0][2], m[1][2]]
    return {"prot_lig_iptm_avg": np.mean(pl), "prot_lig_iptm_min": min(pl), "prot_lig_iptm_max": max(pl),
            "lig_prot_iptm_avg": np.mean(lp), "lig_prot_iptm_min": min(lp), "lig_prot_iptm_max": max(lp)}


def zika_samples() -> tuple[pd.DataFrame, dict]:
    dev = pd.read_csv(ROOT / "data/devset/devset.csv").set_index("Molecule_Name")
    buster = PoseBusters(config="dock")
    rows, poses = [], {}
    for gen, run in RUNS.items():
        d = ROOT / "predictions" / run
        pb = pd.read_csv(d / "posebusters_samples.csv").set_index(["Molecule_Name", "sample"])
        for pdir in sorted(p for p in d.glob("**/boltz_results_*/predictions/*") if p.is_dir()):
            name = pdir.name
            for cj in sorted(pdir.glob(f"confidence_{name}_model_*.json")):
                k = int(cj.stem.rsplit("_", 1)[1])
                conf = json.loads(cj.read_text())
                lig, prot = d / "_posebusters" / f"{name}_model_{k}_lig.sdf", d / "_posebusters" / f"{name}_model_{k}_prot.pdb"
                poses[(gen, name, k)] = Sample(lig, prot)
                rep = buster.bust([lig], None, prot, full_report=True).iloc[0]
                row = {"gen": gen, "Molecule_Name": name, "sample": k, "f_ranking_score": conf["confidence_score"],
                       "pb_pass": bool(pb.loc[(name, k), "pb_pass"])}
                row |= {f"f_{c}": v for c, v in iptm_feats(conf).items()}
                row |= {f"f_{new}": rep.get(old, np.nan) for old, new in PB_FIELDS.items()}
                rows.append(row)
    s = pd.DataFrame(rows)
    assert set(s.Molecule_Name) <= set(dev.index[dev.split == "tune"])
    lig = pd.DataFrame({n: ligand_descriptors(dev.loc[n, "SMILES"]) for n in s.Molecule_Name.unique()}).T
    s = s.join(lig.add_prefix("f_"), on="Molecule_Name")
    s["f_pb_pass"] = s.pb_pass.astype(int)
    s["f_stereo_ok"] = s.pb_pass.astype(int)  # Zika pb_pass is the 22-check, which includes stereo
    s["f_graph_ok"] = 1
    return s, poses


def pool_features(s: pd.DataFrame, poses: dict, isos: dict) -> pd.DataFrame:
    s = s.copy()
    s["f_cal"] = [isos[g].predict([v])[0] + 1e-6 * v for g, v in zip(s.gen, s.f_ranking_score)]
    out = []
    for name, g in s.groupby("Molecule_Name"):
        g = g.sort_values(["gen", "sample"]).copy()
        keys = list(zip(g.gen, g.Molecule_Name, g["sample"]))
        n = len(keys)
        m = np.zeros((n, n))
        for i in range(n):
            for j in range(i + 1, n):
                v = pair_rmsd(poses[keys[i]], poses[keys[j]])
                m[i, j] = m[j, i] = 99.0 if np.isnan(v) else v
        gen = g.gen.to_numpy()
        same = gen[:, None] == gen[None, :]
        off = ~np.eye(n, dtype=bool)
        close = m < tm.AGREE
        g["f_agree_within"] = (close & same & off).sum(1) / np.maximum((same & off).sum(1), 1)
        g["f_agree_cross"] = (close & ~same).sum(1) / np.maximum((~same).sum(1), 1)
        g["f_mean_rmsd_cross"] = np.where(~same, np.minimum(m, 20), 0).sum(1) / np.maximum((~same).sum(1), 1)
        cl = fcluster(linkage(squareform(np.minimum(m, 50), checks=False), "single"), t=tm.AGREE, criterion="distance")
        g["f_cluster_frac"] = pd.Series(cl).map(pd.Series(cl).value_counts()).to_numpy() / n
        out.append(g)
    t = pd.concat(out, ignore_index=True)
    t["f_cal_rank_gen"] = t.groupby(["Molecule_Name", "gen"]).f_cal.rank(ascending=False)
    t["f_cal_gap_gen"] = t.groupby(["Molecule_Name", "gen"]).f_cal.transform("max") - t.f_cal
    t["f_cal_rank_pool"] = t.groupby("Molecule_Name").f_cal.rank(ascending=False)
    t["f_cal_gap_pool"] = t.groupby("Molecule_Name").f_cal.transform("max") - t.f_cal
    return t


def loco_logistic(x: np.ndarray, y: np.ndarray, cl: np.ndarray) -> np.ndarray:
    oof = np.zeros(len(y))
    for c in np.unique(cl):
        te = cl == c
        mu, sd = x[~te].mean(), x[~te].std() or 1.0
        if y[~te].min() == y[~te].max():
            oof[te] = y[~te].mean()
            continue
        oof[te] = LogisticRegression(C=np.inf, max_iter=1000).fit(((x[~te] - mu) / sd)[:, None], y[~te]).predict_proba(((x[te] - mu) / sd)[:, None])[:, 1]
    return oof


def auc_diff_ci(y, a, b, cl, rng):
    ids, inv = np.unique(cl, return_inverse=True)
    groups = [np.flatnonzero(inv == i) for i in range(len(ids))]
    d = []
    for _ in range(N_BOOT):
        idx = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        if 0 < y[idx].mean() < 1:
            d.append(roc_auc_score(y[idx], a[idx]) - roc_auc_score(y[idx], b[idx]))
    return np.percentile(d, [2.5, 97.5])


def main() -> None:
    models, isos = rnp_models()
    s, poses = zika_samples()
    t = pool_features(s, poses, isos)
    for m, (model, feats) in models.items():
        t[f"p_{m}"] = model.predict_proba(t[[f"f_{f}" for f in feats]])[:, 1]
    # labels and the recipe test's R2 pick
    lab = zr.load()
    lab = lab[lab.gen.isin(["b42", "px"])].copy()
    lab["gen"] = lab.gen.map({"b42": "boltz2", "px": "protenix"})
    t = t.merge(lab[["gen", "Molecule_Name", "sample", "y_len", "y_off", "cluster", "confidence"]],
                on=["gen", "Molecule_Name", "sample"], validate="1:1")
    rng = np.random.default_rng(0)
    print("Zika trust stage (PREREG-zikarecipe deviation 2): pool R2 = Boltz-2 s42 + Protenix, 63 tune compounds; descriptive")
    for y, ylab in (("y_len", "lenient (primary)"), ("y_off", "official")):
        t["p_rec"] = zr.calibrate(t.rename(columns={"gen": "gen"}), y)  # recipe's leave-cluster-out per-generator calibration
        picks = []
        for name, g in t.groupby("Molecule_Name"):
            gate = g[g.pb_pass] if g.pb_pass.any() else g
            picks.append(gate.loc[gate.p_rec.idxmax()])
        p = pd.DataFrame(picks)
        yv, cl = p[y].to_numpy(), p.cluster.to_numpy()
        scores = {
            "B' recipe calibrated confidence x PB": (p.p_rec * p.pb_pass).to_numpy(),
            "step-6 interface ipTM (LOCO logistic)": loco_logistic(p.f_prot_lig_iptm_min.to_numpy(), yv, cl),
        }
        for m in models:
            logit = np.log(p[f"p_{m}"].clip(1e-6, 1 - 1e-6) / (1 - p[f"p_{m}"].clip(1e-6, 1 - 1e-6))).to_numpy()
            scores[f"{m} RnP-trained, raw P"] = p[f"p_{m}"].to_numpy()
            scores[f"{m} RnP-trained, LOCO recalibrated"] = loco_logistic(logit, yv, cl)
        scores["cross-generator agreement alone"] = p.f_agree_cross.to_numpy()
        print(f"\n=== {ylab}: picks right {int(yv.sum())}/63 (picked from Protenix: {int((p.gen == 'protenix').sum())}) ===")
        base = scores["B' recipe calibrated confidence x PB"]
        for k, v in scores.items():
            auc = roc_auc_score(yv, v)
            brier = np.mean((np.clip(v, 0, 1) - yv) ** 2) if v.max() <= 1 and v.min() >= 0 else np.nan
            line = f"  {k:42s} AUROC {auc:.3f}  Brier {brier:.3f}  mean P {np.mean(v):.2f}"
            if not k.startswith("B'"):
                lo, hi = auc_diff_ci(yv, v, base, cl, rng)
                line += f"  | vs B' {auc - roc_auc_score(yv, base):+.3f} [{lo:+.3f}, {hi:+.3f}]"
            print(line)
        top = np.argsort(-scores["M2 RnP-trained, LOCO recalibrated"])
        for frac in (0.2, 0.3, 0.5):
            k = int(round(frac * 63))
            print(f"  risk-coverage, M2 recalibrated: top {int(frac * 100)}% (n={k}) right {yv[top[:k]].mean():.0%}; "
                  f"B' top {int(frac * 100)}% right {yv[np.argsort(-base)[:k]].mean():.0%}")


if __name__ == "__main__":
    main()
