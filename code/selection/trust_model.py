"""Learned trust model on Runs N' Poses inside the guard, then Zika recalibration (PREREG-trustmodel-2026-10-20.md).

Pools: P1 = Boltz-2 + Protenix seed0, P2 = Boltz-1x + Protenix seed0 (mixed family), P0 = Boltz-2 seed0 (single).
Label: full success (pose gates and PoseBusters dock pass from rnp_struct_samples.csv). Split by ligand cluster
50/25/25 (seed 0). Models M1-M4 (K = 4 per family) vs baseline B (per-generator calibrated confidence | PB pass).
Guard on validation: one-sided cluster-bootstrap bound at 0.05/K > 0 and gain >= 1 pp. Test opened once.
Zika: the chosen P0 method (M1 if B is chosen) applied to the pot5 tune pool and recalibrated with 2 parameters,
leave-cluster-out, vs the frozen step-6 forecast model.

Usage (from openbind-zika/):  .venv/bin/python -I scripts/trust_model.py > logs/trust_model_report.txt
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from scipy.stats import norm
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from trust_common import LIGAND, PHYSICS, TRUST  # noqa: E402

K, ALPHA, MIN_GAIN, N_BOOT, AGREE = 4, 0.05, 0.01, 2000, 2.0
POOLS = {"P1": ["boltz2", "protenix"], "P2": ["boltz1x", "protenix"], "P0": ["boltz2"]}
IPTM = ["prot_lig_iptm_avg", "prot_lig_iptm_min", "prot_lig_iptm_max", "lig_prot_iptm_avg", "lig_prot_iptm_min", "lig_prot_iptm_max"]
CONF = ["cal", "ranking_score", *IPTM, "cal_rank_gen", "cal_gap_gen", "cal_rank_pool", "cal_gap_pool"]
AGREE_W = ["agree_within", "cluster_frac"]
AGREE_X = ["agree_cross", "mean_rmsd_cross"]
PHYS = ["pb_pass", "stereo_ok", "graph_ok", *PHYSICS]
FEATS = {"mixed": {"all": CONF + AGREE_W + AGREE_X + PHYS + LIGAND, "no_agree": CONF + PHYS + LIGAND},
         "single": {"all": CONF + AGREE_W + PHYS + LIGAND, "no_agree": CONF + PHYS + LIGAND}}
MODELS = {"M1": ("logistic", "all"), "M2": ("hgb", "all"), "M3": ("logistic", "no_agree"), "M4": ("hgb", "no_agree")}


def make_model(kind: str):
    if kind == "logistic":
        return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=1.0, max_iter=2000))
    return HistGradientBoostingClassifier(random_state=0)


def load() -> pd.DataFrame:
    r = pd.read_csv(TRUST / "rnp.csv")
    r = r[(r.id_pool == "seed0") & r.id_generator.isin(["boltz2", "protenix", "boltz1x"])]
    s = pd.read_csv(TRUST / "rnp_struct_samples.csv")
    s = s.rename(columns={c: f"f_{c}" for c in s.columns if not c.startswith("id_") and c not in ("pb_pass", "error", "pb_failed")})
    df = r.merge(s, on=["id_generator", "id_system", "id_seed", "id_sample"], how="inner", validate="1:1")
    st = pd.read_csv(TRUST / "rnp_stereo.csv")[["id_generator", "id_system", "id_seed", "id_sample", "stereo_ok"]]
    df = df.merge(st, on=["id_generator", "id_system", "id_seed", "id_sample"], how="left", validate="1:1")
    df["stereo_ok"] = df.stereo_ok.fillna(False).astype(bool)
    df["f_stereo_ok"] = df.stereo_ok.astype(int)
    df["pb_pass"] = df.pb_pass.fillna(False).astype(bool)
    df["f_pb_pass"] = df.pb_pass.astype(int)
    df["f_graph_ok"] = df.f_graph_ok.fillna(False).astype(int)
    # label = pose gates and the leaderboard's PoseBusters (dock checks + stereo vs SMILES; PREREG deviations 1-2)
    df["y_full"] = (df.y_pose.astype(bool) & df.pb_pass & df.stereo_ok).astype(int)
    df["pb_pass"] = df.pb_pass & df.stereo_ok  # the selection gate is the full PB check, as on Zika
    return df


def split_clusters(df: pd.DataFrame) -> dict:
    cl = np.array(sorted(df.id_cluster.unique()), dtype=object)
    rng = np.random.default_rng(0)
    rng.shuffle(cl)
    n = len(cl)
    return {c: ("train" if i < n // 2 else "val" if i < 3 * n // 4 else "test") for i, c in enumerate(cl)}


def pool_table(df: pd.DataFrame, pairs: pd.DataFrame, pool: str, gens: list[str]) -> pd.DataFrame:
    d = df[df.id_generator.isin(gens)]
    have = d.groupby("id_system").id_generator.nunique()
    d = d[d.id_system.isin(have.index[have == len(gens)])].copy()
    d["key"] = list(zip(d.id_generator, d.id_seed, d.id_sample))
    pr = pairs[pairs.gen_i.isin(gens) & pairs.gen_j.isin(gens)]
    pr_by = {s: g for s, g in pr.groupby("id_system")}
    out = []
    for system, g in d.groupby("id_system"):
        keys = list(g.key)
        idx = {k: i for i, k in enumerate(keys)}
        m = np.full((len(keys), len(keys)), 99.0)
        np.fill_diagonal(m, 0.0)
        for row in pr_by.get(system, pd.DataFrame()).itertuples():
            a, b = (row.gen_i, row.seed_i, row.sample_i), (row.gen_j, row.seed_j, row.sample_j)
            if a in idx and b in idx:
                v = 99.0 if np.isnan(row.rmsd) else row.rmsd
                m[idx[a], idx[b]] = m[idx[b], idx[a]] = v
        gen = np.array([k[0] for k in keys])
        same = gen[:, None] == gen[None, :]
        off = ~np.eye(len(keys), dtype=bool)
        close = m < AGREE
        g = g.copy()
        g["f_agree_within"] = (close & same & off).sum(1) / np.maximum((same & off).sum(1), 1)
        if len(gens) > 1:
            g["f_agree_cross"] = (close & ~same).sum(1) / np.maximum((~same).sum(1), 1)
            g["f_mean_rmsd_cross"] = np.where(~same, np.minimum(m, 20), 0).sum(1) / np.maximum((~same).sum(1), 1)
        cl = fcluster(linkage(squareform(np.minimum(m, 50), checks=False), "single"), t=AGREE, criterion="distance") \
            if len(keys) > 1 else np.array([1])
        g["f_cluster_frac"] = pd.Series(cl).map(pd.Series(cl).value_counts()).to_numpy() / len(keys)
        out.append(g)
    t = pd.concat(out, ignore_index=True)
    t["id_pool"] = pool
    t["f_cal_rank_gen"] = t.groupby(["id_system", "id_generator"]).f_cal.rank(ascending=False)
    t["f_cal_gap_gen"] = t.groupby(["id_system", "id_generator"]).f_cal.transform("max") - t.f_cal
    t["f_cal_rank_pool"] = t.groupby("id_system").f_cal.rank(ascending=False)
    t["f_cal_gap_pool"] = t.groupby("id_system").f_cal.transform("max") - t.f_cal
    return t


def pick(t: pd.DataFrame, score: str) -> pd.DataFrame:
    """Per unit: the pose with the highest score among PB-passing poses (all if none passes)."""
    t = t.assign(_s=t[score] + np.where(t.pb_pass, 10.0, 0.0))
    return t.loc[t.groupby(["id_pool", "id_system"])._s.idxmax()]


def boot(d: np.ndarray, clusters: np.ndarray, rng) -> np.ndarray:
    ids, inv = np.unique(clusters, return_inverse=True)
    s, c = np.bincount(inv, weights=d), np.bincount(inv)
    p = rng.integers(0, len(ids), (N_BOOT, len(ids)))
    return s[p].sum(1) / c[p].sum(1)


def describe(t: pd.DataFrame, chosen: pd.DataFrame, score: str) -> str:
    y = chosen.y_full.to_numpy()
    auc = roc_auc_score(y, chosen[score]) if 0 < y.mean() < 1 else np.nan
    brier = np.mean((chosen[score].clip(0, 1) - y) ** 2)
    orc = t.groupby(["id_pool", "id_system"]).y_full.max().mean()
    return f"selected {y.mean():.1%} | oracle {orc:.1%} | Task B AUROC {auc:.3f}, Brier {brier:.3f} (n = {len(y)})"


def zika_transfer(model, feats: list[str], iso_b2: IsotonicRegression, label: str) -> None:
    z = pd.read_csv(TRUST / "zika_tune.csv")
    assert (z.id_split == "tune").all()
    t = z[z.id_pool == "pot5"].copy()
    t["f_cal"] = iso_b2.predict(t.f_ranking_score)
    t["f_pb_pass"] = t.pb_pass.astype(int)
    t["f_graph_ok"] = 1
    t["f_stereo_ok"] = t.pb_pass.astype(int)  # Zika pb_pass is the 22-check incl. stereo
    t["f_agree_within"] = t.f_agree_frac
    t["f_cal_rank_gen"] = t.groupby("id_compound").f_cal.rank(ascending=False)
    t["f_cal_gap_gen"] = t.groupby("id_compound").f_cal.transform("max") - t.f_cal
    t["f_cal_rank_pool"], t["f_cal_gap_pool"] = t.f_cal_rank_gen, t.f_cal_gap_gen
    t["p_model"] = model.predict_proba(t[[f"f_{f}" for f in feats]])[:, 1]
    t["logit"] = np.log(t.p_model.clip(1e-6, 1 - 1e-6) / (1 - t.p_model.clip(1e-6, 1 - 1e-6)))
    t = t.rename(columns={"id_compound": "id_system"}).assign(id_pool="zika")
    for ycol, lab in (("y_full", "lenient"), ("y_full_off", "official")):
        t["y_full_eval"] = t[ycol]
        sel_m = pick(t, "p_model")
        sel_p = pick(t, "f_ranking_score")
        # 2-parameter recalibration, leave-cluster-out: learned model's logit vs the step-6 ipTM-min model
        res = {}
        for name, chosen, col in (("learned model (recalibrated)", sel_m, "logit"), ("step-6 model (ipTM min)", sel_p, "f_prot_lig_iptm_min")):
            y = chosen[ycol].to_numpy()
            x = chosen[[col]].to_numpy()
            oof = np.zeros(len(y))
            for c in np.unique(chosen.id_cluster):
                te = (chosen.id_cluster == c).to_numpy()
                mu, sd = x[~te].mean(), x[~te].std() or 1.0
                oof[te] = LogisticRegression(C=np.inf, max_iter=1000).fit((x[~te] - mu) / sd, y[~te]).predict_proba((x[te] - mu) / sd)[:, 1]
            res[name] = (y.mean(), roc_auc_score(y, oof), np.mean((oof - y) ** 2))
        print(f"  Zika tune ({lab}, {label}): selected full success, learned pick {sel_m[ycol].mean():.1%} vs pipeline "
              f"{sel_p[ycol].mean():.1%} (n = {len(sel_m)})")
        for name, (rate, auc, br) in res.items():
            print(f"    Task B, leave-cluster-out: {name:30s} AUROC {auc:.3f}, Brier {br:.3f} (base rate {rate:.1%})")


def main() -> None:
    df = load()
    print(f"Trust model (PREREG-trustmodel-2026-10-20.md). Rows {len(df)}; full-success rate {df.y_full.mean():.1%}; "
          f"PB pass {df.pb_pass.mean():.1%}; graph_ok {df.f_graph_ok.mean():.1%}")
    sp = split_clusters(df)
    df["id_split"] = df.id_cluster.map(sp)
    # per-generator calibration on the train split only
    isos = {}
    df["f_cal"] = np.nan
    for gen, g in df.groupby("id_generator"):
        tr = g[g.id_split == "train"]
        isos[gen] = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(tr.f_ranking_score, tr.y_full)
        df.loc[g.index, "f_cal"] = isos[gen].predict(g.f_ranking_score) + 1e-6 * g.f_ranking_score
    pairs = pd.read_csv(TRUST / "rnp_struct_pairs.csv")
    tabs = {p: pool_table(df, pairs, p, gens) for p, gens in POOLS.items()}
    for p, t in tabs.items():
        print(f"  pool {p} ({'+'.join(POOLS[p])}): units {t.id_system.nunique()} "
              f"(train {t[t.id_split == 'train'].id_system.nunique()}, val {t[t.id_split == 'val'].id_system.nunique()}, "
              f"test {t[t.id_split == 'test'].id_system.nunique()})")
    rng = np.random.default_rng(1)
    chosen_single = None
    for family, pools in (("mixed", ["P1", "P2"]), ("single", ["P0"])):
        t = pd.concat([tabs[p] for p in pools], ignore_index=True)
        tr, va, te = (t[t.id_split == s] for s in ("train", "val", "test"))
        print(f"\n=== {family} family ({'+'.join(pools)}): train rows {len(tr)}, validation units {va.groupby(['id_pool', 'id_system']).ngroups} ===")
        base_va = pick(va, "f_cal")
        print(f"  B  calibrated confidence | PB : {describe(va, base_va, 'f_cal')}")
        fitted, gains = {}, {}
        floor = None
        for mname, (kind, fs) in MODELS.items():
            feats = FEATS[family][fs]
            m = make_model(kind).fit(tr[[f"f_{f}" for f in feats]], tr.y_full)
            fitted[mname] = (m, feats)
            v = va.assign(p_model=m.predict_proba(va[[f"f_{f}" for f in feats]])[:, 1])
            sel = pick(v, "p_model")
            d = sel.set_index(["id_pool", "id_system"]).y_full - base_va.set_index(["id_pool", "id_system"]).y_full
            cl = sel.set_index(["id_pool", "id_system"]).id_cluster.reindex(d.index).to_numpy()
            b = boot(d.to_numpy().astype(float), cl, rng)
            if floor is None:
                floor = norm.ppf(1 - ALPHA / K) * b.std(ddof=1)
            lower = np.quantile(b, ALPHA / K)
            keep = bool(lower > 0 and d.mean() >= MIN_GAIN)
            gains[mname] = (d.mean(), lower, keep)
            print(f"  {mname} {kind:8s} {fs:8s}: {describe(v, sel, 'p_model')} | gain vs B {100 * d.mean():+.1f} pp, "
                  f"lower bound {100 * lower:+.1f} pp -> {'KEPT' if keep else 'rejected'}")
        print(f"  guard floor (z at 0.05/{K} x bootstrap SE of the first model's delta) ≈ {100 * floor:.1f} pp")
        kept = [k for k, v in gains.items() if v[2]]
        winner = max(kept, key=lambda k: gains[k][0]) if kept else "B"
        print(f"  GUARD DECISION: {winner}{'' if kept else ' (no model kept; the baseline goes to test)'}")
        # test, opened once
        base_te = pick(te, "f_cal")
        print(f"  TEST  B: {describe(te, base_te, 'f_cal')}")
        for mname, (m, feats) in fitted.items():
            v = te.assign(p_model=m.predict_proba(te[[f"f_{f}" for f in feats]])[:, 1])
            sel = pick(v, "p_model")
            d = sel.set_index(["id_pool", "id_system"]).y_full - base_te.set_index(["id_pool", "id_system"]).y_full
            cl = sel.set_index(["id_pool", "id_system"]).id_cluster.reindex(d.index).to_numpy()
            lo, hi = np.percentile(boot(d.to_numpy().astype(float), cl, rng), [2.5, 97.5])
            tag = "CHOSEN" if mname == winner else "exploratory"
            print(f"  TEST  {mname} ({tag}): {describe(te, sel, 'p_model')} | vs B {100 * d.mean():+.1f} pp [{100 * lo:+.1f}, {100 * hi:+.1f}]")
            for p in pools:
                s1, b1 = sel[sel.id_pool == p], base_te[base_te.id_pool == p]
                print(f"        {p}: {mname} {s1.y_full.mean():.1%} vs B {b1.y_full.mean():.1%} (n = {len(s1)})")
        if family == "single":
            chosen_single = fitted[winner if winner != "B" else "M1"]
            print(f"\n=== Zika transfer: P0 method {winner if winner != 'B' else 'M1 (representative; B was chosen)'} ===")
            zika_transfer(*chosen_single, isos["boltz2"], winner if winner != "B" else "M1")


if __name__ == "__main__":
    main()
