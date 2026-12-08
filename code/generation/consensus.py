"""Series-consistent picking on Zika tune, exactly as PREREG-consensus-2026-10-26.md (holdout/blind not touched).

  .venv/bin/python -I scripts/consensus.py neighbours   # label-free: neighbour sets (other cluster, Tanimoto, MCS rule)
  .venv/bin/python -I scripts/consensus.py support      # label-free: vote of each neighbour, support of each candidate
  .venv/bin/python -I scripts/consensus.py report       # reads tune labels: Q1 trust signal, Q2 switch rule R4 + placebo

`neighbours` and `support` never open a score file, a reference or a card truth field (asserted by `labels_closed`).
A neighbour's vote is its Boltz-2 (potentials, seed 42) PB-passing sample with the highest RAW confidence, so no label
reaches a vote through a calibration.
"""
import builtins
import json
import pickle
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFMCS

RDLogger.DisableLog("rdApp.*")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import analogue as an  # noqa: E402
from gentest_anchors import FP, MIN_CORE, MIN_FRAC  # noqa: E402
from select_boltz_samples import ligand_and_protein  # noqa: E402
from trust_common import ROOT  # noqa: E402

OUT = ROOT / "data/consensus"
TANI, MCS_TIMEOUT, MIN_NB = 0.4, 5, 3
AGREE, DISAGREE, LOW, HIGH, GAP = 1.5, 2.0, 1 / 3, 2 / 3, 1 / 3
VOTE_RUN = {"tune": "devset_tune_potentials_modal", "holdout": "devset_holdout_potentials_modal"}
LABEL_FILES = ("scores_ost.csv", "cards.json", "ref/", "ref_scoring/")


def labels_closed() -> None:
    """Fail loudly if a label-bearing file is opened while the label-free steps run."""
    real_open = builtins.open

    def guarded(file, *a, **k):
        assert not any(s in str(file) for s in LABEL_FILES), f"label file opened in a label-free step: {file}"
        return real_open(file, *a, **k)

    builtins.open = guarded
    Path_read = Path.read_text

    def read_text(self, *a, **k):
        assert not any(s in str(self) for s in LABEL_FILES), f"label file read in a label-free step: {self}"
        return Path_read(self, *a, **k)

    Path.read_text = read_text


def dev() -> pd.DataFrame:
    return pd.read_csv(ROOT / "data/devset/devset.csv").set_index("Molecule_Name")


def cmd_neighbours() -> None:
    d = dev()
    mols = {n: Chem.MolFromSmiles(s) for n, s in d.SMILES.items()}
    fps = {n: FP.GetFingerprint(m) for n, m in mols.items()}
    out = {}
    for q in d.index[d.split == "tune"]:
        nb = {}
        for n in d.index:
            if n == q or d.cluster[n] == d.cluster[q]:
                continue
            t = DataStructs.TanimotoSimilarity(fps[q], fps[n])
            if t < TANI:
                continue
            m = rdFMCS.FindMCS([mols[q], mols[n]], timeout=MCS_TIMEOUT, ringMatchesRingOnly=True, completeRingsOnly=True)
            if m.numAtoms >= MIN_CORE and m.numAtoms >= MIN_FRAC * mols[q].GetNumHeavyAtoms():
                nb[n] = {"tanimoto": round(t, 3), "core_atoms": m.numAtoms, "smarts": m.smartsString,
                         "split": d.split[n]}
        out[q] = nb
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "neighbours_tune.pkl").write_bytes(pickle.dumps(out))
    cnt = pd.Series({q: len(v) for q, v in out.items()})
    print(f"{(cnt >= MIN_NB).sum()} of {len(cnt)} tune queries have >= {MIN_NB} neighbours; >= 1: {(cnt >= 1).sum()}; "
          f"median {cnt.median():.0f}; holdout share of neighbours "
          f"{np.mean([v['split'] == 'holdout' for nb in out.values() for v in nb.values()]):.2f}")


def pdb_of(run: str, name: str, k: int) -> Path:
    hits = list((ROOT / "predictions" / run).glob(f"**/boltz_results_*/predictions/{name}/{name}_model_{k}.pdb"))
    assert len(hits) == 1, (run, name, k, hits)
    return hits[0]


def pb_table(run: str) -> pd.DataFrame:
    return pd.read_csv(ROOT / "predictions" / run / "posebusters_samples.csv")


def load_pose(pdb: Path, smiles: str, work: Path):
    """(ligand mol in SDF atom order with 3D coordinates, chain-B ATOM lines) or None if RDKit can't read the pose."""
    try:
        lp, _ = ligand_and_protein(pdb, smiles, work)
        lig = Chem.MolFromMolFile(str(lp))
        if lig is None:
            return None
    except Exception:  # noqa: BLE001 - a distorted pose RDKit can't parse back is not a candidate
        return None
    lines = [l for l in pdb.read_text().splitlines(True) if l.startswith("ATOM") and l[21] == "B" and l[76:78].strip() != "H"]
    return lig, lines


def vote_for(n: str, d: pd.DataFrame, work: Path, cache: dict):
    """Neighbour n's vote: Boltz-2 s42, PB-passing sample with the highest raw confidence."""
    if n in cache:
        return cache[n]
    run = VOTE_RUN[d.split[n]]
    pb = pb_table(run)
    pb = pb[(pb.Molecule_Name == n) & pb.pb_pass].sort_values("confidence", ascending=False)
    pose = None
    for k in pb["sample"]:
        pose = load_pose(pdb_of(run, n, int(k)), d.SMILES[n], work)
        if pose is not None:
            break
    cache[n] = pose
    return pose


def anchor_like(vote, smarts: str):
    """The dict analogue.pocket_transform / core_rmsd expect, built from a predicted vote pose (numbers shifted by +9)."""
    lig, lines = vote
    patt = Chem.MolFromSmarts(smarts)
    core = lig.GetSubstructMatch(patt)
    if not core:
        return None
    xyz = lig.GetConformer().GetPositions()
    ref = [l[:22] + f"{int(l[22:26]) + an.OFFSET_B:4d}" + l[26:] for l in lines]
    return {"smarts": smarts, "a_core_xyz": xyz[list(core)], "a_lig_xyz": xyz, "ref_prot": ref}


def soft(dist: float) -> float:
    return float(np.clip((DISAGREE - dist) / (DISAGREE - AGREE), 0.0, 1.0))


def candidates(q: str, d: pd.DataFrame, work: Path):
    """PB-passing candidates of q: R2 (b42, px) plus TD and SB where they exist, each as (arm, gen, sample, rank-key, pose)."""
    smi = d.SMILES[q]
    rows = []
    for arm, gen, run in (("R2", "b42", "devset_tune_potentials_modal"), ("R2", "px", "protenix_tune"),
                          ("TD", "td", "poolwiden_td"), ("SB", "sb", "poolwiden_sb")):
        pbp = ROOT / "predictions" / run / "posebusters_samples.csv"
        if not pbp.exists():
            continue
        pb = pd.read_csv(pbp)
        pb = pb[(pb.Molecule_Name == q)]
        for r in pb.itertuples():
            pose = None
            try:
                pdb = pdb_of(run, q, int(r.sample))
                pose = load_pose(pdb, smi, work)
            except AssertionError:
                pose = None
            rows.append({"arm": arm, "gen": gen, "sample": int(r.sample), "confidence": float(r.confidence),
                         "pb_pass": bool(r.pb_pass), "pose": pose})
    return rows


def cmd_support() -> None:
    labels_closed()
    d = dev()
    nbs = pickle.loads((OUT / "neighbours_tune.pkl").read_bytes())
    work, cache, rows = Path(tempfile.mkdtemp()), {}, []
    for q, nb in sorted(nbs.items()):
        if len(nb) < MIN_NB:
            continue
        votes = {n: vote_for(n, d, work, cache) for n in nb}
        ancs = {n: anchor_like(v, nb[n]["smarts"]) for n, v in votes.items() if v is not None}
        cands = [c for c in candidates(q, d, work) if c["pose"] is not None]
        for c in cands:
            lig, lines = c["pose"]
            xyz = lig.GetConformer().GetPositions()
            dists = []
            for n, anc in ancs.items():
                if anc is None:
                    continue
                try:
                    r, t, nres = an.pocket_transform(anc, lines)
                    dists.append(an.core_rmsd(lig, xyz @ r + t, anc))
                except Exception:  # noqa: BLE001 - too few matched pocket residues: that neighbour does not vote
                    continue
            dists = [x for x in dists if np.isfinite(x)]
            rows.append({"query": q, "arm": c["arm"], "gen": c["gen"], "sample": c["sample"],
                         "confidence": c["confidence"], "pb_pass": c["pb_pass"], "n_neighbours": len(nb),
                         "n_votes": len(dists), "support": np.mean([soft(x) for x in dists]) if dists else np.nan,
                         "dists": ";".join(f"{x:.2f}" for x in dists)})
        print(q, f"nb {len(nb)} votes {len(ancs)} cands {len(cands)}", flush=True)
    f = pd.DataFrame(rows)
    f.to_csv(OUT / "support_tune.csv", index=False)
    g = f.groupby("query").n_votes.max()
    print(f"{f['query'].nunique()} queries, {len(f)} candidate rows; queries with >= {MIN_NB} votes: {(g >= MIN_NB).sum()}")


def auroc(y, x) -> float:
    from sklearn.metrics import roc_auc_score
    y = np.asarray(y)
    return float(roc_auc_score(y, x)) if 0 < y.sum() < len(y) else float("nan")


def boot(fn, clusters: np.ndarray, rng, n: int = 2000):
    """95% cluster-bootstrap interval of fn(index array); resamples whole clusters."""
    ids = np.unique(clusters)
    by = {c: np.where(clusters == c)[0] for c in ids}
    vals = []
    for _ in range(n):
        pick = rng.choice(ids, len(ids), replace=True)
        v = fn(np.concatenate([by[c] for c in pick]))
        if np.isfinite(v):
            vals.append(v)
    return tuple(np.percentile(vals, [2.5, 97.5]).round(3))


def lco_logit(X: np.ndarray, y: np.ndarray, clusters: np.ndarray) -> np.ndarray:
    """Leave-cluster-out predictions of an L2 logistic regression (sklearn default C = 1)."""
    from sklearn.linear_model import LogisticRegression
    out = np.full(len(y), np.nan)
    for c in np.unique(clusters):
        te = clusters == c
        tr = ~te
        if y[tr].min() == y[tr].max():
            out[te] = y[tr].mean()
            continue
        out[te] = LogisticRegression(C=1.0, max_iter=1000).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    return out


def cmd_report() -> None:
    import zika_recipe_test as zr
    import poolwiden as pw
    rng = np.random.default_rng(0)
    d = dev()
    f = pd.read_csv(OUT / "support_tune.csv")
    f = f[f.groupby("query").n_votes.transform("max") >= MIN_NB].copy()
    cards = {c["id"]: c for c in json.loads((ROOT / "data/trustcard/cards.json").read_text())["tune"]}
    # candidate labels
    base = zr.load()
    lab = {}
    for r in base[base.gen.isin(["b42", "px"])].itertuples():
        lab[(r.Molecule_Name, r.gen, int(r.sample))] = (int(r.y_off), int(r.y_len))
    for arm in ("td", "sb"):
        for r in pw.arm_samples(f"poolwiden_{arm}").itertuples():
            lab[(r.Molecule_Name, arm, int(r.sample))] = (int(r.y_off), int(r.y_len))
    f["y_off"] = [lab.get((q, g, s), (np.nan, np.nan))[0] for q, g, s in zip(f["query"], f.gen, f["sample"])]
    f["y_len"] = [lab.get((q, g, s), (np.nan, np.nan))[1] for q, g, s in zip(f["query"], f.gen, f["sample"])]
    gen_of = {"boltz2": "b42", "protenix": "px"}
    queries = sorted(f["query"].unique())
    fr = {}
    for q in queries:
        c = cards[q]
        row = f[(f["query"] == q) & (f.gen == gen_of[c["generator"]]) & (f["sample"] == c["sample"])]
        assert len(row) == 1, (q, c["generator"], c["sample"])
        fr[q] = row.index[0]
    cl = np.array([d.cluster[q] for q in queries])
    print(f"queries (>= {MIN_NB} votes): {len(queries)}; candidate rows {len(f)}; clusters {len(set(cl))}")
    y_off = np.array([int(cards[q]["truth"]["right"]) for q in queries])
    y_len = np.array([int(cards[q]["truth"]["right_lenient"]) for q in queries])
    mism = sum(int(f.y_off[fr[q]]) != y_off[i] for i, q in enumerate(queries))
    print(f"frozen picks right among these: official {y_off.sum()}, lenient {y_len.sum()} (candidate-table vs card truth mismatches: {mism})")

    # ---- Q1
    s_f = np.array([f.support[fr[q]] for q in queries])
    p1 = np.clip(np.array([cards[q]["p_v1"] for q in queries]), 0.01, 0.99)
    band = pd.get_dummies(pd.Series([cards[q]["analogue_band"] for q in queries])).astype(float).to_numpy()
    lg = np.log(p1 / (1 - p1))
    print("\n== Q1: support of the frozen pick as a trust signal")
    for lab_name, y in (("official", y_off), ("lenient", y_len)):
        a = auroc(y, s_f)
        print(f"  AUROC s(f) alone [{lab_name}]: {a:.3f}  95% CI {boot(lambda i: auroc(y[i], s_f[i]), cl, rng)}")
        for nm, base_X, aug_X in (("logit P_v1", lg[:, None], np.c_[lg, s_f]),
                                  ("logit P_v1 + crystal band", np.c_[lg, band], np.c_[lg, band, s_f])):
            pb_, pa_ = lco_logit(base_X, y, cl), lco_logit(aug_X, y, cl)
            diff = lambda i: auroc(y[i], pa_[i]) - auroc(y[i], pb_[i])  # noqa: E731
            print(f"  [{lab_name}] {nm}: AUROC {auroc(y, pb_):.3f} -> with s(f) {auroc(y, pa_):.3f}; "
                  f"diff {auroc(y, pa_) - auroc(y, pb_):+.3f}  95% CI {boot(diff, cl, rng)}")

    # ---- Q2
    ARM_ORDER = {"R2": 0, "TD": 1, "SB": 2}
    print("\n== Q2: switch rule R4")
    for pool_name, arms in (("wide pool R2+TD+SB (primary)", {"R2", "TD", "SB"}), ("R2 pool (secondary)", {"R2"})):
        sw, rows, rand_net = {}, [], []
        elig = 0
        for i, q in enumerate(queries):
            sub = f[(f["query"] == q) & f.arm.isin(arms) & (f.pb_pass | (f.index == fr[q]))]
            sf = f.support[fr[q]]
            if sf > LOW + 1e-9:
                continue
            elig += 1
            key = sub.assign(is_f=(sub.index != fr[q]), ao=sub.arm.map(ARM_ORDER)).sort_values(
                ["support", "is_f", "ao", "confidence"], ascending=[False, True, True, False])
            cs = key.iloc[0]
            if cs.support >= HIGH - 1e-9 and cs.support - sf >= GAP - 1e-9 and key.index[0] != fr[q]:
                sw[q] = key.index[0]
        res = {}
        for lab_name, col, truth in (("lenient", "y_len", y_len), ("official", "y_off", y_off)):
            g = l = 0
            for q, idx in sw.items():
                new, old = int(f[col][idx]), int(truth[queries.index(q)])
                g += new > old
                l += old > new
            res[lab_name] = (g, l)
        # placebo and CI (lenient)
        pool_alt = {q: f[(f["query"] == q) & f.arm.isin(arms) & f.pb_pass & (f.index != fr[q])].index.to_numpy() for q in sw}
        for _ in range(1000):
            net = 0
            for q in sw:
                if len(pool_alt[q]):
                    net += int(f.y_len[rng.choice(pool_alt[q])]) - int(y_len[queries.index(q)])
            rand_net.append(net)
        obs = res["lenient"][0] - res["lenient"][1]
        per = np.zeros(len(queries))
        for q, idx in sw.items():
            per[queries.index(q)] = int(f.y_len[idx]) - int(y_len[queries.index(q)])
        ci = boot(lambda i: per[i].sum() / len(i) * len(queries), cl, rng)
        print(f"-- {pool_name}: eligible (s(f) <= 1/3) {elig}, switched {len(sw)}")
        for lab_name in ("lenient", "official"):
            g, l = res[lab_name]
            print(f"   {lab_name}: gained {g}, lost {l}, net {g - l:+d}")
        print(f"   lenient net 95% cluster-bootstrap CI {ci}; placebo (random switch at the same queries): "
              f"mean {np.mean(rand_net):+.2f}, p90 {np.percentile(rand_net, 90):+.1f}, "
              f"P(placebo >= observed) {np.mean(np.array(rand_net) >= obs):.3f}")
        for q, idx in sw.items():
            r = f.loc[idx]
            print(f"   {q}: s(f) {f.support[fr[q]]:.2f} -> {r.support:.2f} ({r.arm} {r.gen} s{int(r['sample'])}); "
                  f"lenient {int(y_len[queries.index(q)])}->{int(r.y_len)} official {int(y_off[queries.index(q)])}->{int(r.y_off)}")
        orc_l = sum(int(f[(f['query'] == q) & f.arm.isin(arms)].y_len.max()) for q in queries)
        orc_o = sum(int(f[(f['query'] == q) & f.arm.isin(arms)].y_off.max()) for q in queries)
        print(f"   oracle over these {len(queries)} queries in this pool: lenient {orc_l}, official {orc_o} "
              f"(frozen picks: lenient {y_len.sum()}, official {y_off.sum()})")
        if pool_name.startswith("wide"):
            go = (res["lenient"][0] - res["lenient"][1] >= 2 and res["lenient"][1] <= 1
                  and res["official"][0] - res["official"][1] >= 0 and obs > np.percentile(rand_net, 90))
            print(f"   GO-RULE (wide, lenient): {'MET' if go else 'NOT MET'}")


if __name__ == "__main__":
    {"neighbours": cmd_neighbours, "support": cmd_support, "report": cmd_report}[sys.argv[1]]()
