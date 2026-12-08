"""Arm OC of PREREG-gen2-2026-10-26.md: ligand-atom occupancy prior (typed polar / apolar) as a selector.

  .venv/bin/python -I scripts/gen2_oc.py score    # label-free: occupancy score of every PB-passing R2 candidate
  .venv/bin/python -I scripts/gen2_oc.py report   # reads tune labels: fragment rule (primary), lead-like, AUROC, placebo

Library = reference ligands of other-cluster TUNE crystals, in a common frame (chain-B CA fit onto the fixed crystal
dev_7H1H). Candidates are placed in the same frame by a chain-B CA fit of their predicted protein.
"""
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from pose_features import kabsch  # noqa: E402
from select_boltz_samples import ligand_and_protein  # noqa: E402
from trust_common import ROOT  # noqa: E402

OUT = ROOT / "data/poolwiden"
SIGMA, EPS, OFFSET_B = 1.0, 1e-3, 9
REF_ID = "dev_7H1H"
POLAR = {7, 8}
RUN = {"b42": "devset_tune_potentials_modal", "px": "protenix_tune"}


def ca_chain_b(lines: list[str], shift: int) -> dict[int, tuple[str, np.ndarray]]:
    return {int(l[22:26]) + shift: (l[17:20], np.array([float(l[30:38]), float(l[38:46]), float(l[46:54])]))
            for l in lines if l.startswith("ATOM") and l[21] == "B" and l[12:16].strip() == "CA" and l[16] in " A"}


def crystal_lines(name: str) -> list[str]:
    return (ROOT / f"data/devset/ref/{name}.pdb").read_text().splitlines()


REF_CA = ca_chain_b(crystal_lines(REF_ID), 0)


def to_common(ca: dict) -> tuple[np.ndarray, np.ndarray]:
    keys = [k for k in REF_CA if k in ca and REF_CA[k][0] == ca[k][0]]
    assert len(keys) >= 100, len(keys)
    return kabsch(np.array([REF_CA[k][1] for k in keys]), np.array([ca[k][1] for k in keys]))


def library(d: pd.DataFrame, q: str, max_t: float = 9.0, exclude: frozenset = frozenset()):
    """Heavy-atom positions (common frame) and element numbers of other-cluster tune crystal ligands.
    `max_t` < 1 drops library ligands with Morgan Tanimoto >= max_t to the query (EXPLORATORY ablation only)."""
    import analogue as an
    from gentest_anchors import FP
    from rdkit import DataStructs
    out = []
    fq = FP.GetFingerprint(Chem.MolFromSmiles(d.SMILES[q]))
    for a in d.index[(d.split == "tune") & (d.cluster != d.cluster[q])]:
        if a in exclude:
            continue
        if DataStructs.TanimotoSimilarity(fq, FP.GetFingerprint(Chem.MolFromSmiles(d.SMILES[a]))) >= max_t:
            continue
        ref = an.ref_ligand(a, d.SMILES[a])
        if ref is None:
            continue
        lig = ref[0]
        r, t = to_common(ca_chain_b(crystal_lines(a), 0))
        xyz = lig.GetConformer().GetPositions() @ r + t
        out.append((xyz, np.array([x.GetAtomicNum() for x in lig.GetAtoms()])))
    return out


def density_fn(lib, untyped: bool = False):
    pos = np.vstack([x for x, _ in lib])
    pol = np.concatenate([np.isin(z, list(POLAR)) for _, z in lib])
    n = len(lib)
    if untyped:  # EXPLORATORY ablation: every atom counts for both types
        def rho_all(x: np.ndarray, polar: bool) -> np.ndarray:
            d2 = ((x[:, None] - pos[None]) ** 2).sum(-1)
            return np.exp(-d2 / (2 * SIGMA ** 2)).sum(1) / n
        return rho_all

    def rho(x: np.ndarray, polar: bool) -> np.ndarray:
        src = pos[pol == polar]
        d2 = ((x[:, None] - src[None]) ** 2).sum(-1)
        return np.exp(-d2 / (2 * SIGMA ** 2)).sum(1) / n

    return rho


def occ_score(xyz: np.ndarray, z: np.ndarray, rho) -> float:
    polar = np.isin(z, list(POLAR))
    s = np.where(polar, np.log(rho(xyz, True) + EPS), np.log(rho(xyz, False) + EPS))
    return float(s.mean())


def cmd_score(max_t: float = 9.0, untyped: bool = False, name: str = "oc_scores_tune.csv") -> None:
    d = pd.read_csv(ROOT / "data/devset/devset.csv").set_index("Molecule_Name")
    work, rows = Path(tempfile.mkdtemp()), []
    for q in d.index[d.split == "tune"]:
        rho = density_fn(library(d, q, max_t), untyped)
        for gen, run in RUN.items():
            pb = pd.read_csv(ROOT / "predictions" / run / "posebusters_samples.csv")
            for r in pb[pb.Molecule_Name == q].itertuples():
                pdb = next((ROOT / "predictions" / run).glob(f"**/boltz_results_*/predictions/{q}/{q}_model_{r.sample}.pdb"))
                lp, _ = ligand_and_protein(pdb, d.SMILES[q], work)
                lig = Chem.MolFromMolFile(str(lp))
                ca = ca_chain_b(pdb.read_text().splitlines(), OFFSET_B)
                rr, tt = to_common(ca)
                xyz = lig.GetConformer().GetPositions() @ rr + tt
                z = np.array([a.GetAtomicNum() for a in lig.GetAtoms()])
                rows.append({"query": q, "gen": gen, "sample": int(r.sample), "pb_pass": bool(r.pb_pass),
                             "confidence": float(r.confidence), "occ": occ_score(xyz, z, rho)})
        print(q, flush=True)
    pd.DataFrame(rows).to_csv(OUT / name, index=False)


ARMS_W = {"R2b": ("devset_tune_potentials_modal", "b42"), "R2p": ("protenix_tune", "px"), "td": ("poolwiden_td", "td"),
          "tdf": ("poolwiden_tdf", "tdf"), "sb": ("poolwiden_sb", "sb"), "sa": ("poolwiden_sa", "sa")}


def used_crystals(q: str) -> frozenset:
    """Crystals any arm used for q (TD/TDf/SB anchor, SA templates): removed from the library for ALL candidates of q."""
    import pickle
    anc = pickle.loads((OUT.parent / "analogue/anchors_tune.pkl").read_bytes())
    used = {anc[q]["anchor"]} if q in anc else set()
    sa = OUT / "sa_targets" / f"{q}.json"
    used |= {t["name"] for t in json.loads(sa.read_text())["templates"]}
    return frozenset(used)


def cmd_score_wide(max_t: float = 9.0, untyped: bool = False, name: str = "ocw_scores_tune.csv") -> None:
    d = pd.read_csv(ROOT / "data/devset/devset.csv").set_index("Molecule_Name")
    work, rows = Path(tempfile.mkdtemp()), []
    for q in d.index[d.split == "tune"]:
        rho = density_fn(library(d, q, max_t, used_crystals(q)), untyped)
        for arm, (run, gen) in ARMS_W.items():
            pbp = ROOT / "predictions" / run / "posebusters_samples.csv"
            if not pbp.exists():
                continue
            pb = pd.read_csv(pbp)
            for r in pb[(pb.Molecule_Name == q) & pb.pb_pass].itertuples():
                hits = list((ROOT / "predictions" / run).glob(f"**/boltz_results_*/predictions/{q}/{q}_model_{r.sample}.pdb"))
                if len(hits) != 1:
                    continue
                try:
                    lp, _ = ligand_and_protein(hits[0], d.SMILES[q], work)
                    lig = Chem.MolFromMolFile(str(lp))
                    rr, tt = to_common(ca_chain_b(hits[0].read_text().splitlines(), OFFSET_B))
                    xyz = lig.GetConformer().GetPositions() @ rr + tt
                    z = np.array([a.GetAtomicNum() for a in lig.GetAtoms()])
                except Exception:  # noqa: BLE001 - a pose that cannot be parsed back is not a candidate
                    continue
                rows.append({"query": q, "arm": "R2" if arm.startswith("R2") else arm.upper(), "gen": gen, "sample": int(r.sample),
                             "confidence": float(r.confidence), "occ": occ_score(xyz, z, rho)})
        print(q, flush=True)
    pd.DataFrame(rows).to_csv(OUT / name, index=False)


def cmd_report(name: str = "oc_scores_tune.csv") -> None:
    sys.path.insert(0, str(HERE))
    import zika_recipe_test as zr
    from consensus import auroc, boot  # noqa: F401
    rng = np.random.default_rng(0)
    d = pd.read_csv(ROOT / "data/devset/devset.csv").set_index("Molecule_Name")
    f = pd.read_csv(OUT / name)
    base = zr.load()
    lab = {(r.Molecule_Name, r.gen, int(r["sample"])): (int(r.y_off), int(r.y_len)) for _, r in base[base.gen.isin(["b42", "px"])].iterrows()}
    f["y_off"] = [lab[(q, g, s)][0] for q, g, s in zip(f["query"], f.gen, f["sample"])]
    f["y_len"] = [lab[(q, g, s)][1] for q, g, s in zip(f["query"], f.gen, f["sample"])]
    cards = {c["id"]: c for c in json.loads((ROOT / "data/trustcard/cards.json").read_text())["tune"]}
    gen_of = {"boltz2": "b42", "protenix": "px"}
    cl = d.cluster
    print("== OC: occupancy-prior selector")
    for name, is_frag in (("fragments (primary)", True), ("lead-like (secondary)", False)):
        qs = [q for q in cards if bool(cards[q]["fragment"]) == is_frag]
        res = {"len": [0, 0], "off": [0, 0]}
        switched, per_len = [], {}
        for q in qs:
            sub = f[(f["query"] == q) & f.pb_pass]
            if sub.empty:
                continue
            best = sub.loc[sub.occ.idxmax()]
            c = cards[q]
            for lab_name, col, key in (("len", "y_len", "right_lenient"), ("off", "y_off", "right")):
                old, new = int(c["truth"][key]), int(best[col])
                res[lab_name][0] += new > old
                res[lab_name][1] += old > new
                if lab_name == "len":
                    per_len[q] = new - old
            if (best.gen, int(best["sample"])) != (gen_of[c["generator"]], c["sample"]):
                switched.append(q)
        net = res["len"][0] - res["len"][1]
        arr = np.array([per_len.get(q, 0) for q in qs])
        ci = boot(lambda i: arr[i].sum() / len(i) * len(arr), np.array([cl[q] for q in qs]), rng)
        # placebo: random PB-passing candidate per query
        plc = []
        for _ in range(1000):
            tot = 0
            for q in qs:
                sub = f[(f["query"] == q) & f.pb_pass]
                if sub.empty:
                    continue
                tot += int(sub.y_len.iloc[rng.integers(len(sub))]) - int(cards[q]["truth"]["right_lenient"])
            plc.append(tot)
        print(f"-- {name}: n {len(qs)}, differing from the frozen pick {len(switched)}; lenient gained {res['len'][0]} lost {res['len'][1]} "
              f"net {net:+d} [CI {ci}]; official gained {res['off'][0]} lost {res['off'][1]} net {res['off'][0] - res['off'][1]:+d}; "
              f"placebo mean {np.mean(plc):+.2f} p90 {np.percentile(plc, 90):+.1f} P(placebo>=obs) {np.mean(np.array(plc) >= net):.3f}")
        if is_frag:
            go = net >= 2 and res["len"][1] <= 1 and res["off"][0] - res["off"][1] >= 0 and net > np.percentile(plc, 90)
            print(f"   GO-RULE (fragments, lenient): {'MET' if go else 'NOT MET'}")
    # within-compound AUROC of the score (compounds with both right and wrong PB-passing candidates)
    for name, is_frag in (("fragments", True), ("lead-like", False)):
        aucs, conc, tot = [], 0, 0
        for q in [q for q in cards if bool(cards[q]["fragment"]) == is_frag]:
            s = f[(f["query"] == q) & f.pb_pass]
            if s.y_len.nunique() == 2:
                a = auroc(s.y_len, s.occ)
                aucs.append(a)
        print(f"within-compound AUROC of the occupancy score, {name}: mean {np.mean(aucs):.3f} over {len(aucs)} compounds with both right and wrong candidates"
              if aucs else f"{name}: no compound with both right and wrong candidates")


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "score-wide":
        kw = {}
        if "--max-t" in a:
            kw["max_t"] = float(a[a.index("--max-t") + 1])
        if "--untyped" in a:
            kw["untyped"] = True
        if "--name" in a:
            kw["name"] = a[a.index("--name") + 1]
        cmd_score_wide(**kw)
    elif a[0] == "score":
        # exploratory ablations: score --max-t 0.5 --name oc_scores_tune_excl05.csv ; score --untyped --name ...
        kw = {}
        if "--max-t" in a:
            kw["max_t"] = float(a[a.index("--max-t") + 1])
        if "--untyped" in a:
            kw["untyped"] = True
        if "--name" in a:
            kw["name"] = a[a.index("--name") + 1]
        cmd_score(**kw)
    else:
        cmd_report(*a[1:])
