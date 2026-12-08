"""Analogue evidence on Zika tune, exactly as PREREG-analogue-2026-10-21.md (holdout and blind not touched).

  .venv/bin/python -I scripts/analogue.py anchors      # anchor per tune query (frozen gentest rule, tune other clusters)
  .venv/bin/python -I scripts/analogue.py features     # core RMSD of every R2 tune sample vs its anchor's crystal core
  .venv/bin/python -I scripts/analogue.py template     # template generator T -> predictions/template_tune/ (+ PB gate)
  docker run --rm --platform linux/amd64 -v "$PWD":/work -w /work --entrypoint ost ost-score:2.12.0 \
      scripts/score_poses.py predictions/template_tune
  .venv/bin/python -I scripts/analogue.py report > logs/analogue_tune.txt

The anchor never uses the query's own reference; core RMSD needs only the predicted pose, the SMILES and public
dev crystal structures, so it is computable for blind compounds (library = all 140 dev references there).
"""
import importlib.util
import json
import pickle
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from posebusters import PoseBusters
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem, rdFMCS
from rdkit.Chem import rdForceFieldHelpers as ffh
from rdkit.Geometry import Point3D

RDLogger.DisableLog("rdApp.*")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import zika_recipe_test as zr  # noqa: E402
from gentest_anchors import FP, MIN_CORE, MIN_FRAC, OFFSET_B  # noqa: E402
from pose_features import kabsch  # noqa: E402
from select_boltz_samples import RMSD_COLUMNS, ligand_and_protein, reference  # noqa: E402
from trust_common import ROOT  # noqa: E402

RUNS = {"b42": zr.GENS["b42"], "px": zr.GENS["px"]}
OUT = ROOT / "data/analogue"
TPL = ROOT / "predictions/template_tune"
POCKET, AGREE, DISAGREE, N_CONF = 10.0, 1.5, 2.0, 5
RELAX = ROOT / "logs/repair_loop/versions/v01.py"


def dev() -> pd.DataFrame:
    return pd.read_csv(ROOT / "data/devset/devset.csv").set_index("Molecule_Name")


def ref_ligand(name: str, smiles: str):
    """First LIG copy of a dev reference as an RDKit mol with SMILES bond orders, and its chain-B atoms; None if unusable."""
    lines = (ROOT / f"data/devset/ref/{name}.pdb").read_text().splitlines(True)
    het = [l for l in lines if l.startswith("HETATM") and l[17:20] == "LIG" and l[76:78].strip() != "H"]
    if not het:
        return None
    first = (het[0][21], het[0][22:27])
    block = "".join(l for l in het if (l[21], l[22:27]) == first and l[16] in " A") + "END\n"
    m = Chem.MolFromPDBBlock(block, removeHs=True, sanitize=False)
    try:
        m = AllChem.AssignBondOrdersFromTemplate(Chem.MolFromSmiles(smiles), m)
    except Exception:  # noqa: BLE001 - a reference whose graph differs from its SMILES can't anchor (gentest rule)
        return None
    prot = [l for l in lines if l.startswith("ATOM") and l[21] == "B" and l[76:78].strip() != "H" and l[16] in " A"]
    return m, prot


def ca_by_num(lines: list[str]) -> dict[int, tuple[str, np.ndarray]]:
    return {int(l[22:26]): (l[17:20], np.array([float(l[30:38]), float(l[38:46]), float(l[46:54])]))
            for l in lines if l[12:16].strip() == "CA"}


def cmd_anchors() -> None:
    d = dev()
    tune = d.index[d.split == "tune"]
    mols = {n: Chem.MolFromSmiles(d.SMILES[n]) for n in d.index}
    fps = {n: FP.GetFingerprint(m) for n, m in mols.items()}
    refs = {n: ref_ligand(n, d.SMILES[n]) for n in tune}
    out = {}
    for q in tune:
        cands = [a for a in tune if d.cluster[a] != d.cluster[q] and refs[a] is not None]
        for a in sorted(cands, key=lambda a: -DataStructs.TanimotoSimilarity(fps[q], fps[a])):
            m = rdFMCS.FindMCS([mols[q], mols[a]], timeout=5, ringMatchesRingOnly=True, completeRingsOnly=True)
            if m.numAtoms < MIN_CORE or m.numAtoms < MIN_FRAC * mols[q].GetNumHeavyAtoms():
                continue
            patt = Chem.MolFromSmarts(m.smartsString)
            amol, prot = refs[a]
            a_core = amol.GetSubstructMatch(patt)
            q_core = mols[q].GetSubstructMatch(patt)
            if not a_core or not q_core:
                continue
            out[q] = {"anchor": a, "tanimoto": DataStructs.TanimotoSimilarity(fps[q], fps[a]), "core_atoms": m.numAtoms,
                      "smarts": m.smartsString, "a_core_xyz": amol.GetConformer().GetPositions()[list(a_core)],
                      "a_lig_xyz": amol.GetConformer().GetPositions(), "ref_prot": prot}
            break
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "anchors_tune.pkl").write_bytes(pickle.dumps(out))
    print(f"anchors: {len(out)}/{len(tune)}; median Tanimoto {np.median([v['tanimoto'] for v in out.values()]):.2f}")


def pocket_transform(anc: dict, pred_lines: list[str]):
    """(r, t) moving predicted coordinates into the anchor's crystal frame (pocket CA Kabsch), and #residues used."""
    ref_atoms = np.array([[float(l[30:38]), float(l[38:46]), float(l[46:54])] for l in anc["ref_prot"]])
    near = np.sqrt(((ref_atoms[:, None] - anc["a_lig_xyz"][None]) ** 2).sum(2)).min(1) < POCKET
    pocket = sorted({int(l[22:26]) for l, n in zip(anc["ref_prot"], near) if n})
    rca, pca = ca_by_num(anc["ref_prot"]), ca_by_num([l for l in pred_lines if l.startswith("ATOM") and l[21] == "B"])
    keys = [k for k in pocket if k in rca and (k - OFFSET_B) in pca and rca[k][0] == pca[k - OFFSET_B][0]]
    r, t = kabsch(np.array([rca[k][1] for k in keys]), np.array([pca[k - OFFSET_B][1] for k in keys]))
    return r, t, len(keys)


def core_rmsd(lig: Chem.Mol, xyz_ref_frame: np.ndarray, anc: dict) -> float:
    patt = Chem.MolFromSmarts(anc["smarts"])
    matches = lig.GetSubstructMatches(patt, uniquify=False, maxMatches=2000)
    if not matches:
        return float("nan")
    return float(min(np.sqrt(((xyz_ref_frame[list(m)] - anc["a_core_xyz"]) ** 2).sum(1).mean()) for m in matches))


def sample_pdb(run: str, name: str, k: int) -> Path:
    hits = list((ROOT / "predictions" / run).glob(f"**/boltz_results_*/predictions/{name}/{name}_model_{k}.pdb"))
    assert len(hits) == 1, (run, name, k, hits)
    return hits[0]


def cmd_features() -> None:
    d = dev()
    anchors = pickle.loads((OUT / "anchors_tune.pkl").read_bytes())
    work = Path(tempfile.mkdtemp())
    rows = []
    for g, run in RUNS.items():
        pb = pd.read_csv(ROOT / "predictions" / run / "posebusters_samples.csv")
        for r in pb.itertuples():
            row = {"gen": g, "Molecule_Name": r.Molecule_Name, "sample": r.sample}
            anc = anchors.get(r.Molecule_Name)
            if anc is not None:
                pdb = sample_pdb(run, r.Molecule_Name, r.sample)
                lines = pdb.read_text().splitlines(True)
                rr, tt, nres = pocket_transform(anc, lines)
                lp, _ = ligand_and_protein(pdb, d.SMILES[r.Molecule_Name], work)
                lig = Chem.MolFromMolFile(str(lp))
                row |= {"core_rmsd": core_rmsd(lig, lig.GetConformer().GetPositions() @ rr + tt, anc), "pocket_res": nres}
            rows.append(row)
    f = pd.DataFrame(rows)
    f.to_csv(OUT / "core_rmsd_tune.csv", index=False)
    a = f.dropna(subset=["core_rmsd"])
    print(f"{len(f)} samples, {len(a)} with core RMSD ({a.Molecule_Name.nunique()} compounds); median {a.core_rmsd.median():.2f} A; "
          f"min pocket residues {int(a.pocket_res.min())}")


def write_complex(pred_pdb: Path, smiles: str, xyz_smiles_order: np.ndarray) -> str:
    lines = pred_pdb.read_text().splitlines(True)
    cplx = Chem.MolFromPDBFile(str(pred_pdb), removeHs=False, sanitize=False)
    idx = [a.GetIdx() for a in cplx.GetAtoms() if a.GetPDBResidueInfo().GetResidueName().strip() == "LIG"]
    rw = Chem.RWMol(cplx)
    for i in sorted(set(range(cplx.GetNumAtoms())) - set(idx), reverse=True):
        rw.RemoveAtom(i)
    template = Chem.MolFromSmiles(smiles)
    lig = AllChem.AssignBondOrdersFromTemplate(template, rw.GetMol())
    match = lig.GetSubstructMatch(template)
    by_lig = {match[i]: xyz_smiles_order[i] for i in range(template.GetNumAtoms())}
    out, j = [], 0
    for l in lines:
        if l.startswith("HETATM") and l[17:20].strip() == "LIG":
            x, y, z = by_lig[j]
            l = f"{l[:30]}{x:8.3f}{y:8.3f}{z:8.3f}{l[54:]}"
            j += 1
        out.append(l)
    return "".join(out)


def cmd_template() -> None:
    d = dev()
    anchors = pickle.loads((OUT / "anchors_tune.pkl").read_bytes())
    spec = importlib.util.spec_from_file_location("repair_v01", RELAX)
    rep = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rep)
    pb = pd.read_csv(ROOT / "predictions" / RUNS["b42"] / "posebusters_samples.csv")
    buster, work, rows = PoseBusters(config="redock"), Path(tempfile.mkdtemp()), []
    pt = Chem.GetPeriodicTable()
    for q, anc in sorted(anchors.items()):
        smiles = d.SMILES[q]
        top = pb[pb.Molecule_Name == q].sort_values("confidence", ascending=False).iloc[0]
        prot_pdb = sample_pdb(RUNS["b42"], q, int(top["sample"]))
        lines = prot_pdb.read_text().splitlines(True)
        rr, tt, _ = pocket_transform(anc, lines)  # predicted -> crystal frame; inverse brings the anchor in
        core_pred = (anc["a_core_xyz"] - tt) @ rr.T
        prot = [l for l in lines if l.startswith("ATOM") and l[76:78].strip() != "H"]
        pxyz = np.array([[float(l[30:38]), float(l[38:46]), float(l[46:54])] for l in prot])
        pvdw = np.array([pt.GetRvdw(pt.GetAtomicNumber(l[76:78].strip().capitalize())) for l in prot])
        qm = Chem.MolFromSmiles(smiles)
        q_core = qm.GetSubstructMatch(Chem.MolFromSmarts(anc["smarts"]))
        qmh = Chem.AddHs(qm)
        cmap = {qi: Point3D(*core_pred[k]) for k, qi in enumerate(q_core)}
        dst_dir = TPL / "boltz_results_template/predictions" / q
        dst_dir.mkdir(parents=True, exist_ok=True)
        for s in range(N_CONF):
            row = {"Molecule_Name": q, "sample": s, "anchor": anc["anchor"], "tanimoto": round(anc["tanimoto"], 3)}
            p = AllChem.ETKDGv3()
            p.randomSeed, p.useRandomCoords = s, True
            p.SetCoordMap(cmap)
            m = Chem.Mol(qmh)
            if AllChem.EmbedMolecule(m, p) != 0:
                rows.append(row | {"ok": False, "why": "embed failed"})
                continue
            heavy = Chem.RemoveHs(m)
            xyz = heavy.GetConformer().GetPositions()
            r2, t2 = kabsch(core_pred, xyz[list(q_core)])  # align the embedded core back onto the anchor core
            xyz = xyz @ r2 + t2
            relaxed = rep._relax(xyz, qm, pxyz, pvdw)
            if relaxed is None:
                rows.append(row | {"ok": False, "why": "relax failed"})
                continue
            em = Chem.Mol(qm)
            conf = Chem.Conformer(em.GetNumAtoms())
            for i, v in enumerate(relaxed):
                conf.SetAtomPosition(i, v.tolist())
            em.AddConformer(conf, assignId=True)
            emh = Chem.AddHs(em, addCoords=True)
            energy = ffh.MMFFGetMoleculeForceField(emh, ffh.MMFFGetMoleculeProperties(emh)).CalcEnergy()
            dst = dst_dir / f"{q}_model_{s}.pdb"
            dst.write_text(write_complex(prot_pdb, smiles, relaxed))
            shutil.copy(prot_pdb.parent / f"confidence_{q}_model_{int(top['sample'])}.json", dst_dir / f"confidence_{q}_model_{s}.json")
            try:
                lp, pp = ligand_and_protein(dst, smiles, work)
                res = buster.bust([lp], reference(smiles, work, q), pp).iloc[0]
                failed = [c for c, v in res.items() if c not in RMSD_COLUMNS and not bool(v)]
            except Exception as e:  # noqa: BLE001
                failed = [f"error: {e}"]
            core_dev = float(np.sqrt(((relaxed[list(q_core)] - core_pred) ** 2).sum(1).mean()))
            rows.append(row | {"ok": True, "mmff": energy, "pb_pass": not failed, "pb_failed_checks": ";".join(failed),
                               "core_dev_after_relax": round(core_dev, 3)})
        print(q, sum(r.get("pb_pass", False) for r in rows if r["Molecule_Name"] == q), "/", N_CONF, "pass PB", flush=True)
    t = pd.DataFrame(rows)
    t.to_csv(TPL / "template_samples.csv", index=False)
    print(f"{t.Molecule_Name.nunique()} compounds, {int(t.ok.sum())}/{len(t)} conformers built, {int(t.pb_pass.fillna(False).sum())} pass PB")


def wilson(k: int, n: int) -> str:
    if n == 0:
        return "n=0"
    from statsmodels.stats.proportion import proportion_confint
    lo, hi = proportion_confint(k, n, method="wilson")
    return f"{k}/{n} = {k / n:.0%} [{lo:.0%}, {hi:.0%}]"


def band(c: float) -> str:
    return "none" if c != c else ("agree" if c <= AGREE else ("disagree" if c > DISAGREE else "between"))


def cmd_report() -> None:
    import zika_trust_check as zts
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    d = dev()
    anchors = pickle.loads((OUT / "anchors_tune.pkl").read_bytes())
    lab = zr.load()
    lab = lab[lab.gen.isin(RUNS)].copy()
    lab = lab.merge(pd.read_csv(OUT / "core_rmsd_tune.csv")[["gen", "Molecule_Name", "sample", "core_rmsd"]],
                    on=["gen", "Molecule_Name", "sample"], how="left", validate="1:1")
    t = pd.read_csv(TPL / "template_samples.csv")
    t = t[t.ok].merge(pd.read_csv(TPL / "scores_ost.csv"), on=["Molecule_Name", "sample"], how="left", validate="1:1")
    for v, sfx in (("len", "_lenient"), ("off", "")):
        t[f"y_{v}"] = ((t[f"BiSyRMSD{sfx}"].fillna(99) < zr.RMSD_CUT) & (t[f"LDDT-PLI{sfx}"].fillna(0) > zr.LDDT_CUT) & t.pb_pass.astype(bool)).astype(int)
    t_pick = t[t.pb_pass.astype(bool)].sort_values("mmff").groupby("Molecule_Name").head(1).set_index("Molecule_Name")
    # M2 P on every R2 sample (RnP-trained, as zika_trust_check)
    models, isos = zts.rnp_models()
    s, poses = zts.zika_samples()
    ft = zts.pool_features(s, poses, isos)
    model, feats = models["M2"]
    ft["p_M2"] = model.predict_proba(ft[[f"f_{f}" for f in feats]])[:, 1]
    ft["gen"] = ft.gen.map({"boltz2": "b42", "protenix": "px"})
    lab = lab.merge(ft[["gen", "Molecule_Name", "sample", "p_M2"]], on=["gen", "Molecule_Name", "sample"], how="left", validate="1:1")
    frag = d.hvy <= 16
    tan = pd.Series({q: a["tanimoto"] for q, a in anchors.items()})
    reliable = {q for q in tan.index if tan[q] >= 0.5 and not frag[q]}
    rng = np.random.default_rng(0)
    print("Analogue evidence on Zika tune (PREREG-analogue-2026-10-21.md, Deviation 1); R2 = Boltz-2 s42 + Protenix; holdout not read")
    print(f"anchored {len(anchors)}/63; reliable-anchor stratum (lead-like, Tanimoto >= 0.5; exploratory) {len(reliable)}")
    print(f"template T: {t.Molecule_Name.nunique()} compounds with >=1 built conformer, {len(t_pick)} with a PB-passing conformer")
    for y, ylab in (("y_len", "LENIENT (primary)"), ("y_off", "official")):
        lab["p_cal"] = zr.calibrate(lab, y)
        rows = []
        for q, g in lab.groupby("Molecule_Name"):
            gate = g[g.pb_pass] if g.pb_pass.any() else g
            p0 = gate.loc[gate.p_cal.idxmax()]
            p1 = p0
            if q in anchors and not (p0.core_rmsd <= DISAGREE):
                ok = gate[gate.pb_pass & (gate.core_rmsd <= AGREE)]
                if len(ok):
                    p1 = ok.loc[ok.p_cal.idxmax()]
            y2 = p1[y]
            used_t = False
            if q in t_pick.index and (not g.pb_pass.any() or not (p1.core_rmsd <= DISAGREE)):
                y2, used_t = int(t_pick.loc[q, y]), True
            rows.append({"q": q, "cluster": g.cluster.iloc[0], "frag": bool(frag[q]), "quality_ok": bool(g.quality_ok.iloc[0]),
                         "anch": q in anchors, "reliable": q in reliable, "band": band(p0.core_rmsd), "core": p0.core_rmsd,
                         "p_M2": p0.p_M2, "P0": int(p0[y]), "P1": int(p1[y]), "P2": int(y2), "used_T": used_t,
                         "Tpick": int(t_pick.loc[q, y]) if q in t_pick.index else 0,
                         "T_any": int(t[t.Molecule_Name == q][y].max()) if (t.Molecule_Name == q).any() else 0,
                         "oracle": int(g[y].max())})
        r = pd.DataFrame(rows).set_index("q")
        print(f"\n=== {ylab} ===")
        print(f"  P0 (frozen R2 pick) {r.P0.sum()}/63  | oracle R2 {r.oracle.sum()}  oracle R2+T {(r.oracle | r.T_any).sum()}  | T alone (chosen conformer) {r.Tpick.sum()}/{len(t_pick)}")
        for arm in ("P1", "P2"):
            gained, lost = int(((r[arm] == 1) & (r.P0 == 0)).sum()), int(((r[arm] == 0) & (r.P0 == 1)).sum())
            lo, hi = zr.boot_ci((r[arm] - r.P0).to_numpy(float), r.cluster.to_numpy(), rng)
            extra = f"; template used for {int(r.used_T.sum())}" if arm == "P2" else ""
            print(f"  {arm}: {r[arm].sum()}/63 (gained {gained}, lost {lost}; diff [{100 * lo:+.1f}, {100 * hi:+.1f}] pp){extra}")
            for q in r.index[r[arm] != r.P0]:
                print(f"      {q}: {r.P0[q]} -> {r[arm][q]}")
        print("  Q1, P0 pick success by analogue band:")
        for b in ("agree", "between", "disagree", "none"):
            x = r[r.band == b]
            xr = x[x.reliable]
            print(f"    {b:9s} all {wilson(int(x.P0.sum()), len(x)):24s} reliable-anchor {wilson(int(xr.P0.sum()), len(xr))}")
        a = r[r.anch & r.core.notna()]
        print(f"  AUROC of -core RMSD (anchored, n={len(a)}): {roc_auc_score(a.P0, -a.core):.3f}; "
              f"M2 raw on same: {roc_auc_score(a.P0, a.p_M2):.3f}")
        yv, cl = r.P0.to_numpy(), r.cluster.to_numpy()
        logit = np.log(r.p_M2.clip(1e-6, 1 - 1e-6) / (1 - r.p_M2.clip(1e-6, 1 - 1e-6))).to_numpy()
        base = zts.loco_logistic(logit, yv, cl)
        X = np.column_stack([logit, (r.band == "agree").astype(float), (r.band == "disagree").astype(float)])
        comb = np.zeros(len(yv))
        for c in np.unique(cl):
            te = cl == c
            mu, sd = X[~te].mean(0), X[~te].std(0)
            sd[sd == 0] = 1
            comb[te] = LogisticRegression(C=1.0, max_iter=2000).fit((X[~te] - mu) / sd, yv[~te]).predict_proba((X[te] - mu) / sd)[:, 1]
        lo, hi = zts.auc_diff_ci(yv, comb, base, cl, rng)
        succ = {b: r[r.band == b].P0.mean() for b in ("agree", "disagree")}
        print(f"  trust: M2 LOCO-recalibrated AUROC {roc_auc_score(yv, base):.3f}; + analogue bands {roc_auc_score(yv, comb):.3f} "
              f"(diff {roc_auc_score(yv, comb) - roc_auc_score(yv, base):+.3f} [{lo:+.3f}, {hi:+.3f}]); "
              f"agree - disagree success {100 * (succ['agree'] - succ['disagree']):+.0f} pp")
        for lab_s, m in (("fragments", r.frag), ("lead-like", ~r.frag), ("quality_ok", r.quality_ok), ("reliable-anchor", r.reliable)):
            x = r[m]
            print(f"    stratum {lab_s:15s} n={len(x):2d}  P0 {x.P0.sum()}  P1 {x.P1.sum()}  P2 {x.P2.sum()}  T {x.Tpick.sum()}  oracle {x.oracle.sum()} -> {(x.oracle | x.T_any).sum()}")
        r.to_csv(OUT / f"analogue_tune_{y}.csv")
    print("\\nDecision rules (pre-registered): pick variant forward if lenient gained - lost >= 2, lost <= 1, official not below P0; "
          "trust if AUROC gain >= 0.03 and agree - disagree >= 30 pp. Reliable-anchor stratum is exploratory (Deviation 1).")


if __name__ == "__main__":
    {"anchors": cmd_anchors, "features": cmd_features, "template": cmd_template, "report": cmd_report}[sys.argv[1]]()
