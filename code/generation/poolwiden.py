"""Pool widening on Zika tune, exactly as PREREG-poolwiden-2026-10-25.md (holdout and blind not touched).

  .venv/bin/python -I scripts/poolwiden.py prep                 # receptors + per-compound targets (label-free)
  <dockmm>/bin/python -I scripts/poolwiden_dock.py td|tdf        # Vina, writes data/poolwiden/<arm>_raw/
  .venv/bin/python -I scripts/poolwiden.py assemble td|tdf      # complexes -> predictions/poolwiden_<arm>/ (Boltz layout)
  .venv/bin/python -I scripts/select_boltz_samples.py predictions/poolwiden_<arm> predictions/poolwiden_<arm>/submission data/devset/devset.csv
  docker run ... ost-score:2.12.0 scripts/score_poses.py predictions/poolwiden_<arm>
  .venv/bin/python -I scripts/poolwiden.py report > logs/poolwiden/report_tune.txt

Everything before `report` is label-free: the anchors come from other tune clusters (frozen anchors_tune.pkl), and
no reference of the query is read. `report` is the only step that reads tune labels.
"""
import json
import pickle
import sys
from pathlib import Path

import gemmi
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem

RDLogger.DisableLog("rdApp.*")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from trust_common import ROOT  # noqa: E402

OUT = ROOT / "data/poolwiden"
REC = OUT / "receptors"
OFFSET = {"A": 43, "B": 9}  # author number - Boltz residue number (cardsignals, gentest_anchors)
POCKET_BB = 8.0  # Å, residues with any atom this close to the anchor ligand give backbone frame atoms
BOLTZ_B42 = ROOT / "predictions/devset_tune_potentials_modal"
INPUTS = ROOT / "predictions/devset_tune_potentials/inputs"


def dev() -> pd.DataFrame:
    return pd.read_csv(ROOT / "data/devset/devset.csv").set_index("Molecule_Name")


def boltz_seq() -> dict[str, str]:
    """Chain sequences exactly as Boltz saw them (from a frozen tune input YAML)."""
    import yaml
    y = yaml.safe_load(next(INPUTS.glob("*.yaml")).read_text())
    return {s["protein"]["id"]: s["protein"]["sequence"] for s in y["sequences"] if "protein" in s}


def clean_receptor(anchor: str, seq: dict[str, str]) -> Path:
    """Anchor crystal chains A/B, altloc blank or A, no H, renumbered to Boltz numbering; asserts sequence identity."""
    path = REC / f"{anchor}.pdb"
    if path.exists():
        return path
    st = gemmi.read_structure(str(ROOT / f"data/devset/ref/{anchor}.pdb"))
    st.remove_hydrogens()
    st.setup_entities()
    st.remove_ligands_and_waters()
    st.remove_alternative_conformations()  # keeps the first conformer (blank or A)
    lines, serial = [], 1
    for ch in st[0]:
        if ch.name not in OFFSET:
            continue
        ok = tot = 0
        for res in ch:
            num = res.seqid.num - OFFSET[ch.name]
            code = gemmi.find_tabulated_residue(res.name).one_letter_code.upper()
            tot += 1
            ok += 1 <= num <= len(seq[ch.name]) and seq[ch.name][num - 1] == code
            for at in res:
                el = at.element.name
                name = at.name if len(at.name) == 4 or len(el) == 2 else f" {at.name}"
                lines.append(f"ATOM  {serial:5d} {name:<4s} {res.name:>3s} {ch.name}{num:4d}    "
                             f"{at.pos.x:8.3f}{at.pos.y:8.3f}{at.pos.z:8.3f}{1.0:6.2f}{at.b_iso:6.2f}          {el:>2s}  \n")
                serial += 1
        assert ok >= 0.95 * tot, (anchor, ch.name, ok, tot)
        lines.append(f"TER   {serial:5d}      {res.name:>3s} {ch.name}{num:4d}\n")
        serial += 1
    REC.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(lines) + "END\n")
    return path


def boltz_names(q: str, smiles: str) -> list[str]:
    """LIG atom name for each SMILES heavy atom, from the frozen Boltz-2 s42 prediction (same parser for every run)."""
    pdb = next(BOLTZ_B42.glob(f"**/boltz_results_*/predictions/{q}/{q}_model_0.pdb"))
    het = [l for l in pdb.read_text().splitlines() if l.startswith("HETATM") and l[17:20] == "LIG"]
    m = Chem.MolFromPDBBlock("\n".join(het) + "\nEND\n", removeHs=False, sanitize=False)
    tpl = Chem.MolFromSmiles(smiles)
    m = AllChem.AssignBondOrdersFromTemplate(tpl, m)
    match = m.GetSubstructMatch(tpl)
    return [het[match[i]][12:16].strip() for i in range(tpl.GetNumAtoms())]


def cmd_prep() -> None:
    d = dev()
    anchors = pickle.loads((ROOT / "data/analogue/anchors_tune.pkl").read_bytes())
    seq = boltz_seq()
    (OUT / "targets").mkdir(parents=True, exist_ok=True)
    for q, anc in sorted(anchors.items()):
        assert d.split[q] == "tune" and d.split[anc["anchor"]] == "tune" and d.cluster[q] != d.cluster[anc["anchor"]]
        rec = clean_receptor(anc["anchor"], seq)
        qm = Chem.MolFromSmiles(d.SMILES[q])
        q_core = qm.GetSubstructMatch(Chem.MolFromSmarts(anc["smarts"]))
        assert len(q_core) == len(anc["a_core_xyz"])
        names = boltz_names(q, d.SMILES[q])
        lig = anc["a_lig_xyz"]
        frame = []
        prot = gemmi.read_structure(str(rec))[0]
        for ch in prot:
            for res in ch:
                if min(np.linalg.norm(lig - np.array(at.pos.tolist()), axis=1).min() for at in res) > POCKET_BB:
                    continue
                frame += [{"chain": ch.name, "resnum": res.seqid.num, "resname": res.name, "atom": at.name,
                           "xyz": list(at.pos.tolist())} for at in res if at.name in ("N", "CA", "C", "O")]
        t = {"query": q, "smiles": d.SMILES[q], "anchor": anc["anchor"], "tanimoto": anc["tanimoto"],
             "fragment": bool(d.hvy[q] <= 16), "receptor": str(rec.relative_to(ROOT)),
             "core_idx": list(q_core), "core_names": [names[i] for i in q_core],
             "core_xyz": anc["a_core_xyz"].tolist(), "anchor_lig_xyz": lig.tolist(),
             "lig_names": names, "frame": frame}
        (OUT / "targets" / f"{q}.json").write_text(json.dumps(t))
        print(q, anc["anchor"], f"T={anc['tanimoto']:.2f}", f"core {len(q_core)}", f"frame atoms {len(frame)}")
    print(f"{len(anchors)} targets, {len(list(REC.glob('*.pdb')))} receptors")


def write_complex(q: str, receptor: Path, xyz_smiles_order: np.ndarray) -> str:
    """Receptor ATOM lines + the frozen Boltz LIG block (names, order, CONECT) with new coordinates and serials."""
    pdb = next(BOLTZ_B42.glob(f"**/boltz_results_*/predictions/{q}/{q}_model_0.pdb"))
    src = pdb.read_text().splitlines()
    het = [l for l in src if l.startswith("HETATM") and l[17:20] == "LIG"]
    smiles = dev().SMILES[q]
    m = Chem.MolFromPDBBlock("\n".join(het) + "\nEND\n", removeHs=False, sanitize=False)
    tpl = Chem.MolFromSmiles(smiles)
    match = AllChem.AssignBondOrdersFromTemplate(tpl, m).GetSubstructMatch(tpl)
    by_line = {match[i]: xyz_smiles_order[i] for i in range(tpl.GetNumAtoms())}
    rec = [l for l in receptor.read_text().splitlines() if l.startswith(("ATOM", "TER"))]
    out, serial = [], 1
    for l in rec:
        out.append(f"{l[:6]}{serial:5d}{l[11:]}")
        serial += 1
    old2new = {}
    for j, l in enumerate(het):
        x, y, z = by_line[j]
        old2new[int(l[6:11])] = serial
        out.append(f"HETATM{serial:5d}{l[11:30]}{x:8.3f}{y:8.3f}{z:8.3f}{l[54:]}")
        serial += 1
    for l in src:
        if l.startswith("CONECT"):
            nums = [int(l[i:i + 5]) for i in range(6, len(l.rstrip()), 5)]
            if all(n in old2new for n in nums):
                out.append("CONECT" + "".join(f"{old2new[n]:5d}" for n in nums))
    return "\n".join(out) + "\nEND\n"


def cmd_assemble(arm: str) -> None:
    raw = OUT / f"{arm}_raw"
    dst_root = ROOT / f"predictions/poolwiden_{arm}/boltz_results_{arm}/predictions"
    n = 0
    for f in sorted(raw.glob("*.json")):
        r = json.loads(f.read_text())
        q, poses = r["query"], r["poses"]
        if not poses:
            print(q, "no pose")
            continue
        dst = dst_root / q
        dst.mkdir(parents=True, exist_ok=True)
        for k, p in enumerate(poses[:5]):
            rec = ROOT / p["receptor"] if "receptor" in p else ROOT / json.loads((OUT / "targets" / f"{q}.json").read_text())["receptor"]
            (dst / f"{q}_model_{k}.pdb").write_text(write_complex(q, rec, np.array(p["xyz"])))
            (dst / f"confidence_{q}_model_{k}.json").write_text(json.dumps(
                {"confidence_score": p.get("score", -p["vina"]), "vina": p["vina"], "core_dev": p.get("core_dev"),
                 "template": p.get("template")}))
        n += 1
    print(f"{arm}: {n} compounds assembled into {dst_root}")


def cmd_instrument(run: str) -> None:
    """Label-free: core RMSD of every sample of a run to its anchor's crystal core (analogue.py instrument)."""
    import tempfile
    import analogue as an
    from select_boltz_samples import ligand_and_protein
    d = dev()
    anchors = pickle.loads((ROOT / "data/analogue/anchors_tune.pkl").read_bytes())
    work, rows = Path(tempfile.mkdtemp()), []
    for pdb in sorted((ROOT / "predictions" / run).glob("**/boltz_results_*/predictions/*/*_model_*.pdb")):
        q, k = pdb.parent.name, int(pdb.stem.rsplit("_", 1)[1])
        anc = anchors[q]
        try:
            r, t, _ = an.pocket_transform(anc, pdb.read_text().splitlines(True))
            lp, _ = ligand_and_protein(pdb, d.SMILES[q], work)
            lig = Chem.MolFromMolFile(str(lp))
            val = an.core_rmsd(lig, lig.GetConformer().GetPositions() @ r + t, anc)
        except Exception as e:  # noqa: BLE001 - a pose that RDKit can't parse back has no core RMSD (counted below)
            print("no core RMSD:", q, k, type(e).__name__)
            val = float("nan")
        rows.append({"Molecule_Name": q, "sample": k, "core_rmsd": val})
    f = pd.DataFrame(rows)
    f.to_csv(ROOT / "predictions" / run / "core_rmsd_anchor.csv", index=False)
    print(f.groupby("Molecule_Name").core_rmsd.median().round(2).to_string())
    print(f"{run}: {len(f)} samples, median core RMSD to anchor {f.core_rmsd.median():.2f} Å")


def cmd_sa_prep() -> None:
    """SA arm (PREREG-gen2): label-free. Top-5 other-cluster TUNE templates per query (Morgan Tanimoto >= 0.25), their
    reference ligands as SDF (crystal coordinates) and cleaned receptors."""
    import analogue as an
    from gentest_anchors import FP
    from rdkit import DataStructs
    d = dev()
    tune = d.index[d.split == "tune"]
    mols = {n: Chem.MolFromSmiles(d.SMILES[n]) for n in tune}
    fps = {n: FP.GetFingerprint(m) for n, m in mols.items()}
    refs = {n: an.ref_ligand(n, d.SMILES[n]) for n in tune}
    seq = boltz_seq()
    (OUT / "sa_targets").mkdir(parents=True, exist_ok=True)
    (OUT / "templates").mkdir(parents=True, exist_ok=True)
    for n, r in refs.items():
        if r is not None:
            Chem.MolToMolFile(r[0], str(OUT / "templates" / f"{n}.sdf"))
    n_t = []
    for q in tune:
        cands = sorted(((DataStructs.TanimotoSimilarity(fps[q], fps[a]), a) for a in tune
                        if d.cluster[a] != d.cluster[q] and refs[a] is not None), reverse=True)
        cands = [(t, a) for t, a in cands if t >= 0.25][:5]
        tpl = []
        for t, a in cands:
            rec = clean_receptor(a, seq)
            tpl.append({"name": a, "tanimoto": round(t, 3), "receptor": str(rec.relative_to(ROOT)),
                        "lig_sdf": str((OUT / "templates" / f"{a}.sdf").relative_to(ROOT))})
        (OUT / "sa_targets" / f"{q}.json").write_text(json.dumps({"query": q, "smiles": d.SMILES[q],
                                                                  "fragment": bool(d.hvy[q] <= 16), "templates": tpl}))
        n_t.append(len(tpl))
    print(f"{len(n_t)} queries; templates per query: min {min(n_t)} median {np.median(n_t):.0f} max {max(n_t)}; "
          f"queries with none: {sum(x == 0 for x in n_t)}; receptors {len(list(REC.glob('*.pdb')))}")


def arm_samples(run: str) -> pd.DataFrame:
    import zika_recipe_test as zr
    d = ROOT / "predictions" / run
    s = pd.read_csv(d / "scores_ost.csv").merge(pd.read_csv(d / "posebusters_samples.csv"), on=["Molecule_Name", "sample"],
                                                validate="1:1")
    for v, sfx in (("len", "_lenient"), ("off", "")):
        s[f"y_{v}"] = ((s[f"BiSyRMSD{sfx}"].fillna(99) < zr.RMSD_CUT) & (s[f"LDDT-PLI{sfx}"].fillna(0) > zr.LDDT_CUT)
                       & s.pb_pass).astype(int)
    return s


def boot_count(flags: pd.Series, cluster: pd.Series, rng, n=2000) -> tuple[float, float]:
    """95% cluster-bootstrap interval of a count (resample clusters, rescale to the observed number of compounds)."""
    df = pd.DataFrame({"f": flags.astype(int), "c": cluster})
    g = df.groupby("c").f.agg(["sum", "count"])
    idx = rng.integers(0, len(g), (n, len(g)))
    tot = g["sum"].to_numpy()[idx].sum(1) / g["count"].to_numpy()[idx].sum(1) * len(df)
    return tuple(np.percentile(tot, [2.5, 97.5]).round(1))


def cmd_report(arms: list[str]) -> None:
    import zika_recipe_test as zr
    rng = np.random.default_rng(0)
    d = dev()
    tune = d[d.split == "tune"]
    base = zr.load()
    r2 = base[base.gen.isin(["b42", "px"])]
    pool = r2.groupby("Molecule_Name")[["y_off", "y_len"]].max()
    G, GL = set(pool.index[pool.y_off == 0]), set(pool.index[pool.y_len == 0])
    cards = {c["id"]: c for c in json.loads((ROOT / "data/trustcard/cards.json").read_text())["tune"]}
    anchors = pickle.loads((ROOT / "data/analogue/anchors_tune.pkl").read_bytes())
    S = sorted(q for q, a in anchors.items() if not cards[q]["fragment"] and a["tanimoto"] >= 0.5
               and (cards[q]["core_rmsd"] or 0) > 2.0)
    Rp = sorted(q for q in anchors if not cards[q]["fragment"] and (cards[q]["core_rmsd"] or 0) > 2.0)
    print(f"G (official gap) {len(G)}, G_L (lenient gap) {len(GL)}, S {len(S)} {S}, R' {len(Rp)}")
    assert len(G) == 38 and len(S) == 6
    for arm in arms:
        s = arm_samples(f"poolwiden_{arm}")
        o = s.groupby("Molecule_Name")[["y_off", "y_len"]].max()
        print(f"\n=== {arm}: {s.Molecule_Name.nunique()} compounds, {len(s)} samples; per-sample success "
              f"official {s.y_off.mean():.3f} lenient {s.y_len.mean():.3f}; PB pass {s.pb_pass.mean():.2f}; "
              f"compounds with >=1 PB pass {s.groupby('Molecule_Name').pb_pass.any().sum()}")
        for lab, gap, col in (("lenient on G_L (primary)", GL, "y_len"), ("official on G", G, "y_off"),
                              ("lenient on G", G, "y_len")):
            res = pd.Series({q: bool(o[col].get(q, 0)) for q in sorted(gap)})
            cl = tune.cluster.reindex(res.index)
            hits = sorted(res.index[res])
            print(f"  rescue {lab}: {res.sum()} / {len(res)} in {cl[res].nunique()} clusters "
                  f"[95% CI {boot_count(res, cl, rng)}]  {hits}")
            print(f"     fragments {sum(d.hvy[h] <= 16 for h in hits)}, lead-like {sum(d.hvy[h] > 16 for h in hits)}")
        for col in ("y_off", "y_len"):
            u = (pool[col] | o[col].reindex(pool.index).fillna(0).astype(int)).sum()
            print(f"  union oracle R2 + {arm} ({col}): {u} / 63 (R2 alone {pool[col].sum()})")
        summ = pd.read_csv(ROOT / f"predictions/poolwiden_{arm}/selection_summary.csv").set_index("id")
        for lab, group in (("S (primary)", S), ("R' (secondary)", Rp)):
            for col, key in (("y_len", "right_lenient"), ("y_off", "right")):
                gained = lost = 0
                rows = []
                for q in group:
                    old = bool(cards[q]["truth"][key])
                    if q not in summ.index or not summ.chosen_passes.get(q, False):
                        new = old  # no PB-passing pose: the rule keeps the frozen pick
                    else:
                        k = int(summ.chosen_sample[q])
                        new = bool(s.loc[(s.Molecule_Name == q) & (s["sample"] == k), col].iloc[0])
                    gained += new and not old
                    lost += old and not new
                    rows.append(f"{q}:{int(old)}->{int(new)}")
                print(f"  switch {lab} [{col}]: gained {gained}, lost {lost}, net {gained - lost:+d}"
                      + (f"   {' '.join(rows)}" if lab.startswith("S") else ""))
        cr = ROOT / f"predictions/poolwiden_{arm}/core_rmsd_anchor.csv"
        if cr.exists():
            c = pd.read_csv(cr)
            print(f"  core RMSD to anchor: median {c.core_rmsd.median():.2f} Å; samples <= 1.5 Å {np.mean(c.core_rmsd <= 1.5):.2f}")


if __name__ == "__main__":
    if sys.argv[1] == "report":
        cmd_report(sys.argv[2:])
    elif sys.argv[1] == "prep":
        cmd_prep()
    elif sys.argv[1] == "assemble":
        cmd_assemble(sys.argv[2])
    elif sys.argv[1] == "sa-prep":
        cmd_sa_prep()
    elif sys.argv[1] == "instrument":
        cmd_instrument(sys.argv[2])
    else:
        raise SystemExit(__doc__)
