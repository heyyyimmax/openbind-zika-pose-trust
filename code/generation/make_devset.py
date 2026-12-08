"""Build the labelled dev set: published ZIKV NS2B-NS3 ligand structures with the exact challenge construct.

Source: RCSB entries whose two protein chains are identical to the challenge NS2B (46 aa) and NS3 (168 aa)
sequences. All were released 2024-05 or later, after the Boltz-2 training cutoff (2023-06-01). Inputs come
from data/devset/candidates.csv and data/devset/raw/cif/ (fetched once from RCSB).

Per entry:
- the ligand of interest is the one non-additive component (DMSO, sulfate and chloride are dropped)
- entries with more than one ligand of interest are excluded (7H1N models both enantiomers of a racemate)
- the reference PDB keeps chains A/B (protein only) plus every copy of the ligand as residue LIG; for
  ligands with alternate conformations, only the highest-occupancy altloc is kept

Split: analogue clusters (Butina, Tanimoto >= 0.6 on Morgan r=2) are assigned whole to "tune" or "holdout",
per deposition group, with a fixed seed. Close analogues therefore never sit on both sides.

Usage:
  python scripts/make_devset.py
"""
import random
from pathlib import Path

import gemmi
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from rdkit.ML.Cluster import Butina

RDLogger.DisableLog("rdApp.*")
ROOT = Path(__file__).resolve().parents[1]
DEV = ROOT / "data/devset"
ADDITIVES = {"DMS", "SO4", "CL"}
TUNE_FRACTION, SEED, SIM_CUTOFF = 0.43, 0, 0.6


def write_reference(cif: Path, comp: str, out: Path) -> dict:
    st = gemmi.read_structure(str(cif))
    st.remove_hydrogens()
    model = st[0]
    lig_residues = [(ch.name, r) for ch in model for r in ch if r.name == comp]
    occ = [a.occ for _, r in lig_residues for a in r]
    altlocs = sorted({a.altloc for _, r in lig_residues for a in r if a.altloc != "\0"})

    ref = gemmi.Structure()
    ref.cell, ref.spacegroup_hm = st.cell, st.spacegroup_hm
    new_model = gemmi.Model("1")
    for chain_id in ("A", "B"):
        chain = gemmi.Chain(chain_id)
        for r in model[chain_id]:
            if r.het_flag == "A":
                chain.add_residue(r)
        new_model.add_chain(chain)
    lig_chain = gemmi.Chain("C")
    for i, (_, r) in enumerate(lig_residues, start=1):
        r = r.clone()
        if altlocs:  # keep the highest-occupancy conformer only
            best = max(altlocs, key=lambda alt: sum(a.occ for a in r if a.altloc == alt))
            for j in reversed(range(len(r))):
                if r[j].altloc not in ("\0", best):
                    del r[j]
            for a in r:
                a.altloc = "\0"
        r.name, r.het_flag, r.seqid = "LIG", "H", gemmi.SeqId(i, " ")
        lig_chain.add_residue(r)
    new_model.add_chain(lig_chain)
    ref.add_model(new_model)
    ref.setup_entities()
    out.write_text(ref.make_pdb_string())
    return {"ref_copies": len(lig_residues), "n_altlocs": len(altlocs), "lig_occ_min": round(min(occ), 2)}


def main() -> None:
    cand = pd.read_csv(DEV / "candidates.csv")
    cand = cand[~cand.comp.isin(ADDITIVES)]
    n_comps = cand.groupby("pdb").comp.nunique()
    excluded = sorted(n_comps[n_comps > 1].index)
    dev = cand[~cand.pdb.isin(excluded)].drop_duplicates("pdb").reset_index(drop=True)
    dev.insert(0, "Molecule_Name", "dev_" + dev.pdb)

    mols = [Chem.MolFromSmiles(s) for s in dev.smiles]
    fps = [rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048).GetFingerprint(m) for m in mols]
    dists = [1 - s for i in range(1, len(fps)) for s in DataStructs.BulkTanimotoSimilarity(fps[i], fps[:i])]
    cluster_of = {i: c for c, members in enumerate(Butina.ClusterData(dists, len(fps), 1 - SIM_CUTOFF, isDistData=True)) for i in members}
    dev["cluster"] = [cluster_of[i] for i in range(len(dev))]

    rng = random.Random(SEED)
    dev["split"] = "holdout"
    for _, group in dev.groupby("group"):
        clusters = sorted(group.cluster.unique())
        rng.shuffle(clusters)
        target, n = round(TUNE_FRACTION * len(group)), 0
        for c in clusters:
            if n >= target:
                break
            dev.loc[dev.cluster == c, "split"] = "tune"
            n += (group.cluster == c).sum()

    (DEV / "ref").mkdir(exist_ok=True)
    info = [write_reference(DEV / f"raw/cif/{p}.cif", c, DEV / f"ref/{n}.pdb") for p, c, n in zip(dev.pdb, dev.comp, dev.Molecule_Name)]
    dev = pd.concat([dev, pd.DataFrame(info)], axis=1).rename(columns={"smiles": "SMILES"})
    dev.to_csv(DEV / "devset.csv", index=False)
    print(f"excluded: {excluded}")
    print(dev.groupby(["group", "split"]).size().unstack().to_string())
    print(f"tune {sum(dev.split == 'tune')}, holdout {sum(dev.split == 'holdout')}, clusters {dev.cluster.nunique()}")


if __name__ == "__main__":
    main()
