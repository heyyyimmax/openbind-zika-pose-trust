"""Pre-registered generation test, step 2: choose an analogue anchor per compound and derive contact constraints.

Rule (frozen in PREREG-gentest-2026-10-20.md before any generation run):
- Pool: tune-split dev references only (data/devset/ref), never the compound's own Butina cluster
  (leave-cluster-out). Holdout structures are not used as anchor inputs.
- Eligible anchor: maximum common substructure (ring-complete, ring-matches-ring) with >= 7 heavy atoms and
  >= 50% of the query's heavy atoms.
- Anchor = the eligible reference with the highest Morgan (r2, 2048) Tanimoto. No similarity threshold.
- Constraints: for each core atom (the MCS) take the NS3 (chain B) residue whose heavy atom is nearest in the anchor
  crystal pose (<= 4.5 A). Keep up to 4 pairs, nearest first, distinct residues and distinct atoms.
  contact: token1 = query ligand atom (Boltz atom name), token2 = chain B residue (Boltz index = author - 9);
  max_distance = (anchor atom to residue CA distance + 1.0 A) rounded up to 0.5 A, clipped to [4, 20].
- Ligand copy: first copy in the reference (deterministic).

Boltz names a SMILES ligand's atoms SYMBOL + (canonical rank over the H-added molecule + 1); reproduced here.

Usage:  .venv/bin/python -I scripts/gentest_anchors.py
"""
import json
import math
from pathlib import Path

import gemmi
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem, rdFMCS, rdFingerprintGenerator

RDLogger.DisableLog("rdApp.*")
ROOT = Path(__file__).resolve().parents[1]
OFFSET_B = 9  # Boltz index = author number - 9 on chain B, verified per reference below
MIN_CORE, MIN_FRAC, NEAR = 7, 0.5, 4.5
FP = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


def boltz_atom_names(smiles: str) -> list[str]:
    mol = AllChem.AddHs(Chem.MolFromSmiles(smiles))
    rank = AllChem.CanonicalRankAtoms(mol)
    return [a.GetSymbol().upper() + str(r + 1) for a, r in zip(mol.GetAtoms(), rank)]


def load_ref(name: str, boltz_b: str):
    """Chain B residues (CA + heavy atoms) and the first ligand copy of a reference; None if numbering fails."""
    st = gemmi.read_structure(str(ROOT / f"data/devset/ref/{name}.pdb"))
    chain_b = st[0]["B"]
    ok = sum(1 for r in chain_b if 0 <= r.seqid.num - OFFSET_B - 1 < len(boltz_b)
             and gemmi.find_tabulated_residue(r.name).one_letter_code.upper() == boltz_b[r.seqid.num - OFFSET_B - 1])
    if ok < 0.9 * len(chain_b):
        return None
    lig = [r for r in st[0]["C"] if r.name == "LIG"][0]
    return chain_b, lig


def map_ref(a: str, smiles: str):
    """PDB-order -> SMILES-order atom mapping for the first LIG copy of reference a, or None."""
    ref_mol = Chem.MolFromPDBFile(str(ROOT / f"data/devset/ref/{a}.pdb"), removeHs=True, sanitize=False)
    lig_idx = [i for i, at in enumerate(ref_mol.GetAtoms()) if at.GetPDBResidueInfo().GetResidueName().strip() == "LIG"]
    lig_mol = Chem.RWMol(ref_mol)
    for i in sorted(set(range(ref_mol.GetNumAtoms())) - set(lig_idx), reverse=True):
        lig_mol.RemoveAtom(i)
    try:
        lig_mol = AllChem.AssignBondOrdersFromTemplate(Chem.MolFromSmiles(smiles), Chem.RemoveHs(lig_mol.GetMol(), sanitize=False))
    except Exception:  # noqa: BLE001 - a reference whose graph differs from its SMILES can't anchor
        return None
    return {s: k for k, s in enumerate(lig_mol.GetSubstructMatch(Chem.MolFromSmiles(smiles)))} or None


def main() -> None:
    boltz_b = [l for l in (ROOT / "tutorial/inputs/NS2B-NS3_protein_sequence.fasta").read_text().split(">") if "Chain B" in l][0]
    boltz_b = "".join(boltz_b.splitlines()[1:])
    dev = pd.read_csv(ROOT / "data/devset/devset.csv").set_index("Molecule_Name")
    target = pd.read_csv(ROOT / "data/devset/gentest/set.csv").set_index("Molecule_Name")
    mols = {n: Chem.MolFromSmiles(s) for n, s in dev.SMILES.items()}
    fps = {n: FP.GetFingerprint(m) for n, m in mols.items()}
    refs = {n: load_ref(n, boltz_b) for n in dev.index}
    print("references with verified chain-B numbering:", sum(v is not None for v in refs.values()), "/", len(refs))

    rows, constraints = [], {}
    for q in target.index:
        qm = mols[q]
        names = boltz_atom_names(dev.SMILES[q])
        for pool in ("strict",):
            cands = [a for a in dev.index if dev.cluster[a] != dev.cluster[q] and refs[a] is not None
                     and dev.split[a] == "tune"]
            best = None
            for a in sorted(cands, key=lambda a: -DataStructs.TanimotoSimilarity(fps[q], fps[a])):
                m = rdFMCS.FindMCS([qm, mols[a]], timeout=5, ringMatchesRingOnly=True, completeRingsOnly=True)
                if m.numAtoms < MIN_CORE or m.numAtoms < MIN_FRAC * qm.GetNumHeavyAtoms():
                    continue
                patt = Chem.MolFromSmarts(m.smartsString)
                q_core, a_core = qm.GetSubstructMatch(patt), mols[a].GetSubstructMatch(patt)
                if not q_core or not a_core:
                    continue
                mapping = map_ref(a, dev.SMILES[a])
                if mapping is None:
                    continue
                best = (a, DataStructs.TanimotoSimilarity(fps[q], fps[a]), m.numAtoms, q_core, a_core, mapping)
                break  # candidates are in descending Tanimoto order, so the first eligible one is the anchor
            if best is None:
                rows.append({"Molecule_Name": q, "pool": pool, "anchor": None})
                continue
            a, tan, ncore, q_core, a_core, smiles_to_pdb = best
            chain_b, lig = refs[a]
            ca = {r.seqid.num: next(at for at in r if at.name == "CA").pos for r in chain_b if any(at.name == "CA" for at in r)}
            pairs = []
            for qi, ai in zip(q_core, a_core):
                p = lig[smiles_to_pdb[ai]].pos
                best_res = None
                for r in chain_b:
                    d = min(p.dist(at.pos) for at in r if at.element.name != "H")
                    if d <= NEAR and (best_res is None or d < best_res[0]) and r.seqid.num in ca:
                        best_res = (d, r.seqid.num)
                if best_res:
                    pairs.append((best_res[0], qi, best_res[1], p.dist(ca[best_res[1]])))
            chosen, used_res, used_atoms = [], set(), set()
            for d, qi, resnum, d_ca in sorted(pairs):
                if resnum in used_res or qi in used_atoms or len(chosen) == 4:
                    continue
                used_res.add(resnum), used_atoms.add(qi)
                chosen.append({"atom": names[qi], "residue": resnum - OFFSET_B,
                               "max_distance": float(min(20.0, max(4.0, math.ceil((d_ca + 1.0) * 2) / 2)))})
            constraints[f"{q}|{pool}"] = chosen
            rows.append({"Molecule_Name": q, "pool": pool, "anchor": a, "anchor_split": dev.split[a],
                         "anchor_cluster": int(dev.cluster[a]), "tanimoto": round(tan, 3), "core_atoms": ncore,
                         "core_frac": round(ncore / qm.GetNumHeavyAtoms(), 2), "n_constraints": len(chosen)})
    out = pd.DataFrame(rows)
    out.to_csv(ROOT / "data/devset/gentest/anchors.csv", index=False)
    (ROOT / "data/devset/gentest/constraints.json").write_text(json.dumps(constraints, indent=1, sort_keys=True))
    has = out[out.anchor.notna() & (out.n_constraints > 0)]
    print(f"anchor found for {out.anchor.notna().sum()}/{len(out)}, with >=1 constraint {len(has)}; "
          f"median Tanimoto {has.tanimoto.median():.3f}; anchors from holdout: {int((out.anchor_split == 'holdout').sum())}")


if __name__ == "__main__":
    main()
