"""Split dev-set references into one file per ligand copy, and check each copy's graph against its SMILES.

The organisers' scorer (tutorial/evaluation) selects `rname=LIG` as a single ligand, so a reference with
several copies on chain C would be scored as one merged molecule. We write one reference per copy, then
score against each and keep the best one, with the same ordering the official scorer uses.

OpenStructure infers ligand bonds from distances when there are no CONECT records (dev_7H1H:
12 atoms, 13 bonds in both reference and model). RDKit's distance-based connectivity is the
closest check we have, so a copy whose graph doesn't match the SMILES (missing or disordered atoms) is
flagged in ref_checks.csv as a label-quality issue.

Usage:  .venv/bin/python -I scripts/make_scoring_refs.py
"""
from pathlib import Path

import gemmi
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, rdDetermineBonds

RDLogger.DisableLog("rdApp.*")
ROOT = Path(__file__).resolve().parents[1]
REF, OUT = ROOT / "data/devset/ref", ROOT / "data/devset/ref_scoring"


def graph_matches(residue: gemmi.Residue, smiles: str) -> tuple[bool, int, int]:
    template = Chem.MolFromSmiles(smiles)
    xyz = f"{len(residue)}\n\n" + "".join(f"{a.element.name} {a.pos.x} {a.pos.y} {a.pos.z}\n" for a in residue)
    mol = Chem.MolFromXYZBlock(xyz)
    n_ref, n_smiles = mol.GetNumAtoms(), template.GetNumHeavyAtoms()
    try:
        rdDetermineBonds.DetermineConnectivity(mol)
        AllChem.AssignBondOrdersFromTemplate(template, mol)
        return True, n_ref, n_smiles
    except Exception:  # noqa: BLE001 - any mismatch counts as "graph differs"
        return False, n_ref, n_smiles


def main() -> None:
    OUT.mkdir(exist_ok=True)
    dev = pd.read_csv(ROOT / "data/devset/devset.csv")
    rows = []
    for name, smiles in zip(dev.Molecule_Name, dev.SMILES):
        st = gemmi.read_structure(str(REF / f"{name}.pdb"))
        copies = [r for r in st[0]["C"] if r.name == "LIG"]
        for k, lig in enumerate(copies, start=1):
            one = st.clone()
            chain_c = one[0]["C"]
            for j in reversed(range(len(chain_c))):
                if chain_c[j].seqid.num != lig.seqid.num:
                    del chain_c[j]
            chain_c[0].seqid = gemmi.SeqId(1, " ")
            (OUT / f"{name}__c{k}.pdb").write_text(one.make_pdb_string())
            ok, n_ref, n_smiles = graph_matches(lig, smiles)
            rows.append({"Molecule_Name": name, "copy": k, "n_copies": len(copies), "graph_ok": ok,
                         "ref_heavy_atoms": n_ref, "smiles_heavy_atoms": n_smiles})
    checks = pd.DataFrame(rows)
    checks.to_csv(OUT / "ref_checks.csv", index=False)
    bad = checks[~checks.graph_ok]
    print(f"{checks.Molecule_Name.nunique()} compounds, {len(checks)} reference copies, "
          f"{len(bad)} copies whose graph doesn't match the SMILES")
    if len(bad):
        print(bad.to_string(index=False))


if __name__ == "__main__":
    main()
