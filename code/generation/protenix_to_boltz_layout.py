"""Convert Protenix outputs into the layout and format our scoring scripts read (Boltz-style PDBs).

For each <run_dir>/<name>/seed_*/predictions/<name>_sample_<k>.cif this writes, under
<out_dir>/boltz_results_converted/predictions/<name>/:
  <name>_model_<k>.pdb          chains A (NS2B, 46 aa), B (NS3, 168 aa), C = ligand residue LIG, with CONECT records
  confidence_<name>_model_<k>.json   {"confidence_score": ranking_score, plus Protenix's iptm/ptm/plddt/gpde/has_clash}
Only one seed is expected (the pre-registered test uses seed 101); sample numbers are kept.

Protenix writes ligand atoms in the SMILES heavy-atom order (checked on dev_7H1H, 2026-10-20), so bonds come from
the SMILES graph by atom index. If a ligand's element sequence doesn't match the SMILES, no CONECT is written and the
compound is listed in conversion_warnings.txt (its PoseBusters result then uses perceived bonds).

Usage (from openbind-zika/):
  .venv/bin/python -I scripts/protenix_to_boltz_layout.py RUN_DIR OUT_DIR LIGANDS.csv
"""
import json
import sys
from pathlib import Path

import gemmi
import pandas as pd
from rdkit import Chem


def convert(cif: Path, smiles: str, out_pdb: Path) -> str | None:
    st = gemmi.read_structure(str(cif))
    st.setup_entities()
    model = st[0]
    new = gemmi.Structure()
    new.cell, new.spacegroup_hm = st.cell, st.spacegroup_hm
    nm = gemmi.Model("1")
    polymers = sorted((ch for ch in model if ch[0].het_flag == "A"), key=lambda ch: len(ch))
    ligands = [ch for ch in model if ch[0].het_flag != "A"]
    assert len(polymers) == 2 and len(ligands) == 1, f"{cif.name}: {len(polymers)} polymer chains, {len(ligands)} ligand chains"
    for new_id, ch in zip(("A", "B"), polymers):  # shorter chain = NS2B = A
        c = gemmi.Chain(new_id)
        for r in ch:
            c.add_residue(r)
        nm.add_chain(c)
    lig = gemmi.Chain("C")
    for r in ligands[0]:
        r = r.clone()
        r.name, r.het_flag, r.seqid = "LIG", "H", gemmi.SeqId(1, " ")
        lig.add_residue(r)
    nm.add_chain(lig)
    new.add_model(nm)
    new.setup_entities()
    lines = new.make_pdb_string().splitlines()
    lig_lines = [i for i, l in enumerate(lines) if l.startswith("HETATM") and l[17:20] == "LIG"]
    mol = Chem.MolFromSmiles(smiles)
    elems = [l[76:78].strip().upper() for i, l in enumerate(lines) if i in set(lig_lines)]
    warn = None
    conect = []
    if elems == [a.GetSymbol().upper() for a in mol.GetAtoms()]:
        serial = [int(lines[i][6:11]) for i in lig_lines]
        for a in mol.GetAtoms():
            nbrs = [serial[n.GetIdx()] for n in a.GetNeighbors()]
            for j in range(0, len(nbrs), 4):
                conect.append("CONECT" + f"{serial[a.GetIdx()]:5d}" + "".join(f"{n:5d}" for n in nbrs[j:j + 4]))
    else:
        warn = f"{cif.parent.parent.parent.name}: ligand atom order differs from SMILES"
    body = [l for l in lines if not l.startswith(("END", "CONECT"))]
    out_pdb.write_text("\n".join(body + conect + ["END"]) + "\n")
    return warn


def main() -> None:
    run, out, csv = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    smiles = pd.read_csv(csv).set_index("Molecule_Name").SMILES
    dest = out / "boltz_results_converted" / "predictions"
    warnings, n = [], 0
    for comp_dir in sorted(p for p in run.iterdir() if p.is_dir() and p.name in smiles.index):
        name = comp_dir.name
        (dest / name).mkdir(parents=True, exist_ok=True)
        for cif in sorted(comp_dir.glob("seed_*/predictions/*_sample_*.cif")):
            k = int(cif.stem.rsplit("_", 1)[1])
            w = convert(cif, smiles[name], dest / name / f"{name}_model_{k}.pdb")
            if w and w not in warnings:
                warnings.append(w)
            conf = json.loads(cif.with_name(f"{name}_summary_confidence_sample_{k}.json").read_text())
            conf["confidence_score"] = conf["ranking_score"]
            (dest / name / f"confidence_{name}_model_{k}.json").write_text(json.dumps(conf))
            n += 1
    (out / "conversion_warnings.txt").write_text("\n".join(warnings) + "\n")
    print(f"converted {n} samples; warnings: {len(warnings)}")


if __name__ == "__main__":
    main()
