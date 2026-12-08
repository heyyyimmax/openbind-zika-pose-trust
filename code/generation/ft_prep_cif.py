"""Write Protenix-ready training mmCIFs for the fine-tune (PREREG-finetune-2026-10-30, Phase B), tune entries only.

One file per entry: the NS2B and NS3 chains (author A, B), and one copy of the challenge ligand, in its ligand-bound alt loc.
Waters, hydrogens, buffer molecules and other ligand copies are dropped. Protenix itself would take the first alt loc and
every copy (C122d), so the choice is made here:
- copy: the one nearest the catalytic Ser135 OG on chain B (author numbering); single-copy entries keep their copy;
- ligand alt loc: the highest-occupancy conformer (as make_devset.write_reference); protein residues with that alt loc keep
  it, and other residues with alt locs keep their highest-occupancy one.
Categories Protenix requires (entry.id, pdbx_struct_assembly, entity_poly(_seq), refine.ls_d_res_high, exptl,
pdbx_audit_revision_history) are copied from the source file if gemmi doesn't write them.

GUARD: before the holdout opening only tune IDs (data/devset/devset.csv split == tune) are read. gemmi reads files in C++,
so the check runs before every read (C121), and every read is logged to <out>/reads.txt.

  .venv/bin/python -I scripts/ft_prep_cif.py tune [--ids FILE] [--out DIR]   # default out: data/finetune/cif_tune
"""
import sys
from pathlib import Path

import gemmi
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_scoring_refs import graph_matches  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CIF = ROOT / "data/devset/raw/cif"
MAX_TOKENS = 384
REQUIRED = ["_entry.", "_pdbx_struct_assembly.", "_entity_poly.", "_entity_poly_seq.", "_refine.", "_exptl.",
            "_pdbx_audit_revision_history."]


def opt(name: str, default=None):
    a = sys.argv[1:]
    return a[a.index(name) + 1] if name in a else default


def pick_copy(model: gemmi.Model, comp: str):
    copies = [(ch.name, r) for ch in model for r in ch if r.name == comp]
    assert copies, f"no {comp} residue"
    og = [a.pos for r in model["B"] if r.seqid.num == 135 and r.name == "SER" for a in r if a.name == "OG"]
    assert og, "chain B Ser135 OG not found"
    d = [min(a.pos.dist(og[0]) for a in r) for _, r in copies]
    i = int(np.argmin(d))
    return copies[i][0], copies[i][1].seqid, len(copies), round(float(d[i]), 2)


def best_altloc(res: gemmi.Residue) -> str:
    alts = sorted({a.altloc for a in res if a.altloc != "\0"})
    return max(alts, key=lambda alt: sum(a.occ for a in res if a.altloc == alt)) if alts else "\0"


def keep_altloc(res: gemmi.Residue, alt: str) -> None:
    for j in reversed(range(len(res))):
        if res[j].altloc not in ("\0", alt):
            del res[j]
    for a in res:
        a.altloc = "\0"


def clean(pdb: str, comp: str, smiles: str, out: Path) -> dict:
    src = CIF / f"{pdb}.cif"
    st = gemmi.read_structure(str(src))
    st.remove_hydrogens()
    st.remove_waters()
    model = st[0]
    lig_chain, lig_seqid, n_copies, d_ser = pick_copy(model, comp)
    lig_alt = "\0"
    for ch in model:
        for i in reversed(range(len(ch))):
            r = ch[i]
            is_lig = ch.name == lig_chain and r.seqid == lig_seqid and r.name == comp
            if is_lig:
                lig_alt = best_altloc(r)
            elif not (ch.name in ("A", "B") and r.het_flag == "A"):
                del ch[i]
    for ch in model:
        for r in ch:
            if ch.name == lig_chain and r.seqid == lig_seqid and r.name == comp:
                keep_altloc(r, lig_alt)
            else:
                alts = {a.altloc for a in r if a.altloc != "\0"}
                keep_altloc(r, lig_alt if lig_alt in alts else best_altloc(r))
    st.remove_empty_chains()
    st.setup_entities()
    doc = st.make_mmcif_document()
    block, srcb = doc[0], gemmi.cif.read(str(src))[0]
    block.name = pdb.lower()
    for cat in REQUIRED:
        if not block.find_mmcif_category(cat) and srcb.find_mmcif_category(cat):
            block.set_mmcif_category(cat, srcb.get_mmcif_category(cat))
    block.set_pair("_entry.id", pdb.lower())
    out.write_text(doc.as_string())
    return {"pdb": pdb, "comp": comp, "lig_chain": lig_chain, "lig_seqid": str(lig_seqid), "copies": n_copies,
            "d_ser135_og": d_ser, "lig_altloc": lig_alt.strip("\0") or "-", "smiles": smiles}


def verify(row: dict, out: Path) -> dict:
    st = gemmi.read_structure(str(out))
    model = st[0]
    lig = [r for ch in model for r in ch if r.name == row["comp"]]
    prot = {ch.name: sum(1 for r in ch if r.het_flag == "A") for ch in model}
    ok_graph, n_ref, n_smi = graph_matches(lig[0], row["smiles"]) if len(lig) == 1 else (False, 0, 0)
    blk = gemmi.cif.read(str(out))[0]
    missing = [c for c in REQUIRED if not blk.find_mmcif_category(c)]
    res = blk.find_value("_refine.ls_d_res_high")
    olig = blk.find_value("_pdbx_struct_assembly.oligomeric_count")
    alt_left = sum(1 for ch in model for r in ch for a in r if a.altloc != "\0")
    tokens = sum(prot.values()) + sum(len(r) for r in lig)
    return {"lig_copies_out": len(lig), "lig_atoms": n_ref, "smiles_heavy": n_smi, "graph_ok": ok_graph,
            "res_A": prot.get("A", 0), "res_B": prot.get("B", 0), "other_chains": sorted(set(prot) - {"A", "B", row["lig_chain"]}),
            "tokens": tokens, "resolution": res, "oligomeric_count": olig, "altlocs_left": alt_left, "missing_categories": missing}


def main() -> None:
    assert sys.argv[1:2] == ["tune"], "only 'tune' before the holdout opening"
    dev = pd.read_csv(ROOT / "data/devset/devset.csv")
    tune = dev[dev.split == "tune"]
    assert len(tune) == 63, len(tune)
    ids = Path(opt("--ids")).read_text().split() if opt("--ids") else list(tune.Molecule_Name)
    allowed = set(tune.Molecule_Name)
    bad = [i for i in ids if i not in allowed]
    assert not bad, f"refused non-tune IDs: {bad}"
    out_dir = Path(opt("--out", ROOT / "data/finetune/cif_tune"))
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    with open(out_dir / "reads.txt", "a") as log:
        for mid in ids:
            r = tune.set_index("Molecule_Name").loc[mid]
            assert mid in allowed
            log.write(f"{r.pdb}.cif\n")
            out = out_dir / f"{r.pdb.lower()}.cif"
            row = {"Molecule_Name": mid, **clean(r.pdb, r.comp, r.SMILES, out)}
            row.update(verify(row, out))
            rows.append(row)
    m = pd.DataFrame(rows)
    m.to_csv(out_dir / "manifest.csv", index=False)
    fails = m[(~m.graph_ok) | (m.lig_copies_out != 1) | (m.tokens > MAX_TOKENS) | (m.missing_categories.str.len() > 0)
              | (m.altlocs_left > 0) | (m.res_A == 0) | (m.res_B == 0) | (m.resolution.isna())]
    print(f"{len(m)} written to {out_dir}; tokens max {m.tokens.max()}; copies>1 in source: {(m.copies > 1).sum()}; "
          f"ligand alt locs: {(m.lig_altloc != '-').sum()}; failing the gate: {len(fails)}")
    if len(fails):
        print(fails[["Molecule_Name", "graph_ok", "lig_copies_out", "tokens", "missing_categories", "altlocs_left", "resolution"]].to_string())


if __name__ == "__main__":
    main()
