"""Turn Boltz-2 outputs into submission PDBs: per compound, keep the highest-confidence sample that passes PoseBusters.

PoseBusters runs in "redock" mode against a reference built from the challenge SMILES. That checks the pose's
physical validity plus identity (formula, bonds, stereo, chirality) against the intended molecule. The RMSD
check is dropped because the SMILES reference has no meaningful 3D pose. If no sample passes, the
highest-confidence sample is kept and flagged. Per-sample results go to posebusters_samples.csv (trust-layer input).

Usage:
  python scripts/select_boltz_samples.py BOLTZ_OUT_DIR SUBMISSION_DIR [LIGANDS.csv]

LIGANDS.csv (Molecule_Name, SMILES) defaults to the challenge CSV; pass data/devset/devset.csv for the dev set.
"""
import json
import sys
from pathlib import Path

import pandas as pd
from posebusters import PoseBusters
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem

RDLogger.DisableLog("rdApp.*")
ROOT = Path(__file__).resolve().parents[1]
CHALLENGE_CSV = ROOT / "data/raw/openbind-blind-challenge-1-TEST-BLINDED.csv"
RMSD_COLUMNS = {"rmsd_≤_2å", "rmsd"}


def ligand_and_protein(pdb: Path, smiles: str, workdir: Path) -> tuple[Path, Path]:
    """Split a complex PDB into ligand SDF (bond orders from SMILES) and protein PDB for PoseBusters."""
    complex_mol = Chem.MolFromPDBFile(str(pdb), removeHs=False, sanitize=False)
    keep = [a.GetIdx() for a in complex_mol.GetAtoms() if a.GetPDBResidueInfo().GetResidueName().strip() == "LIG"]
    lig = Chem.RWMol(complex_mol)
    for idx in sorted(set(range(complex_mol.GetNumAtoms())) - set(keep), reverse=True):
        lig.RemoveAtom(idx)
    lig = AllChem.AssignBondOrdersFromTemplate(Chem.MolFromSmiles(smiles), Chem.RemoveHs(lig.GetMol(), sanitize=False))
    Chem.AssignStereochemistryFrom3D(lig)
    lig_path, prot_path = workdir / f"{pdb.stem}_lig.sdf", workdir / f"{pdb.stem}_prot.pdb"
    Chem.MolToMolFile(lig, str(lig_path))
    prot_path.write_text("".join(l for l in pdb.read_text().splitlines(True) if l.startswith(("ATOM", "TER"))) + "END\n")
    return lig_path, prot_path


def reference(smiles: str, workdir: Path, name: str) -> Path:
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    AllChem.EmbedMolecule(mol, randomSeed=42)
    path = workdir / f"{name}_ref.sdf"
    Chem.MolToMolFile(Chem.RemoveHs(mol), str(path))
    return path


def main() -> None:
    boltz_out, sub_dir = Path(sys.argv[1]), Path(sys.argv[2])
    smiles_of = pd.read_csv(sys.argv[3] if len(sys.argv) > 3 else CHALLENGE_CSV).set_index("Molecule_Name")["SMILES"]
    sub_dir.mkdir(parents=True, exist_ok=True)
    work = sub_dir.parent / "_posebusters"
    work.mkdir(exist_ok=True)
    buster = PoseBusters(config="redock")

    rows, sample_rows = [], []
    # **/ also covers Modal shard_<k>/ subdirectories
    for pred_dir in sorted(p for p in boltz_out.glob("**/boltz_results_*/predictions/*") if p.is_dir()):
        name = pred_dir.name
        ref = reference(smiles_of[name], work, name)
        samples = []
        for pdb in sorted(pred_dir.glob(f"{name}_model_*.pdb"), key=lambda p: int(p.stem.rsplit("_", 1)[1])):
            k = int(pdb.stem.rsplit("_", 1)[1])
            conf = json.loads((pred_dir / f"confidence_{name}_model_{k}.json").read_text())
            try:
                lig, prot = ligand_and_protein(pdb, smiles_of[name], work)
                res = buster.bust([lig], ref, prot).iloc[0]
                failed = [c for c, v in res.items() if c not in RMSD_COLUMNS and not bool(v)]
            except Exception as exc:  # noqa: BLE001 - a broken sample just counts as failing
                failed = [f"error: {exc}"]
            samples.append({"sample": k, "pdb": pdb, "confidence": conf["confidence_score"], "failed": failed})

        sample_rows += [{"Molecule_Name": name, "sample": s["sample"], "confidence": s["confidence"],
                         "pb_pass": not s["failed"], "pb_failed_checks": ";".join(s["failed"])} for s in samples]
        samples.sort(key=lambda s: -s["confidence"])
        passing = [s for s in samples if not s["failed"]]
        chosen = passing[0] if passing else samples[0]
        (sub_dir / f"{name}.pdb").write_text(chosen["pdb"].read_text())
        rows.append({
            "id": name,
            "chosen_sample": chosen["sample"],
            "confidence": round(chosen["confidence"], 4),
            "rank1_sample": samples[0]["sample"],
            "rank1_passes": not samples[0]["failed"],
            "n_passing": len(passing),
            "chosen_passes": not chosen["failed"],
            "chosen_failed_checks": ";".join(chosen["failed"]),
        })
        print(f"{name}: sample {chosen['sample']} (conf {chosen['confidence']:.3f}), {len(passing)}/{len(samples)} pass"
              + ("" if passing else f"  FAILED: {chosen['failed']}"))

    summary = pd.DataFrame(rows)
    summary.to_csv(sub_dir.parent / "selection_summary.csv", index=False)
    pd.DataFrame(sample_rows).to_csv(sub_dir.parent / "posebusters_samples.csv", index=False)
    print(f"\n{len(summary)} compounds | rank-1 passes: {summary.rank1_passes.sum()} | "
          f"after selection passes: {summary.chosen_passes.sum()}")


if __name__ == "__main__":
    main()
