"""Validate a submission zip with the official OpenBind validator, against the full blinded ID/SMILES list.

Usage: .venv/bin/python scripts/validate_submission.py submissions/<name>.zip
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tutorial"))
from validation.structure_validation import validate_structure_submission  # noqa: E402

ligands = pd.read_csv(ROOT / "data/raw/openbind-blind-challenge-1-TEST-BLINDED.csv")
ok, errors = validate_structure_submission(
    sys.argv[1],
    expected_ids=set(ligands["Molecule_Name"]),
    expected_ligand_smiles=dict(zip(ligands["Molecule_Name"], ligands["SMILES"])),
)
print("VALID" if ok else f"INVALID ({len(errors)} errors)")
for e in errors[:50]:
    print(" -", e)
sys.exit(0 if ok else 1)
