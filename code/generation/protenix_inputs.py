"""Protenix inputs (inputs.json + shared a3m MSAs) for any compound list, in the same format as the gentest arm A1.

Usage (from openbind-zika/):
  .venv/bin/python -I scripts/protenix_inputs.py OUT_DIR CSV [--split holdout]
CSV needs Molecule_Name and SMILES (the challenge CSV or data/devset/devset.csv; --split filters the dev set).
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gentest_inputs import MSA, a3m  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("csv")
ap.add_argument("--split")
a = ap.parse_args()
out = Path(a.out)
assert not out.exists(), f"{out} exists; refusing to overwrite"
(out / "msa").mkdir(parents=True)
seq = {}
for chain, path in MSA.items():
    df = pd.read_csv(path)
    assert df.key.iloc[0] == 0
    seq[chain] = df.sequence.iloc[0]
    (out / "msa" / chain).mkdir()
    (out / "msa" / chain / "pairing.a3m").write_text(a3m(df, True))
    (out / "msa" / chain / "non_pairing.a3m").write_text(a3m(df, False))
tgt = pd.read_csv(a.csv)
if a.split:
    tgt = tgt[tgt.split == a.split]
jobs = [{"name": n, "sequences": [
    {"proteinChain": {"sequence": seq[c], "count": 1, "pairedMsaPath": f"MSADIR/{c}/pairing.a3m",
                      "unpairedMsaPath": f"MSADIR/{c}/non_pairing.a3m"}} for c in ("A", "B")
] + [{"ligand": {"ligand": smi, "count": 1}}]} for n, smi in zip(tgt.Molecule_Name, tgt.SMILES)]
(out / "inputs.json").write_text(json.dumps(jobs, indent=1))
print(f"{out}: {len(jobs)} jobs")
