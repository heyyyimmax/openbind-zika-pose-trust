"""Step 1 (label-free): verify X, extract X into its own folder, resolve the 18 Y' files, cross-check the OB0 stamp.

Run: .venv/bin/python -I data/forecast/final-zip-dryrun-2026-11-25/code/step1_prepare.py
Reads only our own predicted files, the SMILES list, selection_summary.csv (chosen_sample, PoseBusters pass flags: no outcome column) and
explore-data.json key 'swapped'. Writes only inside data/forecast/final-zip-dryrun-2026-11-25/.
"""
import hashlib
import json
import os
import zipfile
from pathlib import Path

import pandas as pd

ROOT = Path(os.environ.get("OPENBIND_ROOT", ".")).resolve()
OUT = ROOT / "data/forecast/final-zip-dryrun-2026-11-25"
X = ROOT / "submissions/2026-11-07_boltz2-protenix-veto-ftfrag.zip"
RECEIPT = json.loads((ROOT / "submissions/2026-11-07_boltz2-protenix-veto-ftfrag.zip.receipt.json").read_text())


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


assert sha(X.read_bytes()) == RECEIPT["zip_sha256"], "X zip SHA differs from its receipt"
print("X zip SHA-256 equals receipt:", RECEIPT["zip_sha256"])

xdir = OUT / "X_extracted"
assert not xdir.exists()
xdir.mkdir()
members = {}
with zipfile.ZipFile(X) as z:
    names = z.namelist()
    assert len(names) == 400 and len(set(names)) == 400
    for n in names:
        assert "/" not in n and n.endswith(".pdb") and ".." not in n
        b = z.read(n)
        members[n] = b
        (xdir / n).write_bytes(b)
print("X members:", len(members))

picks = pd.read_csv(ROOT / "submissions/2026-11-07_boltz2-protenix-veto-ftfrag.zip.picks.csv")
assert len(picks) == 400
# X members vs the resolved picks table (sha of the source file)
bad = [r.Molecule_Name for r in picks.itertuples() if sha(members[f"{r.Molecule_Name}.pdb"]) != r.pdb_sha256]
print("X members whose SHA differs from picks.csv pdb_sha256:", len(bad))

swapped = json.loads((ROOT / "trustcard/card-v3-lab/explore-data.json").read_text())["swapped"]
assert len(swapped) == 18 and len(set(swapped)) == 18
print("swapped ids:", swapped)

sel = pd.read_csv(ROOT / "predictions/ob0_blind/selection_summary.csv").set_index("id")
rows = []
stamp = {}
for line in (ROOT / "data/stamp/2026-11-03/runs/ob0_blind.sha256").read_text().splitlines():
    h, _, p = line.partition("  ")
    stamp[p.strip()] = h
for m in swapped:
    k = int(sel.loc[m, "chosen_sample"])
    conv = ROOT / f"predictions/ob0_blind/boltz_results_converted/predictions/{m}/{m}_model_{k}.pdb"
    assert conv.exists(), conv
    b = conv.read_bytes()
    sub = ROOT / f"predictions/ob0_blind/submission/{m}.pdb"
    same_sub = sub.read_bytes() == b
    hits = [(p, h) for p, h in stamp.items() if p.endswith(f"{m}_model_{k}.pdb") and "boltz_results_converted" in p]
    stamp_ok = bool(hits) and all(h == sha(b) for _, h in hits)
    px = picks.set_index("Molecule_Name").loc[m]
    rows.append({"Molecule_Name": m, "chosen_sample": k, "chosen_passes_ob0_table": bool(sel.loc[m, "chosen_passes"]),
                 "X_source": px.source, "X_run": px.run, "X_sample": int(px["sample"]), "y_path": str(conv.relative_to(ROOT)),
                 "y_sha256": sha(b), "y_equals_ob0_submission_dir_file": same_sub, "stamp_lines": len(hits), "stamp_sha_equal": stamp_ok})
df = pd.DataFrame(rows)
print(df.drop(columns=["y_path", "y_sha256"]).to_string())
df.to_csv(OUT / "lane_A18_Yprime_sources.csv", index=False)
print("Y' equals OB0 submission-dir file:", int(df.y_equals_ob0_submission_dir_file.sum()), "/ 18")
print("Y' matches 3 Nov stamp hash:", int(df.stamp_sha_equal.sum()), "/ 18 (stamp lines found:", int((df.stamp_lines > 0).sum()), ")")
print("X sources among the 18:", df.X_source.value_counts().to_dict())
print("X's pb_pass for the 18 swapped X files:", picks.set_index("Molecule_Name").loc[swapped, "pb_pass"].value_counts().to_dict())
