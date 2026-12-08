"""Run the frozen scripts/gen4_blind.py unchanged, with dev_7HP3 left out of the crystal library (written 7 Nov 2026, before any gen4 pose existed).

Why: dev_7HP3's reference numbers chain B six higher than the other 139 (PLAN C156), and the frozen code matches residues by number.
Its receptor cleaning (poolwiden.clean_receptor) fails its own assertion (chain B: 8 of 157 residues match the construct), and its
occupancy-frame fit (gen2_oc.to_common) would fail its own >= 100 matched C-alpha assertion. gen4_blind.py already treats a reference
for which analogue.ref_ligand returns None as "no usable reference" (no TD anchor, no SA template, not in the occupancy library),
so this wrapper makes ref_ligand return None for dev_7HP3 and edits no script and no data file.
Usage: same arguments as gen4_blind.py, e.g. OPENBIND_OPEN_HOLDOUT=yes-max-approved .venv/bin/python -I <this file> prep blind --only q1,q2,...
"""
import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import analogue as an  # noqa: E402

EXCLUDED = {"dev_7HP3"}
_orig = an.ref_ligand


def ref_ligand(name, smiles, *a, **k):
    if name in EXCLUDED:
        return None
    return _orig(name, smiles, *a, **k)


an.ref_ligand = ref_ligand
print(f"gen4_blind wrapper: {sorted(EXCLUDED)} treated as having no usable reference (PLAN C156)", flush=True)
sys.argv = [str(ROOT / "scripts/gen4_blind.py")] + sys.argv[1:]
runpy.run_path(str(ROOT / "scripts/gen4_blind.py"), run_name="__main__")
