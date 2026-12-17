# SPDX-License-Identifier: Apache-2.0
"""Worked example of the precedent check on public PDB entries of the Zika virus NS2B-NS3 protease.

It downloads six entries from the RCSB PDB (mmCIF), converts each to PDB text with gemmi (renaming the ligand residue to LIG,
since the five-character ligand codes do not fit the PDB format), and checks the crystal poses of three entries against a
library of three further entries. In these entries chain A is NS2B and chain B is NS3, which holds the pocket.

The three query poses are crystal structures used as stand-ins for predictions, so the example shows how the check reads
related crystals of one compound series; it says nothing about any prediction. The two generators in the cutoff table are
made-up names with example cutoffs, to show the independence flag.

  python run_example.py [--cache DIR] [--write-expected]

It compares its result with expected_output.json and exits with status 1 on a difference.
"""
import argparse
import json
import math
import sys
import tempfile
import urllib.request
from pathlib import Path

import gemmi

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import precedent_check as pc  # noqa: E402

# PDB id: (ligand code in the entry, SMILES of that ligand)
ENTRIES = {
    "7HP5": ("A1BHA", "COc1cc(nc(n1)N2CCNCC2)COc3cncnc3"),
    "7HP7": ("A1BGN", "Cc1cc(n2c(n1)ncn2)OCc3cc(nc(n3)N4CCNCC4)OC"),
    "7HPC": ("A1BGW", "Cc1c([nH]c(n1)[C@H]2CCCNC2)C(=O)NCc3c[nH]c(n3)C"),
    "7HPF": ("A1BG9", "Cc1c([nH]c(n1)[C@H]2CCCNC2)C(=O)Nc3ccccn3"),
    "7I9V": ("A1B9G", "c1cc2c(cc1NC(=O)c3cc(cc4c3cn[nH]4)Cl)CNCCO2"),
    "7I9W": ("A1B9F", "c1cc2c(cc1NC(=O)c3cc(cc4c3cn[nH]4)F)CNC2"),
}
LIBRARY = ["7HP5", "7HPC", "7I9V"]
QUERIES = ["7HP7", "7HPF", "7I9W"]
CUTOFFS = {"example-early-cutoff": "2023-06-01", "example-late-cutoff": "2025-06-30"}
KEYS = ["query", "generator", "anchor", "tanimoto", "core_atoms", "pocket_residues", "core_rmsd_A", "band", "tolerance",
        "anchor_release_date", "training_cutoff", "independence"]


def fetch(pdb_id: str, cache: Path) -> Path:
    path = cache / f"{pdb_id}.cif"
    if not path.exists():
        with urllib.request.urlopen(f"https://files.rcsb.org/download/{pdb_id}.cif", timeout=60) as r:
            path.write_bytes(r.read())
    return path


def release_date(cif_path: Path) -> str:
    """Initial release date: the first revision date in the entry's audit history."""
    block = gemmi.cif.read(str(cif_path)).sole_block()
    return block.find_values("_pdbx_audit_revision_history.revision_date")[0]


def pdb_text(cif_path: Path, ligand_code: str) -> str:
    st = gemmi.read_structure(str(cif_path))
    st.remove_hydrogens()
    n = 0
    for ch in st[0]:
        for res in ch:
            if res.name == ligand_code:
                res.name = "LIG"
                n += 1
    if n == 0:
        raise ValueError(f"{ligand_code} not found in {cif_path.name}")
    return st.make_pdb_string()


def run(cache: Path) -> list[dict]:
    texts, dates = {}, {}
    for pdb_id, (code, _) in ENTRIES.items():
        cif = fetch(pdb_id, cache)
        texts[pdb_id], dates[pdb_id] = pdb_text(cif, code), release_date(cif)
    library = [pc.Reference(id=i, smiles=ENTRIES[i][1], structure=texts[i], release_date=dates[i]) for i in LIBRARY]
    rows = []
    for q in QUERIES:
        anchor = pc.find_anchor(ENTRIES[q][1], library)
        for gen in CUTOFFS:
            res = pc.check_pose(texts[q], ENTRIES[q][1], library, generator=gen, training_cutoffs=CUTOFFS, anchor=anchor)
            res["core_rmsd_A"] = round(res["core_rmsd_A"], 4) if isinstance(res["core_rmsd_A"], float) else res["core_rmsd_A"]
            rows.append({"query": q, **{k: res[k] for k in KEYS if k != "query"}})
    return rows


def compare(rows: list[dict], expected: list[dict]) -> list[str]:
    problems = []
    if len(rows) != len(expected):
        return [f"{len(rows)} rows, expected {len(expected)}"]
    for r, e in zip(rows, expected):
        for k in KEYS:
            a, b = r.get(k), e.get(k)
            if k in ("core_rmsd_A", "tanimoto") and isinstance(a, float) and isinstance(b, float):
                if not math.isclose(a, b, abs_tol=1e-3):
                    problems.append(f"{r['query']} {r['generator']} {k}: {a} vs expected {b}")
            elif a != b:
                problems.append(f"{r['query']} {r['generator']} {k}: {a} vs expected {b}")
    return problems


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--cache", type=Path, help="folder for the downloaded mmCIF files (default: a temporary folder)")
    ap.add_argument("--write-expected", action="store_true", help="write expected_output.json instead of comparing")
    a = ap.parse_args()
    cache = a.cache or Path(tempfile.mkdtemp())
    cache.mkdir(parents=True, exist_ok=True)
    rows = run(cache)
    for r in rows:
        print(f"{r['query']} vs {r['anchor']}: core {r['core_rmsd_A']} A over {r['core_atoms']} atoms -> {r['band']} "
              f"(tolerance: {r['tolerance']}); {r['generator']} cutoff {r['training_cutoff']}: {r['independence']}")
    exp_path = HERE / "expected_output.json"
    if a.write_expected:
        exp_path.write_text(json.dumps(rows, indent=1) + "\n")
        print(f"wrote {exp_path}")
        return 0
    problems = compare(rows, json.loads(exp_path.read_text()))
    print("matches expected_output.json" if not problems else "DIFFERS from expected_output.json:\n  " + "\n  ".join(problems))
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
