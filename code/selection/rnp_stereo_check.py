"""SMILES stereo check for the RnP structure samples (PREREG-trustmodel-2026-10-20.md, deviation 1).

For every sample in data/trust/rnp_struct_samples.csv with graph_ok, the ligand is rebuilt as in
rnp_structure_features.py (connectivity from coordinates, bond orders from the SMILES template) and its stereo is
compared with the SMILES the way PoseBusters does (standardised InChI layers /t, /m, /b), restricted to the stereo
the SMILES specifies. Mirrors the organisers' 22-check PoseBusters (tetrahedral chirality and double-bond stereo vs
the SMILES). Unspecified centres in the SMILES are not checked.

Writes data/trust/rnp_stereo.csv (id_generator, id_system, id_seed, id_sample, stereo_ok, n_stereo_specified).
Usage (from openbind-zika/):  .venv/bin/python -I scripts/rnp_stereo_check.py [--workers 8]
"""
import argparse
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
from posebusters.tools.inchi import split_inchi, standardize_and_get_inchi
from rdkit import Chem, RDLogger

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rnp_structure_features import STRUCT, Pose  # noqa: E402
from trust_common import RNP, TRUST  # noqa: E402

RDLogger.DisableLog("rdApp.*")


def stereo_layers(inchi: str) -> tuple[dict, dict]:
    """Absolute tetrahedral signs {centre: '+'/'-'} (after the /m inversion flag) and double-bond signs from an InChI."""
    lay = split_inchi(inchi)
    t = {}
    if "/t" in lay:
        flip = lay.get("/m", "0") == "1"
        for e in lay["/t"].split(","):
            num, sign = e[:-1], e[-1]
            if sign in "+-":
                t[num] = ({"+": "-", "-": "+"}[sign] if flip else sign)
    b = {}
    if "/b" in lay:
        for e in lay["/b"].split(","):
            b[e[:-1]] = e[-1]
    return t, b


def check(system: str, smiles: str, samples: list[tuple]) -> list[dict]:
    """Stereo vs the SMILES, as PoseBusters compares it (standardised InChI, options "w"), but restricted to the
    centres and double bonds the SMILES specifies: an InChI of the template carries only those; the pose's InChI is
    perceived from 3D. Phosphate P and similar are ignored exactly as InChI ignores them."""
    template = Chem.MolFromSmiles(smiles)
    t_t, t_b = stereo_layers(standardize_and_get_inchi(Chem.Mol(template), options="w"))
    out = []
    for gen, seed, k in samples:
        row = {"id_generator": gen, "id_system": system, "id_seed": seed, "id_sample": k,
               "n_stereo_specified": len(t_t) + len(t_b)}
        try:
            p = Pose(STRUCT / gen / system / f"seed-{seed}_sample-{k}.cif", template)
            if p.lig_sdf is None:
                row["stereo_ok"] = False
            elif not t_t and not t_b:
                row["stereo_ok"] = True
            else:
                m = Chem.Mol(p.lig_sdf)
                Chem.AssignStereochemistryFrom3D(m)
                p_t, p_b = stereo_layers(standardize_and_get_inchi(m, options="w"))
                row["stereo_ok"] = all(p_t.get(c) == v for c, v in t_t.items()) and all(p_b.get(c) == v for c, v in t_b.items())
        except Exception as e:
            row["stereo_ok"] = False
            row["error"] = f"{type(e).__name__}: {e}"[:120]
        out.append(row)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    s = pd.read_csv(TRUST / "rnp_struct_samples.csv")
    ann = pd.read_csv(RNP / "annotations.csv", low_memory=False)
    smi = ann[ann.ligand_is_proper == True].drop_duplicates("system_id").set_index("system_id").ligand_smiles  # noqa: E712
    systems = sorted(s.id_system.unique())[: a.limit or None]
    jobs = {k: list(g[["id_generator", "id_seed", "id_sample"]].itertuples(index=False, name=None)) for k, g in s.groupby("id_system")}
    rows = []
    with ProcessPoolExecutor(a.workers) as ex:
        for f in as_completed([ex.submit(check, sys_, smi[sys_], jobs[sys_]) for sys_ in systems]):
            rows += f.result()
    d = pd.DataFrame(rows)
    d.to_csv(TRUST / ("rnp_stereo.csv" if not a.limit else f"rnp_stereo_limit{a.limit}.csv"), index=False)
    spec = d[d.n_stereo_specified > 0]
    print(f"{len(d)} samples; {len(spec)} with specified stereo; stereo_ok among those by generator:")
    print(spec.groupby("id_generator").stereo_ok.mean().round(3).to_string())


if __name__ == "__main__":
    main()
