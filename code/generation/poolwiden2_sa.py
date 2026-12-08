"""Arm SA of PREREG-gen2-2026-10-26.md: shape-and-colour template alignment, Vina polish in the template's own protein.
Label-free (other-cluster tune crystals only). Runs in the conda-forge docking env.

  <dockmm-env>/bin/python -I scripts/poolwiden2_sa.py [QUERY ...]
Output data/poolwiden/sa_raw/<query>.json (up to 5 poses, ligand heavy atoms in SMILES order).
"""
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, rdShapeAlign
from vina import Vina

RDLogger.DisableLog("rdApp.*")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import poolwiden_dock as pd_  # noqa: E402

ROOT = pd_.ROOT
OUT = ROOT / "data/poolwiden"
N_CONF, KEEP_PER_TPL, MAX_PER_TPL, MAX_DRIFT, N_OUT = 50, 3, 2, 2.0, 5


def conformers(smiles: str):
    base = Chem.AddHs(Chem.MolFromSmiles(smiles))
    out = []
    for s in range(N_CONF):
        p = AllChem.ETKDGv3()
        p.randomSeed = s
        m = Chem.Mol(base)
        if AllChem.EmbedMolecule(m, p) == 0:
            out.append(m)
    return out


def run(q: str) -> dict:
    t = json.loads((OUT / "sa_targets" / f"{q}.json").read_text())
    res = {"query": q, "poses": [], "log": {"templates": len(t["templates"])}}
    if not t["templates"]:
        return res
    tpl = Chem.MolFromSmiles(t["smiles"])
    n_heavy = tpl.GetNumAtoms()
    confs = conformers(t["smiles"])
    res["log"]["conformers"] = len(confs)
    cand = []
    for tm in t["templates"]:
        tl = Chem.MolFromMolFile(str(ROOT / tm["lig_sdf"]))
        centre = tl.GetConformer().GetPositions().mean(0)
        scored = []
        for m in confs:
            probe = Chem.Mol(m)
            shape, colour = rdShapeAlign.AlignMol(tl, probe, useColors=True, opt_param=0.5)
            scored.append(((shape + colour) / 2, probe))
        scored.sort(key=lambda x: -x[0])
        kept = scored[:KEEP_PER_TPL]
        r_q = max(np.linalg.norm(p.GetConformer().GetPositions()[:n_heavy] - centre, axis=1).max() for _, p in kept)
        lig_pos = tl.GetConformer().GetPositions()
        size = np.minimum(np.maximum(lig_pos.max(0) - lig_pos.min(0) + pd_.MARGIN, 2 * r_q + pd_.MARGIN), pd_.CAP).tolist()
        v = Vina(sf_name="vina", verbosity=0, seed=0)
        v.set_receptor(str(pd_.receptor_pdbqt(ROOT / tm["receptor"])))
        v.compute_vina_maps(center=centre.tolist(), box_size=size)
        for score, probe in kept:
            start = probe.GetConformer().GetPositions()[:n_heavy]
            try:
                v.set_ligand_from_string(pd_.to_pdbqt(probe))
                v.optimize()
                e = float(v.score()[0])
                with tempfile.TemporaryDirectory() as d:
                    f = Path(d) / "pose.pdbqt"
                    v.write_pose(str(f), overwrite=True)
                    xyz = pd_.heavy_xyz(f.read_text(), tpl)[0]
            except Exception:  # noqa: BLE001 - a conformer Vina can't place is not a candidate
                continue
            drift = float(np.sqrt(((xyz - start) ** 2).sum(1).mean()))
            if drift <= MAX_DRIFT:
                cand.append({"score": float(score), "vina": e, "drift": round(drift, 3), "template": tm["name"],
                             "tanimoto": tm["tanimoto"], "receptor": tm["receptor"], "xyz": xyz.round(3).tolist()})
    cand.sort(key=lambda c: -c["score"])
    per, chosen = {}, []
    for c in cand:
        if per.get(c["template"], 0) < MAX_PER_TPL and len(chosen) < N_OUT:
            chosen.append(c)
            per[c["template"]] = per.get(c["template"], 0) + 1
    res["poses"] = chosen
    res["log"] |= {"candidates": len(cand), "kept": len(chosen)}
    return res


def main() -> None:
    want = set(sys.argv[1:])
    dst = OUT / "sa_raw"
    dst.mkdir(parents=True, exist_ok=True)
    for f in sorted((OUT / "sa_targets").glob("*.json")):
        q = f.stem
        if (want and q not in want) or (dst / f.name).exists():
            continue
        r = run(q)
        (dst / f.name).write_text(json.dumps(r))
        print(q, r["log"], f"best align {r['poses'][0]['score']:.2f}" if r["poses"] else "no pose", flush=True)


if __name__ == "__main__":
    main()
