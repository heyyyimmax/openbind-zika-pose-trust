"""Vina arms of PREREG-poolwiden-2026-10-25.md (+ Deviation 1). Runs in the conda-forge docking env, label-free.

  <dockmm-env>/bin/python -I scripts/poolwiden_dock.py td  [QUERY ...]
  <dockmm-env>/bin/python -I scripts/poolwiden_dock.py tdf [QUERY ...]

TD: 30 tethered ETKDG conformers (core fixed on the anchor's crystal core) -> Vina local optimisation in the anchor's
crystal protein -> keep core deviation <= 1.0 Å -> 5 lowest Vina energies. TDf: free Vina docking, same receptor and
box rule, exhaustiveness 16, 5 poses. Output data/poolwiden/<arm>_raw/<query>.json, ligand heavy atoms in SMILES order.
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from meeko import MoleculePreparation, PDBQTMolecule, PDBQTWriterLegacy, RDKitMolCreate
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem
from rdkit.Geometry import Point3D
from vina import Vina

RDLogger.DisableLog("rdApp.*")
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/poolwiden"
OBABEL = Path(sys.executable).parent / "obabel"
N_CONF, CORE_TOL, MARGIN, CAP, EXH = 30, 1.0, 8.0, 34.0, 16


def kabsch(p: np.ndarray, q: np.ndarray):
    """Rotation r and translation t minimising |(q @ r + t) - p| (same convention as pose_features.kabsch)."""
    pc, qc = p.mean(0), q.mean(0)
    u, _, vt = np.linalg.svd((q - qc).T @ (p - pc))
    s = np.diag([1, 1, np.sign(np.linalg.det(u @ vt))])
    r = u @ s @ vt
    return r, pc - qc @ r


def receptor_pdbqt(pdb: Path) -> Path:
    out = OUT / "receptors" / f"{pdb.stem}.pdbqt"
    if not out.exists():
        subprocess.run([str(OBABEL), str(pdb), "-xr", "-h", "-O", str(out)], check=True, capture_output=True)
    return out


def to_pdbqt(molh: Chem.Mol) -> str:
    setup = MoleculePreparation().prepare(molh)[0]
    s, ok, err = PDBQTWriterLegacy.write_string(setup)
    assert ok, err
    return s


def heavy_xyz(pdbqt: str, tpl: Chem.Mol) -> list[np.ndarray]:
    """Every pose in a Vina PDBQT string as heavy-atom coordinates in SMILES order."""
    out = []
    for m in RDKitMolCreate.from_pdbqt_mol(PDBQTMolecule(pdbqt, skip_typing=True)):
        h = Chem.RemoveHs(m)  # keeps every pose as a conformer
        match = h.GetSubstructMatch(tpl)
        assert len(match) == tpl.GetNumAtoms(), "pose does not match the SMILES graph"
        out += [c.GetPositions()[list(match)] for c in h.GetConformers()]
    return out


def box(t: dict, r_q: float) -> tuple[list[float], list[float]]:
    lig = np.array(t["anchor_lig_xyz"])
    c = lig.mean(0)
    size = np.minimum(np.maximum(lig.max(0) - lig.min(0) + MARGIN, 2 * r_q + MARGIN), CAP)
    return c.tolist(), size.tolist()


def tethered(t: dict, tpl: Chem.Mol) -> list[Chem.Mol]:
    qmh = Chem.AddHs(tpl)
    core = np.array(t["core_xyz"])
    cmap = {qi: Point3D(*core[k]) for k, qi in enumerate(t["core_idx"])}
    confs = []
    for s in range(N_CONF):
        p = AllChem.ETKDGv3()
        p.randomSeed, p.useRandomCoords = s, True
        p.SetCoordMap(cmap)
        m = Chem.Mol(qmh)
        if AllChem.EmbedMolecule(m, p) != 0:
            continue
        xyz = m.GetConformer().GetPositions()
        r, tr = kabsch(core, xyz[t["core_idx"]])
        conf = m.GetConformer()
        for i, v in enumerate(xyz @ r + tr):
            conf.SetAtomPosition(i, v.tolist())
        confs.append(m)
    return confs


def run(arm: str, t: dict) -> dict:
    tpl = Chem.MolFromSmiles(t["smiles"])
    rec = receptor_pdbqt(ROOT / t["receptor"])
    c0 = np.array(t["anchor_lig_xyz"]).mean(0)
    core = np.array(t["core_xyz"])
    res = {"query": t["query"], "anchor": t["anchor"], "arm": arm, "poses": [], "log": {}}
    if arm == "td":
        confs = tethered(t, tpl)
        heavy = [c.GetConformer().GetPositions()[[a.GetIdx() for a in c.GetAtoms() if a.GetAtomicNum() > 1]] for c in confs]
        r_q = max(np.linalg.norm(h - c0, axis=1).max() for h in heavy) if heavy else 10.0
        center, size = box(t, r_q)
        v = Vina(sf_name="vina", verbosity=0, seed=0)
        v.set_receptor(str(rec))
        v.compute_vina_maps(center=center, box_size=size)
        kept, n_fail = [], 0
        for m in confs:
            try:
                v.set_ligand_from_string(to_pdbqt(m))
                v.optimize()
                e = float(v.score()[0])
                with tempfile.TemporaryDirectory() as d:
                    f = Path(d) / "pose.pdbqt"
                    v.write_pose(str(f), overwrite=True)
                    xyz = heavy_xyz(f.read_text(), tpl)[0]
            except Exception:  # noqa: BLE001 - a conformer Vina can't place is just not kept
                n_fail += 1
                continue
            dev = float(np.sqrt(((xyz[t["core_idx"]] - core) ** 2).sum(1).mean()))
            if dev <= CORE_TOL:
                kept.append({"vina": e, "core_dev": round(dev, 3), "xyz": xyz.round(3).tolist()})
        kept.sort(key=lambda p: p["vina"])
        res["poses"] = kept[:5]
        res["log"] = {"conformers": len(confs), "vina_fail": n_fail, "kept": len(kept), "box": size}
    else:
        m = Chem.AddHs(tpl)
        assert AllChem.EmbedMolecule(m, randomSeed=0) == 0
        h = m.GetConformer().GetPositions()[[a.GetIdx() for a in m.GetAtoms() if a.GetAtomicNum() > 1]]
        center, size = box(t, float(np.linalg.norm(h - h.mean(0), axis=1).max()))
        v = Vina(sf_name="vina", verbosity=0, seed=0)
        v.set_receptor(str(rec))
        v.compute_vina_maps(center=center, box_size=size)
        v.set_ligand_from_string(to_pdbqt(m))
        v.dock(exhaustiveness=EXH, n_poses=5)
        energies = v.energies(n_poses=5)[:, 0]
        poses = heavy_xyz(v.poses(n_poses=5), tpl)
        for e, xyz in zip(energies, poses):
            dev = float(np.sqrt(((xyz[t["core_idx"]] - core) ** 2).sum(1).mean()))
            res["poses"].append({"vina": float(e), "core_dev": round(dev, 3), "xyz": xyz.round(3).tolist()})
        res["log"] = {"box": size}
    return res


def main() -> None:
    arm = sys.argv[1]
    assert arm in ("td", "tdf")
    want = set(sys.argv[2:])
    dst = OUT / f"{arm}_raw"
    dst.mkdir(parents=True, exist_ok=True)
    for f in sorted((OUT / "targets").glob("*.json")):
        t = json.loads(f.read_text())
        if (want and t["query"] not in want) or (dst / f.name).exists():
            continue
        r = run(arm, t)
        (dst / f.name).write_text(json.dumps(r))
        best = r["poses"][0]["vina"] if r["poses"] else float("nan")
        print(t["query"], arm, r["log"], f"poses {len(r['poses'])} best {best:.2f}", flush=True)


if __name__ == "__main__":
    main()
