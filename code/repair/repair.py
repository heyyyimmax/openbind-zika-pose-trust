"""Pose repair, the ONE file the L4 proposer edits (PREREG-repairloop-2026-10-20.md). Version: v0 (baseline).

repair(lig, protein_xyz, protein_vdw, smiles) -> RDKit Mol (heavy atoms, SMILES-template atom order, one conformer)
or None. Inputs are the predicted ligand (heavy atoms, bond orders, 3D), the predicted protein heavy-atom
coordinates near the ligand, their vdW radii, and the SMILES. It must not read any file or use any reference.

v0:
  1. Stereo: atoms whose 3D chirality disagrees with the SMILES are re-embedded (ETKDG, coordinate map = every other
     atom's predicted position), then the result is aligned back onto the predicted pose.
  2. Relax: ligand-only minimisation of MMFF94 + clash penalty against fixed protein atoms
     (d < 0.75 * (vdW_i + vdW_j) + MARGIN, quadratic) + harmonic restraint to the start positions.
"""
import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem, rdMolAlign
from rdkit.Chem import rdForceFieldHelpers as ffh
from scipy.optimize import minimize

MARGIN = 0.15        # A, on top of PoseBusters' 0.75 x vdW sum
K_CLASH = 50.0       # kcal/mol/A^2
K_RESTRAINT = 2.0    # kcal/mol/A^2, on heavy atoms
MAX_ITER = 300


def _template_order(lig: Chem.Mol, template: Chem.Mol):
    match = lig.GetSubstructMatch(template)
    if not match:
        return None
    pos = lig.GetConformer().GetPositions()
    return np.array([pos[match[i]] for i in range(template.GetNumAtoms())])


def _wrong_centres(xyz: np.ndarray, template: Chem.Mol) -> list[int]:
    m = Chem.Mol(template)
    conf = Chem.Conformer(m.GetNumAtoms())
    for i, p in enumerate(xyz):
        conf.SetAtomPosition(i, p.tolist())
    m.RemoveAllConformers()
    m.AddConformer(conf, assignId=True)
    want = {i: c for i, c in Chem.FindMolChiralCenters(template, includeUnassigned=False, useLegacyImplementation=False)}
    Chem.AssignStereochemistryFrom3D(m)
    have = {i: c for i, c in Chem.FindMolChiralCenters(m, includeUnassigned=True, useLegacyImplementation=False)}
    return [i for i, c in want.items() if have.get(i) != c]


def _fix_stereo(xyz: np.ndarray, template: Chem.Mol, wrong: list[int]) -> np.ndarray | None:
    th = Chem.AddHs(template)
    free = set(wrong)
    for i in wrong:
        free |= {n.GetIdx() for n in template.GetAtomWithIdx(i).GetNeighbors()}
    cmap = {i: Chem.rdGeometry.Point3D(*xyz[i]) for i in range(template.GetNumAtoms()) if i not in free}
    params = AllChem.ETKDGv3()
    params.randomSeed = 0
    params.SetCoordMap(cmap)
    params.enforceChirality = True
    if AllChem.EmbedMolecule(th, params) != 0:
        return None
    heavy = Chem.RemoveHs(th)
    ref = Chem.Mol(template)
    conf = Chem.Conformer(ref.GetNumAtoms())
    for i, p in enumerate(xyz):
        conf.SetAtomPosition(i, p.tolist())
    ref.RemoveAllConformers()
    ref.AddConformer(conf)
    keep = [i for i in range(template.GetNumAtoms()) if i not in free]
    rdMolAlign.AlignMol(heavy, ref, atomMap=[(i, i) for i in keep])
    return heavy.GetConformer().GetPositions()


def _relax(xyz: np.ndarray, template: Chem.Mol, pxyz: np.ndarray, pvdw: np.ndarray) -> np.ndarray | None:
    m = Chem.Mol(template)
    conf = Chem.Conformer(m.GetNumAtoms())
    for i, p in enumerate(xyz):
        conf.SetAtomPosition(i, p.tolist())
    m.RemoveAllConformers()
    m.AddConformer(conf)
    mh = Chem.AddHs(m, addCoords=True)
    props = ffh.MMFFGetMoleculeProperties(mh)
    if props is None:
        return None
    ff = ffh.MMFFGetMoleculeForceField(mh, props)
    n_heavy = m.GetNumAtoms()
    lvdw = np.array([Chem.GetPeriodicTable().GetRvdw(a.GetAtomicNum()) for a in m.GetAtoms()])
    x0 = mh.GetConformer().GetPositions()
    start = x0[:n_heavy].copy()
    near = np.sqrt(((pxyz[:, None] - start[None]) ** 2).sum(2)).min(1) < 10.0
    P, PV = pxyz[near], pvdw[near]
    thresh = 0.75 * (lvdw[:, None] + PV[None, :]) + MARGIN

    def f(flat):
        x = flat.reshape(-1, 3)
        e = ff.CalcEnergy(flat.tolist())
        g = np.array(ff.CalcGrad(flat.tolist())).reshape(-1, 3)
        h = x[:n_heavy]
        diff = h[:, None, :] - P[None, :, :]
        d = np.sqrt((diff ** 2).sum(2)) + 1e-9
        v = np.clip(thresh - d, 0, None)
        e += K_CLASH * (v ** 2).sum()
        g[:n_heavy] += (-2 * K_CLASH * v / d)[:, :, None].__mul__(diff).sum(1)
        r = h - start
        e += K_RESTRAINT * (r ** 2).sum()
        g[:n_heavy] += 2 * K_RESTRAINT * r
        return e, g.ravel()

    res = minimize(f, x0.ravel(), jac=True, method="L-BFGS-B", options={"maxiter": MAX_ITER})
    return res.x.reshape(-1, 3)[:n_heavy]


def repair(lig: Chem.Mol, protein_xyz: np.ndarray, protein_vdw: np.ndarray, smiles: str) -> Chem.Mol | None:
    template = Chem.MolFromSmiles(smiles)
    if template is None:
        return None
    xyz = _template_order(lig, template)
    if xyz is None:
        return None
    wrong = _wrong_centres(xyz, template)
    if wrong:
        fixed = _fix_stereo(xyz, template, wrong)
        if fixed is None:
            return None
        xyz = fixed
    xyz = _relax(xyz, template, protein_xyz, protein_vdw)
    if xyz is None:
        return None
    out = Chem.Mol(template)
    conf = Chem.Conformer(out.GetNumAtoms())
    for i, p in enumerate(xyz):
        conf.SetAtomPosition(i, p.tolist())
    out.RemoveAllConformers()
    out.AddConformer(conf, assignId=True)
    Chem.AssignStereochemistryFrom3D(out)
    return out
