"""Shared setup for the ladder-lane build. Label-free.

Reuses, unchanged, the project code (scripts/analogue.py, scripts/library_v2_k.py, scripts/pose_features.py, scripts/select_boltz_samples.py,
scripts/zip_assemble.py) and, copied verbatim with their source named, the stereo-census functions of
stereo_conc.py (as reused in audit_t_poses.py).

Only label-free inputs are read: our own predicted pose files, the challenge SMILES, public earlier crystals (dev set and the 44 converted references),
k_tables_v2.csv with an explicit column list (no outcome column), explore-data.json keys 'rows' (id, cell) and 'swapped' only, the crystal-guided audit with
an explicit column list, the OpenDDE per-sample table, the frozen gen4 files. No sealed label file is opened; OPENBIND_OPEN_HOLDOUT is not set.
Run scripts with:  .venv/bin/python -I data/forecast/ladder-lane-2026-11-25/code/<script>.py
"""
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFMCS, rdFingerprintGenerator

RDLogger.DisableLog("rdApp.*")
ROOT = Path(os.environ.get("OPENBIND_ROOT", ".")).resolve()
OUT = ROOT / "data/forecast/ladder-lane-2026-11-25"
CODE = OUT / "code"
# One compound id is kept out of the code until the challenge closes: it is checked against a private data file
# when that file is present and derived from the tables otherwise.
LADDER_PRIVATE = Path(os.environ.get("LADDER_LANE_PRIVATE", str(CODE / "private-data" / "ladder_lane_private.json")))
sys.path.insert(0, str(ROOT / "scripts"))
assert "OPENBIND_OPEN_HOLDOUT" not in os.environ
import analogue as an  # noqa: E402
import library_v2_k as K  # noqa: E402
import pose_features as pf  # noqa: E402
import select_boltz_samples as sbs  # noqa: E402

AGREE, DISAGREE = an.AGREE, an.DISAGREE
assert (AGREE, DISAGREE) == (1.5, 2.0)
FP = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)  # same as scripts/gentest_anchors.py and the audit
RMSD = sbs.RMSD_COLUMNS
XZ = ROOT / "submissions/2026-11-07_boltz2-protenix-veto-ftfrag.zip"
XRECEIPT = ROOT / "submissions/2026-11-07_boltz2-protenix-veto-ftfrag.zip.receipt.json"
XPICKS = ROOT / "submissions/2026-11-07_boltz2-protenix-veto-ftfrag.zip.picks.csv"
RACEMATE_ANCHORS = {"7H1N_U4C"}  # the racemate library entry
G4 = ROOT / "data/gen4/blind"
RUN4 = {"R2:b42": "interim_potentials_modal", "R2:px": "protenix_blind", "TD:td": "gen4_blind_td", "SA:sa": "gen4_blind_sa"}
OPENDDE_RUN = "newgen_opendde_blind_flat"
POCKET_A = 5.0


def sha_file(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def sha_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


# stereo census (verbatim from stereo_conc.py / audit_t_poses.py)
def parity(p):
    p = list(p)
    n = len(p)
    seen = [False] * n
    par = 0
    for i in range(n):
        if not seen[i]:
            j, c = i, 0
            while not seen[j]:
                seen[j] = True
                j = p[j]
                c += 1
            par ^= (c - 1) & 1
    return par


def compare(m1, m2, map12):
    res = []
    for a in m1.GetAtoms():
        t1 = a.GetChiralTag()
        if t1 == Chem.ChiralType.CHI_UNSPECIFIED or a.GetIdx() not in map12:
            continue
        b = m2.GetAtomWithIdx(map12[a.GetIdx()])
        t2 = b.GetChiralTag()
        if t2 == Chem.ChiralType.CHI_UNSPECIFIED:
            res.append((a.GetIdx(), "anchor_unspecified"))
            continue
        n1 = [bd.GetOtherAtomIdx(a.GetIdx()) for bd in a.GetBonds()]
        n2 = [bd.GetOtherAtomIdx(b.GetIdx()) for bd in b.GetBonds()]
        if len(n1) != len(n2):
            res.append((a.GetIdx(), "degree_differs"))
            continue
        un1 = [x for x in n1 if x not in map12 or map12[x] not in n2]
        un2 = [x for x in n2 if x not in [map12.get(y) for y in n1]]
        if len(un1) > 1 or len(un2) > 1 or len(un1) != len(un2):
            res.append((a.GetIdx(), "ambiguous"))
            continue
        m = {}
        for x in n1:
            m[x] = un2[0] if x in un1 else map12[x]
        perm = [n2.index(m[x]) for x in n1]
        par = parity(perm)
        same_tag = t1 == t2
        concordant = (same_tag and par == 0) or ((not same_tag) and par == 1)
        res.append((a.GetIdx(), "concordant" if concordant else "inverted"))
    return res


def stereo_status(qsmi, dsmi):
    m1, m2 = Chem.MolFromSmiles(qsmi), Chem.MolFromSmiles(dsmi)
    if m1 is None or m2 is None:
        return "parse_fail", 0
    nst = sum(1 for a in m1.GetAtoms() if a.GetChiralTag() != Chem.ChiralType.CHI_UNSPECIFIED)
    if nst == 0:
        return "no_stereo_in_item", 0
    r = rdFMCS.FindMCS([m1, m2], timeout=5, ringMatchesRingOnly=True, completeRingsOnly=False,
                       atomCompare=rdFMCS.AtomCompare.CompareElements, bondCompare=rdFMCS.BondCompare.CompareOrder)
    q = Chem.MolFromSmarts(r.smartsString)
    h1, h2 = m1.GetSubstructMatch(q), m2.GetSubstructMatch(q)
    if not h1 or not h2:
        return "mcs_fail", nst
    map12 = {h1[i]: h2[i] for i in range(len(h1))}
    res = compare(m1, m2, map12)
    if not res:
        return "stereocentre_outside_core", nst
    kinds = {kk for _, kk in res}
    st = "inverted" if "inverted" in kinds else ("concordant" if "concordant" in kinds else "/".join(sorted(kinds)))
    return st, nst


def load_groups():
    """Universe U (57): the 56 CONTRADICT ids of explore-data.json plus the L211-only flagged id; group labels as in the agreement check."""
    ex = json.loads((ROOT / "trustcard/card-v3-lab/explore-data.json").read_text())
    flagged = [r["id"] for r in ex["rows"] if r["cell"] == "CONTRADICT"]
    swapped = list(ex["swapped"])
    del ex
    assert len(flagged) == 56 and len(swapped) == 18 and set(swapped) <= set(flagged)
    kt_all = pd.read_csv(ROOT / "data/library_v2/k_tables_v2.csv",
                         usecols=["lib", "id", "anchor", "sim", "x_core", "y_core", "y_valid", "d_y_x", "ref_status", "x_band", "y_band", "k_card", "status"])
    kt = kt_all[kt_all.lib == "L211"].set_index("id")
    aud = pd.read_csv(ROOT / "data/forecast/crystal-guided-2026-11-25/audit_all400_label_free.csv",
                      usecols=["id", "x_class", "lead_like", "x_forecast_p", "x_source", "donor", "donor_tan_exact", "d_t_x", "d_t_y", "t_arm_picks", "t_sample",
                               "t_core_dev", "pb_pass_posedir", "stereo"]).set_index("id")
    univ = sorted(i for i in kt.index if kt.x_band[i] == "disagree" and aud.x_class[i] == "C" and bool(aud.lead_like[i]))
    extra = set(univ) - set(flagged)
    assert set(flagged) <= set(univ) and len(univ) == 57 and len(extra) == 1
    (l211_only,) = extra
    if LADDER_PRIVATE.is_file():
        assert l211_only == json.loads(LADDER_PRIVATE.read_text())["l211_only_flagged"], "L211-only flagged item differs from the private data file"
    rest = [i for i in flagged if i not in swapped]
    fifteen = [i for i in rest if kt.status[i] == "alt_only"]
    twenty1 = [i for i in rest if kt.ref_status[i] == "neither" and i not in fifteen]
    two = [i for i in rest if kt.ref_status[i] == "no_anchor"]
    assert (len(fifteen), len(twenty1), len(two)) == (15, 21, 2)
    grp = {}
    for i in swapped:
        grp[i] = "a_swap18"
    for i in twenty1:
        grp[i] = "b_both_disagree21"
    for i in fifteen:
        grp[i] = "c_ob0_agree_other15"
    for i in two:
        grp[i] = "d_two_no_card_anchor"
    grp[l211_only] = "e_L211_only_flagged"
    return univ, flagged, swapped, grp, kt, aud


# library and anchors (project code, unchanged)
def load_anchors(ids):
    meta = pd.read_csv(K.BLIND).set_index("Molecule_Name")
    dev, new = K.load_library()
    refs = K.build_refs(dev, [], "dev")
    refs.update(K.build_refs(new, [], "new"))
    bk = {n: Chem.inchi.MolToInchiKey(Chem.MolFromSmiles(s))[:14] for n, s in meta.SMILES.items()}
    excluded = set()
    for name, ent in new.items():
        key = Chem.inchi.MolToInchiKey(K.smiles_mol(ent[0]))[:14]
        for n, k in bk.items():
            if k == key:
                excluded.add((n, name))
    L211 = list(dev) + list(new)
    for k_, v in json.loads((ROOT / "data/library_v2/mcs_cache_v2.json").read_text()).items():
        q, a = k_.split("|")
        K.MCS_CACHE[(q, a)] = (v[0], v[1], v[2])
    anchors = {i: K.anchor_for(i, meta.SMILES[i], L211, refs, excluded) for i in ids}
    lib_smiles = {n: ent[0] for n, ent in list(dev.items()) + list(new.items())}
    return meta.SMILES, anchors, dev, new, lib_smiles, excluded


def core_of(anchor: dict, run: str, name: str, k: int):
    """Same steps as library_v2_k.pose_core, but returns (core, #pocket residues, note) instead of swallowing errors."""
    try:
        pdb = an.sample_pdb(run, name, k)
        r, t, nres = an.pocket_transform(anchor, pdb.read_text().splitlines(True))
        sdf = ROOT / "predictions" / run / "_posebusters" / f"{name}_model_{k}_lig.sdf"
        lig = Chem.MolFromMolFile(str(sdf))
        if lig is None:
            return float("nan"), nres, "ligand sdf unreadable"
        return an.core_rmsd(lig, lig.GetConformer().GetPositions() @ r + t, anchor), nres, ""
    except Exception as exc:  # noqa: BLE001
        return float("nan"), 0, f"ERROR {type(exc).__name__}: {exc}"


def sample_obj(run: str, name: str, k: int):
    d = ROOT / "predictions" / run / "_posebusters"
    return pf.Sample(d / f"{name}_model_{k}_lig.sdf", d / f"{name}_model_{k}_prot.pdb")


def dist(a, b) -> float:
    try:
        return float(pf.pair_rmsd(a, b))
    except Exception:  # noqa: BLE001
        return float("nan")


def band(c: float) -> str:
    return "none" if c != c else ("agrees" if c <= AGREE else ("between" if c <= DISAGREE else "differs"))


# X (the frozen submission zip)
def load_x():
    receipt = json.loads(XRECEIPT.read_text())
    assert sha_file(XZ) == receipt["zip_sha256"], "X zip SHA differs from its receipt"
    import zipfile
    with zipfile.ZipFile(XZ) as z:
        names = z.namelist()
        assert len(names) == 400 and len(set(names)) == 400
        members = {n[:-4]: z.read(n) for n in names}
    picks = pd.read_csv(XPICKS).set_index("Molecule_Name")
    bad = [m for m in picks.index if sha_bytes(members[m]) != picks.pdb_sha256[m]]
    assert not bad, f"X members differ from picks.csv sha: {bad[:3]}"
    return receipt["zip_sha256"], members, picks


def xyz_of(l: str) -> np.ndarray:
    return np.array([float(l[30:38]), float(l[38:46]), float(l[46:54])])


def lig_lines(lines):
    return [l for l in lines if l.startswith("HETATM") and l[17:20] == "LIG"]


def ca_b(lines):
    return {int(l[22:26]): (l[17:20], xyz_of(l)) for l in lines if l.startswith("ATOM") and l[21] == "B" and l[12:16].strip() == "CA"}


def transplant(x_text: str, gen_lines: list):
    """Ligand-only transplant as in step3_transplant_pb.py (same maths): pocket = chain-B residues of X within 5 A of X's own
    ligand; Kabsch on the C-alpha atoms of the donor-frame pose onto X's; the pose ligand is moved rigidly and written in place of X's ligand lines."""
    xl = x_text.splitlines(True)
    xprot = [l for l in xl if l.startswith("ATOM") and l[76:78].strip() != "H"]
    xlig = lig_lines(xl)
    lx = np.array([xyz_of(l) for l in xlig if l[76:78].strip() != "H"])
    px = np.array([xyz_of(l) for l in xprot])
    near = np.sqrt(((px[:, None] - lx[None]) ** 2).sum(2)).min(1) < POCKET_A
    pocket_b = sorted({int(l[22:26]) for l, n_ in zip(xprot, near) if n_ and l[21] == "B"})
    cx, cg = ca_b(xl), ca_b(gen_lines)
    keys = [k for k in pocket_b if k in cx and k in cg and cx[k][0] == cg[k][0]]
    P, Q = np.array([cx[k][1] for k in keys]), np.array([cg[k][1] for k in keys])
    R, t = an.kabsch(P, Q)
    fit = float(np.sqrt((((Q @ R + t) - P) ** 2).sum(1).mean()))
    gligl = lig_lines(gen_lines)
    assert len(gligl) > 0 and all(l[21] == "C" for l in gligl)
    old_xyz = np.array([xyz_of(l) for l in gligl])
    new_xyz = old_xyz @ R + t
    serial0 = int(xlig[0][6:11])
    new_lig = [f"{l[:6]}{serial0 + j:5d}{l[11:30]}{x:8.3f}{y:8.3f}{z:8.3f}{l[54:]}" for j, (l, (x, y, z)) in enumerate(zip(gligl, new_xyz))]
    first = next(j for j, l in enumerate(xl) if l.startswith("HETATM") and l[17:20] == "LIG")
    out_lines = [l for l in xl if not (l.startswith("HETATM") and l[17:20] == "LIG")]
    n_before = sum(1 for l in xl[:first] if not (l.startswith("HETATM") and l[17:20] == "LIG"))
    out_lines = out_lines[:n_before] + new_lig + out_lines[n_before:]
    # CONECT: X's records name X's ligand atom order; the moved ligand keeps the donor-frame pose file's atom order, so the ligand bonds are rebuilt from that file's own
    # CONECT records (serials remapped to X's ligand serial range) and written in X's format. (For 6 items whose X pick is a Protenix file the two orders differ.)
    g_serial = {int(l[6:11]): j for j, l in enumerate(gligl)}
    g_bonds = []
    for l in gen_lines:
        if l.startswith("CONECT"):
            ser = [int(l[6:11])] + [int(l[k:k + 5]) for k in (11, 16, 21, 26) if l[k:k + 5].strip()]
            g_bonds += [(g_serial[ser[0]], g_serial[b]) for b in ser[1:] if ser[0] in g_serial and b in g_serial]
    x_serial = {int(l[6:11]): j for j, l in enumerate(xlig)}
    x_bonds = []
    for l in xl:
        if l.startswith("CONECT"):
            ser = [int(l[6:11])] + [int(l[k:k + 5]) for k in (11, 16, 21, 26) if l[k:k + 5].strip()]
            x_bonds += [(x_serial[ser[0]], x_serial[b]) for b in ser[1:] if ser[0] in x_serial and b in x_serial]
    conect_regenerated = {tuple(sorted(b)) for b in g_bonds} != {tuple(sorted(b)) for b in x_bonds}
    new_conect = [f"CONECT{serial0 + a:5d}{serial0 + b:5d}".ljust(80) + "\n" for a, b in g_bonds]
    ci = [j for j, l in enumerate(out_lines) if l.startswith("CONECT")]
    if ci:
        at = ci[0]
        out_lines = [l for l in out_lines if not l.startswith("CONECT")]
        out_lines = out_lines[:at] + new_conect + out_lines[at:]
    else:
        end = next(j for j, l in enumerate(out_lines) if l.startswith("END"))
        out_lines = out_lines[:end] + new_conect + out_lines[end:]
    assert [l for l in out_lines if not l.startswith(("HETATM", "CONECT"))] == [l for l in xl if not l.startswith(("HETATM", "CONECT"))]
    d0 = np.linalg.norm(old_xyz[:, None] - old_xyz[None], axis=2)
    back = np.array([xyz_of(l) for l in lig_lines(out_lines)])
    d1 = np.linalg.norm(back[:, None] - back[None], axis=2)
    bl = [float(np.linalg.norm(back[a] - back[b])) for a, b in g_bonds]
    info = {"pocket_res_X": len(pocket_b), "pocket_res_used": len(keys), "pocket_CA_fit_A": round(fit, 3),
            "max_internal_distance_change_A": round(float(np.abs(d0 - d1).max()), 4), "n_conect_bonds": len(g_bonds), "conect_regenerated_vs_X": bool(conect_regenerated),
            "conect_bond_len_min_A": round(min(bl), 3), "conect_bond_len_max_A": round(max(bl), 3)}
    return "".join(out_lines), info


def run_pb(pdb_text: str, name: str, smiles: str, workdir: Path, b22, b18):
    """PB22 (redock, SMILES reference, RMSD columns ignored) and PB18 (dock) on a staged member; project helpers unchanged."""
    workdir.mkdir(parents=True, exist_ok=True)
    pdb = workdir / f"{name}.pdb"
    pdb.write_text(pdb_text)
    lig, prot = sbs.ligand_and_protein(pdb, smiles, workdir)
    ref = sbs.reference(smiles, workdir, name)
    r22, r18 = b22.bust([lig], ref, prot).iloc[0], b18.bust([lig], None, prot).iloc[0]
    c22 = {c: bool(v) for c, v in r22.items() if c not in RMSD}
    c18 = {c: bool(v) for c, v in r18.items()}
    return c22, c18, lig, prot
