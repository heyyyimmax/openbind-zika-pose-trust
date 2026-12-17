# SPDX-License-Identifier: Apache-2.0
"""Precedent check: compare a predicted ligand pose with the nearest related crystal. It needs no labels.

For one predicted protein-ligand complex, the check does four things:
  1. It finds, in a library of reference crystals you supply, the anchor: the crystal whose ligand shares a common core
     with the query compound and is the most similar by fingerprint.
  2. It superposes the predicted pocket onto the anchor crystal's pocket (C-alpha atoms of the residues near the
     anchor's ligand, matched by sequence alignment or by a fixed numbering offset).
  3. It measures the RMSD of the shared core between the predicted ligand and the anchor's ligand.
  4. It reports that distance as a band (agree / between / disagree) and as a second, tolerance-based reading
     (inside / borderline / outside). If the anchor entry was released before the generator's training cutoff, it flags
     the result as not independent.

The check is intended to show how a predicted pose sits against its nearest precedent. It does not say whether the pose
is right: a pose can agree with a related crystal and still be wrong, and a novel binding mode will disagree.

Anchor rule (every value is an argument of find_anchor):
  - Morgan fingerprints, radius 2, 2048 bits; references are tried in descending Tanimoto similarity to the query.
  - The first reference is the anchor if its maximum common substructure with the query (ring atoms match ring atoms
    only, complete rings only, 5 s timeout) has at least 7 heavy atoms and at least half of the query's heavy atoms.
  - A reference that cannot be read (no ligand, a ligand graph that differs from its SMILES, no protein near the ligand)
    is skipped and reported.
  - Optional per query: drop references of the same group (for leave-group-out use) or released on or after a date.
Bands: agree if core RMSD <= 1.5 A, disagree if > 2.0 A, between otherwise (conventions; their derivation is not recorded).
Tolerance reading: inside if core RMSD <= 0.75 A, outside if > 2.05 A, borderline otherwise. The two tolerance values
were measured on one target's crystals (rigidly displaced crystal ligands scored against the crystal pose); treat them
as that target's values and re-measure them for another target.

Structures are PDB text (fixed columns), given as a path, as text, or as a list of lines that keep their newlines.

Use as a library (check_pose, find_anchor, ...) or from the command line:
  python precedent_check.py --library library.csv --poses poses.csv [--cutoffs cutoffs.csv] --out results.csv
See README.md for the CSV columns.

Derived from project-internal scripts: the anchor rule values (gentest_anchors.py), pocket superposition, core RMSD
and bands (analogue.py), the anchor search over a library (trust_v2_freeze.py), Kabsch (pose_features.py), the predicted
ligand with SMILES bond orders (select_boltz_samples.py) and the minimum of 15 pocket residues (blind_sample_bands.py);
README.md lists each original's SHA-256. Differences from the originals: residues are matched by sequence alignment by
default (the originals used a fixed chain numbering offset, still available as residue_offset); the library, anchor rule,
chains and ligand residue name are arguments, and pocket chains are found when not given; a ligand modelled only with
alternate locations other than A is read; a training-cutoff table gives the independence flag.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import math
import os
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Optional, Sequence

import numpy as np
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem, rdFMCS, rdFingerprintGenerator

RDLogger.DisableLog("rdApp.*")

MIN_CORE_ATOMS = 7
MIN_CORE_FRACTION = 0.5
MCS_TIMEOUT_S = 5
FP_RADIUS, FP_BITS = 2, 2048
POCKET_RADIUS_A = 10.0
MIN_POCKET_RESIDUES = 15
MAX_CORE_MATCHES = 2000
AGREE_MAX_A, DISAGREE_ABOVE_A = 1.5, 2.0
TOLERANCE_INSIDE_MAX_A, TOLERANCE_OUTSIDE_ABOVE_A = 0.75, 2.05

THREE_TO_ONE = {"ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H",
                "ILE": "I", "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P", "SER": "S", "THR": "T", "TRP": "W",
                "TYR": "Y", "VAL": "V", "MSE": "M", "SEC": "U", "PYL": "O"}
_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def _date(s: Optional[str], what: str = "date") -> Optional[dt.date]:
    """A YYYY-MM-DD string as a date; None stays None; anything else raises ValueError."""
    if s is None or s == "":
        return None
    if not isinstance(s, str) or not _DATE.match(s):
        raise ValueError(f"{what} must be YYYY-MM-DD, got {s!r}")
    return dt.date.fromisoformat(s)


# ----------------------------------------------------------------------------------------------------------------------
# PDB text helpers (fixed-column PDB format)

def _lines(pdb) -> list[str]:
    """PDB lines from a path, from PDB text, or from a list of lines (with their newlines)."""
    if isinstance(pdb, (list, tuple)):
        return [l if l.endswith("\n") else l + "\n" for l in pdb]
    if isinstance(pdb, Path) or (isinstance(pdb, str) and "\n" not in pdb):
        return Path(pdb).read_text().splitlines(True)
    return pdb.splitlines(True)


def _xyz(line: str) -> np.ndarray:
    return np.array([float(line[30:38]), float(line[38:46]), float(line[46:54])])


def _is_hydrogen(line: str) -> bool:
    return line[76:78].strip() == "H"


def _residue_key(line: str) -> tuple[int, str]:
    return int(line[22:26]), line[26].strip()


def _altloc_mask(lines: Sequence[str], group=lambda l: (l[21], l[22:27])) -> list[bool]:
    labels = {}
    for l in lines:
        if l[16] != " ":
            labels.setdefault(group(l), []).append(l[16])
    chosen = {g: ("A" if "A" in ls else ls[0]) for g, ls in labels.items()}
    return [l[16] == " " or l[16] == chosen.get(group(l)) for l in lines]


def _one_altloc(lines: Sequence[str], group=lambda l: (l[21], l[22:27])) -> list[str]:
    """Keep atoms without an alternate location and, per residue, one alternate location: A if the residue has it,
    otherwise the first label that appears (some entries model a ligand only as, e.g., C and D)."""
    return [l for l, keep in zip(lines, _altloc_mask(lines, group)) if keep]


def _blank_altloc(lines: Sequence[str]) -> list[str]:
    """The same lines with the alternate-location column blanked (RDKit's PDB reader keeps only blank and A)."""
    return [l[:16] + " " + l[17:] if len(l) > 16 else l for l in lines]


def _is_ligand(line: str, ligand_resname: str) -> bool:
    return line.startswith(("HETATM", "ATOM")) and line[17:20].strip() == ligand_resname


def _ligand_copy_idx(lines: Sequence[str], ligand_resname: str) -> list[int]:
    """Line indices of the heavy atoms of the ligand's first copy (by chain and residue number), one alternate location."""
    idx = [i for i, l in enumerate(lines) if _is_ligand(l, ligand_resname) and not _is_hydrogen(l)]
    if not idx:
        return []
    first = (lines[idx[0]][21], lines[idx[0]][22:27])
    idx = [i for i in idx if (lines[i][21], lines[i][22:27]) == first]
    return [i for i, keep in zip(idx, _altloc_mask([lines[i] for i in idx])) if keep]


def _ligand_copy(lines: Sequence[str], ligand_resname: str) -> list[str]:
    """Heavy atoms of the first copy of the ligand, one alternate location, alternate-location label blanked."""
    return _blank_altloc([lines[i] for i in _ligand_copy_idx(lines, ligand_resname)])


def protein_atoms(lines: Sequence[str], ligand_resname: str = "LIG") -> list[str]:
    """Protein heavy atoms with alternate location blank or A: ATOM records, and HETATM records of amino acids such as
    selenomethionine (MSE)."""
    return [l for l in lines if (l.startswith("ATOM") or (l.startswith("HETATM") and l[17:20] in THREE_TO_ONE))
            and l[17:20].strip() != ligand_resname and not _is_hydrogen(l) and l[16] in " A"]


def ca_atoms(protein_lines: Iterable[str]) -> dict:
    """{residue key: (residue name, C-alpha xyz)} in file order; a later CA of the same residue replaces an earlier one."""
    out = {}
    for l in protein_lines:
        if l[12:16].strip() == "CA":
            out[_residue_key(l)] = (l[17:20], _xyz(l))
    return out


def _nearest_chain(protein: Sequence[str], ligand_xyz: np.ndarray, radius: float) -> Optional[str]:
    """The chain with the most protein heavy atoms within `radius` of any ligand atom (first in file order on a tie)."""
    counts = {}
    for l in protein:
        if np.sqrt(((ligand_xyz - _xyz(l)) ** 2).sum(1)).min() < radius:
            counts[l[21]] = counts.get(l[21], 0) + 1
    return max(counts, key=counts.get) if counts else None


# ----------------------------------------------------------------------------------------------------------------------
# Library

@dataclass
class Reference:
    """One reference crystal: an id, the ligand's SMILES, the structure and, optionally, its release date and group."""
    id: str
    smiles: str
    structure: object                       # path, PDB text, or list of lines
    release_date: Optional[str] = None      # YYYY-MM-DD, e.g. "2025-04-23"
    group: Optional[str] = None             # e.g. a ligand cluster, for leave-group-out use
    ligand_resname: str = "LIG"
    chain: Optional[str] = None             # protein chain of the pocket; None: the chain nearest the ligand
    _parsed: object = field(default=None, repr=False, compare=False)
    reason: Optional[str] = field(default=None, repr=False, compare=False)

    def __post_init__(self):
        _date(self.release_date, f"release_date of reference {self.id}")

    def parsed(self):
        """(crystal ligand with SMILES bond orders, pocket-chain protein lines), or None (see .reason) if it cannot be read."""
        if self._parsed is None:
            try:
                res = read_reference(_lines(self.structure), self.smiles, self.ligand_resname, self.chain)
            except (OSError, ValueError) as e:
                res = (None, None, f"cannot read the structure: {e}")
            self._parsed = res[:2] if res[0] is not None else False
            self.reason = res[2]
        return self._parsed or None


def read_reference(lines: Sequence[str], smiles: str, ligand_resname: str = "LIG", chain: Optional[str] = None,
                   radius: float = POCKET_RADIUS_A):
    """(ligand, protein lines of the pocket chain, None) or (None, None, reason). The ligand is its first copy (heavy atoms,
    one alternate location: A if present, else the first label) with the SMILES bond orders; protein atoms have alternate
    location blank or A (as the original code). Without a chain, the pocket chain is the one nearest the ligand."""
    lig = _ligand_copy(lines, ligand_resname)
    if not lig:
        return None, None, f"no {ligand_resname} atoms"
    mol = Chem.MolFromPDBBlock("".join(lig) + "END\n", removeHs=True, sanitize=False)
    if mol is None or mol.GetNumAtoms() == 0:
        return None, None, "ligand atoms cannot be read"
    template = Chem.MolFromSmiles(smiles)
    if template is None:
        return None, None, "SMILES cannot be parsed"
    try:
        mol = AllChem.AssignBondOrdersFromTemplate(template, mol)
    except Exception:  # noqa: BLE001 - a crystal ligand whose graph differs from its SMILES cannot be an anchor
        return None, None, "ligand graph does not match the SMILES"
    protein = protein_atoms(lines, ligand_resname)
    if chain is None:
        chain = _nearest_chain(protein, mol.GetConformer().GetPositions(), radius)
        if chain is None:
            return None, None, f"no protein atoms within {radius:g} A of the ligand"
    protein = [l for l in protein if l[21] == chain]
    if not protein:
        return None, None, f"no protein atoms in chain {chain}"
    return mol, protein, None


def reference_ligand(lines: Sequence[str], smiles: str, ligand_resname: str = "LIG", chain: Optional[str] = None):
    """(ligand, pocket-chain protein lines), or None if the reference cannot be read (see read_reference for the reason)."""
    mol, protein, _ = read_reference(lines, smiles, ligand_resname, chain)
    return None if mol is None else (mol, protein)


def read_library(csv_path) -> list[Reference]:
    """Library CSV: id, smiles, structure (path, relative to the CSV), and optional release_date, group, ligand_resname, chain."""
    base = Path(csv_path).resolve().parent
    refs = []
    with open(csv_path, newline="") as f:
        for r in csv.DictReader(f):
            refs.append(Reference(id=r["id"], smiles=r["smiles"], structure=base / r["structure"],
                                  release_date=(r.get("release_date") or None), group=(r.get("group") or None),
                                  ligand_resname=(r.get("ligand_resname") or "LIG"), chain=(r.get("chain") or None)))
    return refs


def unusable_references(library: Sequence[Reference]) -> list[tuple[str, str]]:
    """(id, reason) for every reference that cannot be read."""
    return [(r.id, r.reason) for r in library if r.parsed() is None]


# ----------------------------------------------------------------------------------------------------------------------
# Anchor search

@dataclass
class Anchor:
    reference: Reference
    tanimoto: float
    core_atoms: int
    core_fraction: float
    smarts: str
    core_xyz: np.ndarray                    # anchor ligand coordinates of the core atoms, in SMARTS atom order
    ligand_xyz: np.ndarray                  # all anchor ligand heavy-atom coordinates
    protein_lines: list
    mcs_timeouts: int = 0                   # MCS searches that hit the timeout before this anchor was accepted


_FPGEN = {}


def _fingerprint(mol, radius: int, bits: int):
    gen = _FPGEN.setdefault((radius, bits), rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=bits))
    return gen.GetFingerprint(mol)


def find_anchor(query_smiles: str, library: Sequence[Reference], *, exclude_group: Optional[str] = None,
                released_before: Optional[str] = None, min_core_atoms: int = MIN_CORE_ATOMS,
                min_core_fraction: float = MIN_CORE_FRACTION, mcs_timeout: int = MCS_TIMEOUT_S,
                fp_radius: int = FP_RADIUS, fp_bits: int = FP_BITS, stats: Optional[dict] = None) -> Optional[Anchor]:
    """The anchor for a query compound, or None. References tie-break on library order (a stable sort). With
    released_before, only references with a release date strictly before it are used (undated references are dropped).
    Pass a dict as `stats` to receive the counts: considered, filtered, unusable, mcs_timeouts."""
    qm = Chem.MolFromSmiles(query_smiles)
    if qm is None:
        raise ValueError(f"query SMILES cannot be parsed: {query_smiles}")
    cut = _date(released_before, "released_before")
    fq = _fingerprint(qm, fp_radius, fp_bits)
    st = {"considered": 0, "filtered": 0, "unusable": 0, "mcs_timeouts": 0}
    cands = []
    for ref in library:
        if exclude_group is not None and ref.group == exclude_group:
            st["filtered"] += 1
            continue
        if cut is not None and (ref.release_date is None or _date(ref.release_date) >= cut):
            st["filtered"] += 1
            continue
        if ref.parsed() is None:
            st["unusable"] += 1
            continue
        rm = Chem.MolFromSmiles(ref.smiles)
        cands.append((ref, rm, DataStructs.TanimotoSimilarity(fq, _fingerprint(rm, fp_radius, fp_bits))))
    st["considered"] = len(cands)
    found = None
    for ref, rm, tan in sorted(cands, key=lambda c: -c[2]):
        m = rdFMCS.FindMCS([qm, rm], timeout=mcs_timeout, ringMatchesRingOnly=True, completeRingsOnly=True)
        st["mcs_timeouts"] += int(bool(m.canceled))
        if m.numAtoms < min_core_atoms or m.numAtoms < min_core_fraction * qm.GetNumHeavyAtoms():
            continue
        patt = Chem.MolFromSmarts(m.smartsString)
        amol, protein = ref.parsed()
        a_core = amol.GetSubstructMatch(patt)
        if not a_core or not qm.GetSubstructMatch(patt):
            continue
        pos = amol.GetConformer().GetPositions()
        found = Anchor(reference=ref, tanimoto=tan, core_atoms=m.numAtoms, core_fraction=m.numAtoms / qm.GetNumHeavyAtoms(),
                       smarts=m.smartsString, core_xyz=pos[list(a_core)], ligand_xyz=pos, protein_lines=protein,
                       mcs_timeouts=st["mcs_timeouts"])
        break
    if stats is not None:
        stats.update(st)
    return found


# ----------------------------------------------------------------------------------------------------------------------
# Residue matching and pocket superposition

def _jumps(keys: list) -> list[bool]:
    """jumps[k] is True if the residue numbering breaks between residue k-1 and residue k (a missing stretch)."""
    return [False] + [not (0 <= b[0] - a[0] <= 1) for a, b in zip(keys, keys[1:])]


def align_residues(ref_ca: dict, pred_ca: dict, match: int = 2, mismatch: int = -1, gap: int = -2) -> dict:
    """{reference residue key: predicted residue key} from a global alignment of the two chains' residue sequences. Gaps
    are free at the ends and where a chain's residue numbering jumps (a missing loop), so a shorter construct or a crystal
    with an unmodelled loop does not shift the pairing. Only identical residues are paired."""
    rk, pk = list(ref_ca), list(pred_ca)
    rs = [THREE_TO_ONE.get(ref_ca[k][0], "X") for k in rk]
    ps = [THREE_TO_ONE.get(pred_ca[k][0], "X") for k in pk]
    rj, pj = _jumps(rk), _jumps(pk)
    n, m = len(rs), len(ps)
    score = np.zeros((n + 1, m + 1))
    move = np.zeros((n + 1, m + 1), dtype=np.int8)        # 0 diagonal, 1 up (gap in pred), 2 left (gap in ref)
    move[1:, 0], move[0, 1:] = 1, 2
    for i in range(1, n + 1):
        free_left = i == n or rj[i]                        # a predicted residue unpaired after reference residue i
        for j in range(1, m + 1):
            free_up = j == m or pj[j]                      # a reference residue unpaired after predicted residue j
            diag = score[i - 1, j - 1] + (match if rs[i - 1] == ps[j - 1] and rs[i - 1] != "X" else mismatch)
            up = score[i - 1, j] + (0 if free_up else gap)
            left = score[i, j - 1] + (0 if free_left else gap)
            best = max(diag, up, left)
            score[i, j] = best
            move[i, j] = 0 if best == diag else (1 if best == up else 2)
    pairs, i, j = {}, n, m
    while i > 0 and j > 0:
        if move[i, j] == 0:
            if rs[i - 1] == ps[j - 1] and rs[i - 1] != "X":         # same amino acid (MSE pairs with MET)
                pairs[rk[i - 1]] = pk[j - 1]
            i, j = i - 1, j - 1
        elif move[i, j] == 1:
            i -= 1
        else:
            j -= 1
    return pairs


def offset_residues(ref_ca: dict, pred_ca: dict, offset: int) -> dict:
    """{reference residue key: predicted residue key} for predicted number = reference number - offset, same residue name."""
    out = {}
    for (num, ic), (name, _) in ref_ca.items():
        k = (num - offset, ic)
        if k in pred_ca and pred_ca[k][0] == name:
            out[(num, ic)] = k
    return out


def kabsch(p: np.ndarray, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Rotation r and translation t minimising |(q @ r + t) - p|."""
    pc, qc = p.mean(0), q.mean(0)
    u, _, vt = np.linalg.svd((q - qc).T @ (p - pc))
    s = np.diag([1, 1, np.sign(np.linalg.det(u @ vt))])
    r = u @ s @ vt
    return r, pc - qc @ r


def pocket_residues(anchor: Anchor, radius: float = POCKET_RADIUS_A) -> list:
    """Residue keys of the anchor's pocket chain with any heavy atom within `radius` of any anchor ligand atom, sorted."""
    atoms = np.array([_xyz(l) for l in anchor.protein_lines])
    near = np.sqrt(((atoms[:, None] - anchor.ligand_xyz[None]) ** 2).sum(2)).min(1) < radius
    return sorted({_residue_key(l) for l, n in zip(anchor.protein_lines, near) if n})


def pocket_superposition(anchor: Anchor, pred_lines: Sequence[str], pred_chain: Optional[str] = None, *,
                         residue_offset: Optional[int] = None, radius: float = POCKET_RADIUS_A,
                         ligand_resname: str = "LIG"):
    """(r, t, n, chain): predicted coordinates @ r + t lie in the anchor crystal's frame; n pocket C-alpha pairs were used.
    Residues are matched by sequence alignment, or by a fixed numbering offset if residue_offset is given. Without
    pred_chain, every protein chain of the prediction is tried and the one with the most matched pocket residues is used."""
    rca = ca_atoms(anchor.protein_lines)
    pocket = pocket_residues(anchor, radius)
    protein = protein_atoms(pred_lines, ligand_resname)
    chains = [pred_chain] if pred_chain else list(dict.fromkeys(l[21] for l in protein))
    best = (None, None, 0, None)
    for ch in chains:
        pca = ca_atoms([l for l in protein if l[21] == ch])
        mapping = offset_residues(rca, pca, residue_offset) if residue_offset is not None else align_residues(rca, pca)
        keys = [k for k in pocket if k in mapping]
        if len(keys) > best[2]:
            best = (keys, (pca, mapping), len(keys), ch)
    keys, maps, n, ch = best
    if n < 3:
        return None, None, n, ch
    pca, mapping = maps
    r, t = kabsch(np.array([rca[k][1] for k in keys]), np.array([pca[mapping[k]][1] for k in keys]))
    return r, t, n, ch


# ----------------------------------------------------------------------------------------------------------------------
# Predicted ligand, core RMSD, readings

def predicted_ligand(pred_lines: Sequence[str], smiles: str, ligand_resname: str = "LIG"):
    """The predicted ligand as an RDKit molecule with the SMILES bond orders (heavy atoms; coordinates as in a mol file).
    As for reference crystals, the first copy and one alternate location are used."""
    kept = set(_ligand_copy_idx(pred_lines, ligand_resname))
    if not kept:
        raise ValueError(f"no {ligand_resname} atoms in the predicted structure")
    block = [(_blank_altloc([l])[0] if i in kept else l) for i, l in enumerate(pred_lines)
             if i in kept or not _is_ligand(l, ligand_resname) or _is_hydrogen(l)]   # other copies and altlocs dropped
    cplx = Chem.MolFromPDBBlock("".join(block), removeHs=False, sanitize=False)
    if cplx is None:
        raise ValueError("predicted structure cannot be read")
    idx = [a.GetIdx() for a in cplx.GetAtoms() if a.GetPDBResidueInfo().GetResidueName().strip() == ligand_resname]
    mol = Chem.RWMol(cplx)
    for i in sorted(set(range(cplx.GetNumAtoms())) - set(idx), reverse=True):
        mol.RemoveAtom(i)
    template = Chem.MolFromSmiles(smiles)
    if template is None:
        raise ValueError(f"SMILES cannot be parsed: {smiles}")
    mol = AllChem.AssignBondOrdersFromTemplate(template, Chem.RemoveHs(mol.GetMol(), sanitize=False))
    Chem.AssignStereochemistryFrom3D(mol)
    return Chem.MolFromMolBlock(Chem.MolToMolBlock(mol))


def core_rmsd(ligand, xyz_in_anchor_frame: np.ndarray, anchor: Anchor, max_matches: int = MAX_CORE_MATCHES) -> float:
    """Smallest RMSD between the predicted core and the anchor's core over all core matches in the predicted ligand (NaN if none)."""
    matches = ligand.GetSubstructMatches(Chem.MolFromSmarts(anchor.smarts), uniquify=False, maxMatches=max_matches)
    if not matches:
        return float("nan")
    return float(min(np.sqrt(((xyz_in_anchor_frame[list(m)] - anchor.core_xyz) ** 2).sum(1).mean()) for m in matches))


def band(core: float, agree_max: float = AGREE_MAX_A, disagree_above: float = DISAGREE_ABOVE_A) -> str:
    if core is None or not math.isfinite(core):
        return "none"
    return "agree" if core <= agree_max else ("disagree" if core > disagree_above else "between")


def tolerance_reading(core: float, inside_max: float = TOLERANCE_INSIDE_MAX_A,
                      outside_above: float = TOLERANCE_OUTSIDE_ABOVE_A) -> str:
    if core is None or not math.isfinite(core):
        return "none"
    return "inside" if core <= inside_max else ("outside" if core > outside_above else "borderline")


def independence(anchor_release_date: Optional[str], training_cutoff: Optional[str]) -> str:
    """'not independent' if the anchor entry was released before the generator's training cutoff (the generator could have
    trained on it), 'independent by date' if not, 'unknown' if either date is missing. Dates are YYYY-MM-DD strings; the
    cutoff is the first release date the generator's training data excludes. Only the anchor entry's date is checked: other
    entries of the same series released earlier, a fine-tune on the target's crystals (give it the release date of its
    latest training structure as cutoff), templates used at inference, and a pose built from or chosen with the anchor
    can each make a result not independent, and are not checked here."""
    a, c = _date(anchor_release_date, "anchor release date"), _date(training_cutoff, "training cutoff")
    if a is None or c is None:
        return "unknown"
    return "not independent" if a < c else "independent by date"


# ----------------------------------------------------------------------------------------------------------------------
# One pose

def check_pose(pred_structure, smiles: str, library: Sequence[Reference], *, generator: Optional[str] = None,
               training_cutoffs: Optional[dict] = None, pred_chain: Optional[str] = None, ligand_resname: str = "LIG",
               exclude_group: Optional[str] = None, released_before: Optional[str] = None,
               residue_offset: Optional[int] = None, min_pocket_residues: int = MIN_POCKET_RESIDUES,
               pocket_radius: float = POCKET_RADIUS_A, bands: tuple = (AGREE_MAX_A, DISAGREE_ABOVE_A),
               tolerance: tuple = (TOLERANCE_INSIDE_MAX_A, TOLERANCE_OUTSIDE_ABOVE_A), max_matches: int = MAX_CORE_MATCHES,
               anchor: Optional[Anchor] = None, **anchor_rule) -> dict:
    """Precedent check of one predicted complex. Returns a flat dict (see README.md for the fields).
    Pass `anchor` to reuse an anchor already found for the same query, library and filters; anchor_rule takes the
    keyword arguments of find_anchor."""
    out = {"anchor": None, "tanimoto": None, "core_atoms": None, "core_fraction": None, "pocket_chain": None,
           "pocket_residues": None, "core_rmsd_A": None, "band": "none", "tolerance": "none", "anchor_release_date": None,
           "generator": generator, "training_cutoff": None, "independence": "unknown", "note": ""}
    if anchor is None:
        stats = {}
        anchor = find_anchor(smiles, library, exclude_group=exclude_group, released_before=released_before, stats=stats,
                             **anchor_rule)
        if anchor is None:
            if stats.get("considered", 0) == 0:
                out["note"] = (f"no usable reference ({stats.get('unusable', 0)} unreadable, "
                               f"{stats.get('filtered', 0)} filtered out by group or date)")
            else:
                out["note"] = "no precedent: no usable reference shares a large enough core"
            if stats.get("mcs_timeouts"):
                out["note"] += f"; {stats['mcs_timeouts']} core searches timed out"
            return out
    cutoff = (training_cutoffs or {}).get(generator) if generator else None
    out.update(anchor=anchor.reference.id, tanimoto=round(anchor.tanimoto, 4), core_atoms=anchor.core_atoms,
               core_fraction=round(anchor.core_fraction, 4), anchor_release_date=anchor.reference.release_date,
               training_cutoff=cutoff, independence=independence(anchor.reference.release_date, cutoff))
    notes = [f"{anchor.mcs_timeouts} core searches timed out before the anchor was found"] if anchor.mcs_timeouts else []
    lines = _lines(pred_structure)
    r, t, n, ch = pocket_superposition(anchor, lines, pred_chain, residue_offset=residue_offset, radius=pocket_radius,
                                       ligand_resname=ligand_resname)
    out.update(pocket_residues=n, pocket_chain=ch)
    if r is None or n < min_pocket_residues:
        out["note"] = "; ".join(notes + [f"pocket superposition used {n} residues (< {min_pocket_residues}): "
                                         "numbering or chain problem"])
        return out
    lig = predicted_ligand(lines, smiles, ligand_resname)
    c = core_rmsd(lig, lig.GetConformer().GetPositions() @ r + t, anchor, max_matches)
    out.update(core_rmsd_A=c, band=band(c, *bands), tolerance=tolerance_reading(c, *tolerance))
    if not math.isfinite(c):
        notes.append("the core was not found in the predicted ligand")
    out["note"] = "; ".join(notes)
    return out


# ----------------------------------------------------------------------------------------------------------------------
# Command line

FIELDS = ["id", "anchor", "tanimoto", "core_atoms", "core_fraction", "pocket_chain", "pocket_residues", "core_rmsd_A", "band",
          "tolerance", "anchor_release_date", "generator", "training_cutoff", "independence", "note"]


def read_cutoffs(csv_path) -> dict:
    with open(csv_path, newline="") as f:
        out = {r["generator"]: r["training_cutoff"] for r in csv.DictReader(f)}
    for g, c in out.items():
        _date(c, f"training_cutoff of {g}")
    return out


def run(library_csv, poses_csv, out_csv, cutoffs_csv=None, residue_offset=None, rule: Optional[dict] = None,
        pose_options: Optional[dict] = None, log=sys.stderr) -> list[dict]:
    """Check every pose of poses_csv; a pose that fails gets a row with note 'error: ...'. Never overwrites out_csv."""
    if os.path.exists(out_csv):
        raise FileExistsError(f"refusing to overwrite {out_csv}")
    rule, pose_options = rule or {}, pose_options or {}
    library = read_library(library_csv)
    cutoffs = read_cutoffs(cutoffs_csv) if cutoffs_csv else {}
    bad = unusable_references(library)
    if bad and log is not None:
        print(f"{len(bad)} of {len(library)} references cannot be used:", file=log)
        for rid, why in bad:
            print(f"  {rid}: {why}", file=log)
    base = Path(poses_csv).resolve().parent
    cache, rows = {}, []
    with open(poses_csv, newline="") as f:
        for p in csv.DictReader(f):
            gen = p.get("generator") or None
            try:
                key = (p["smiles"], p.get("exclude_group") or None, p.get("date") or None)
                if key not in cache:
                    stats = {}
                    cache[key] = (find_anchor(p["smiles"], library, exclude_group=key[1], released_before=key[2],
                                              stats=stats, **rule), stats)
                anchor, stats = cache[key]
                if anchor is None:                   # report under this pose's filters; never search unfiltered
                    res = check_pose(None, p["smiles"], [], generator=gen, training_cutoffs=cutoffs)
                    res["note"] = ("no precedent: no usable reference shares a large enough core" if stats["considered"]
                                   else f"no usable reference ({stats['unusable']} unreadable, {stats['filtered']} "
                                        "filtered out by group or date)")
                    if stats["mcs_timeouts"]:
                        res["note"] += f"; {stats['mcs_timeouts']} core searches timed out"
                else:
                    res = check_pose(base / p["structure"], p["smiles"], library, generator=gen, training_cutoffs=cutoffs,
                                     pred_chain=(p.get("chain") or None), ligand_resname=(p.get("ligand_resname") or "LIG"),
                                     residue_offset=residue_offset, anchor=anchor, **pose_options)
            except Exception as e:  # noqa: BLE001 - one bad pose must not stop the batch
                res = {k: None for k in FIELDS if k != "id"}
                res.update(band="none", tolerance="none", generator=gen, independence="unknown",
                           note=f"error: {type(e).__name__}: {e}")
            rows.append({"id": p.get("id"), **res})
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({k: ("%.4f" % r[k] if k == "core_rmsd_A" and isinstance(r[k], float) and math.isfinite(r[k]) else r[k])
                        for k in FIELDS})
    return rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--library", required=True, help="library CSV: id, smiles, structure[, release_date, group, ligand_resname, chain]")
    ap.add_argument("--poses", required=True, help="poses CSV: id, smiles, structure[, generator, chain, ligand_resname, date, exclude_group]")
    ap.add_argument("--cutoffs", help="training cutoffs CSV: generator, training_cutoff (YYYY-MM-DD)")
    ap.add_argument("--residue-offset", type=int, help="match residues by predicted number = reference number - OFFSET instead of alignment")
    ap.add_argument("--min-core-atoms", type=int, default=MIN_CORE_ATOMS)
    ap.add_argument("--min-core-fraction", type=float, default=MIN_CORE_FRACTION)
    ap.add_argument("--mcs-timeout", type=int, default=MCS_TIMEOUT_S, help="seconds per core search (default 5)")
    ap.add_argument("--pocket-radius", type=float, default=POCKET_RADIUS_A)
    ap.add_argument("--min-pocket-residues", type=int, default=MIN_POCKET_RESIDUES)
    ap.add_argument("--out", required=True, help="results CSV (never overwritten)")
    a = ap.parse_args(argv)
    rows = run(a.library, a.poses, a.out, a.cutoffs, a.residue_offset,
               rule={"min_core_atoms": a.min_core_atoms, "min_core_fraction": a.min_core_fraction, "mcs_timeout": a.mcs_timeout},
               pose_options={"pocket_radius": a.pocket_radius, "min_pocket_residues": a.min_pocket_residues})
    counts = {}
    for r in rows:
        counts[r["band"]] = counts.get(r["band"], 0) + 1
    errors = sum(1 for r in rows if str(r.get("note") or "").startswith("error:"))
    print(f"{len(rows)} poses checked; bands: {counts}; errors: {errors}; written to {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
