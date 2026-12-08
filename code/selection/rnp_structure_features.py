"""Label-free structure features on Runs N' Poses predictions (cross-model agreement and physics checks).

For every system in data/trust/rnp.csv (single-ligand, Boltz-2 post-cutoff) and the seed-0 samples
of Boltz-2, Protenix and Boltz-1x (5 each), this reads the predicted structures (extracted without AF3/Chai/RFAA,
see the README next to them) and writes:

  data/trust/rnp_struct_samples.csv  one row per (generator, system, seed, sample):
      graph_ok (ligand connectivity perceived from coordinates matches the SMILES graph), n_pocket_res,
      PoseBusters "dock" pass + the same margins as the Zika table (rel_min_dist_protein, ...)
  data/trust/rnp_struct_pairs.csv    one row per within-system pair of samples (any generators):
      symmetry-aware heavy-atom ligand RMSD after Kabsch superposition on the CA atoms of the union pocket
      (protein residues within 8 A of either ligand; residues keyed by polymer-chain order and label_seq_id, which
      is the shared input sequence for every generator)

Ligand atoms are matched by graph, not by name or order: connectivity is perceived from coordinates, bond orders
come from the SMILES template, and RMSD uses element-only skeleton graphs. Samples whose perceived graph doesn't
match the SMILES get graph_ok = False (itself a physics signal) and NaN RMSDs. Nothing here reads a reference.

Usage:  .venv/bin/python -I scripts/rnp_structure_features.py [--limit N] [--workers 8]
"""
import argparse
import os
import sys
import tempfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import combinations
from pathlib import Path

import gemmi
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, rdDetermineBonds, rdMolAlign

sys.path.insert(0, str(Path(__file__).resolve().parent))
from trust_common import RNP, TRUST  # noqa: E402

RDLogger.DisableLog("rdApp.*")
STRUCT = Path(os.environ.get("RNP_STRUCT_DIR", "data/runs_n_poses_structures/x/prediction_files"))
GENS = ["boltz2", "protenix", "boltz1x"]
POCKET_A = 8.0
PB_FIELDS = {"most_extreme_relative_distance_protein": "rel_min_dist_protein",
             "num_pairwise_clashes_protein": "n_clashes_protein", "volume_overlap_protein": "volume_overlap_protein",
             "energy_ratio": "energy_ratio", "shortest_bond_relative_length": "shortest_bond_rel",
             "longest_bond_relative_length": "longest_bond_rel", "most_extreme_relative_angle": "extreme_angle_rel",
             "shortest_noncovalent_relative_distance": "shortest_noncov_rel"}


def skeleton(m: Chem.Mol) -> Chem.Mol:
    """Element-only graph: single bonds, no charges or aromaticity (for graph matching and symmetric RMSD)."""
    rw = Chem.RWMol(m)
    for b in rw.GetBonds():
        b.SetBondType(Chem.BondType.SINGLE)
        b.SetIsAromatic(False)
    for a in rw.GetAtoms():
        a.SetFormalCharge(0)
        a.SetIsAromatic(False)
        a.SetNoImplicit(True)
        a.SetNumExplicitHs(0)
    out = rw.GetMol()
    out.UpdatePropertyCache(strict=False)
    return out


class Pose:
    def __init__(self, path: Path, template: Chem.Mol):
        st = gemmi.read_structure(str(path))
        st.setup_entities()
        model = st[0]
        heavy = [a.GetSymbol() for a in template.GetAtoms()]
        want = Counter(heavy)
        poly = [ch for ch in model if ch[0].het_flag == "A"]
        lig = [ch for ch in model if ch[0].het_flag == "H"
               and Counter(a.element.name for r in ch for a in r if a.element.name != "H") == want]
        if not lig:
            raise ValueError("no ligand chain matching the SMILES composition")
        lig_atoms = [a for r in lig[0] for a in r if a.element.name != "H"]
        xyz = np.array([[a.pos.x, a.pos.y, a.pos.z] for a in lig_atoms])
        rw = Chem.RWMol()
        for a in lig_atoms:
            rw.AddAtom(Chem.Atom(a.element.name))
        m = rw.GetMol()
        conf = Chem.Conformer(m.GetNumAtoms())
        for i, p in enumerate(xyz):
            conf.SetAtomPosition(i, p.tolist())
        m.AddConformer(conf)
        self.graph_ok = False
        try:
            rdDetermineBonds.DetermineConnectivity(m)
            self.graph_ok = skeleton(m).HasSubstructMatch(skeleton(template)) and m.GetNumBonds() == template.GetNumBonds()
        except Exception:
            pass
        self.skel = skeleton(m) if self.graph_ok else None
        self.lig_sdf = None
        if self.graph_ok:
            try:
                lm = AllChem.AssignBondOrdersFromTemplate(template, m)
                for at in lm.GetAtoms():  # atoms were built bare: let RDKit fill implicit H, no radicals
                    at.SetNoImplicit(False)
                    at.SetNumRadicalElectrons(0)
                Chem.SanitizeMol(lm)
                self.lig_sdf = lm
            except Exception:
                self.lig_sdf = None
        self.ca, prot = {}, []
        for ci, ch in enumerate(poly):
            for r in ch:
                for a in r:
                    if a.element.name == "H":
                        continue
                    prot.append(((ci, r.label_seq), (a.pos.x, a.pos.y, a.pos.z)))
                    if a.name == "CA":
                        self.ca[(ci, r.label_seq)] = np.array([a.pos.x, a.pos.y, a.pos.z])
        keys = [k for k, _ in prot]
        pxyz = np.array([p for _, p in prot])
        d = np.sqrt(((pxyz[:, None, :] - xyz[None, :, :]) ** 2).sum(2)).min(1)
        self.pocket = {keys[i] for i in np.flatnonzero(d < POCKET_A)}
        self.xyz = xyz
        self.st = st
        self.poly_names = [ch.name for ch in poly]


def kabsch(p, q):
    pc, qc = p.mean(0), q.mean(0)
    u, _, vt = np.linalg.svd((q - qc).T @ (p - pc))
    s = np.diag([1, 1, np.sign(np.linalg.det(u @ vt))])
    r = u @ s @ vt
    return r, pc - qc @ r


def pair_rmsd(a: Pose, b: Pose) -> float:
    if a.skel is None or b.skel is None:
        return np.nan
    keys = sorted(k for k in a.pocket | b.pocket if k in a.ca and k in b.ca)
    if len(keys) < 3:
        return np.nan
    r, t = kabsch(np.array([a.ca[k] for k in keys]), np.array([b.ca[k] for k in keys]))
    moved = Chem.Mol(b.skel)
    conf = moved.GetConformer()
    for i, p in enumerate(b.xyz @ r + t):
        conf.SetAtomPosition(i, p.tolist())
    try:
        return float(rdMolAlign.CalcRMS(moved, a.skel, maxMatches=2000))
    except RuntimeError:
        return np.nan


def physics(pose: Pose, work: Path, buster) -> dict:
    if pose.lig_sdf is None:
        return {"pb_pass": False}
    lig, prot = work / "lig.sdf", work / "prot.pdb"
    Chem.MolToMolFile(pose.lig_sdf, str(lig))
    st = gemmi.Structure()
    st.cell, st.spacegroup_hm = pose.st.cell, pose.st.spacegroup_hm
    mdl = gemmi.Model("1")
    for ch in pose.st[0]:
        if ch.name in pose.poly_names:
            mdl.add_chain(ch)
    st.add_model(mdl)
    st.setup_entities()
    prot.write_text(st.make_pdb_string())
    rep = buster.bust([lig], None, prot, full_report=True).iloc[0]
    # the standard "dock" checks are the report's leading boolean columns up to volume_overlap_with_waters;
    # later booleans (mol_true_loaded, kekulization flags, ...) are full-report extras, not checks
    cols = list(rep.index)
    checks = [c for c in cols[:cols.index("volume_overlap_with_waters") + 1]
              if isinstance(rep[c], (bool, np.bool_)) and c not in ("mol_pred_loaded", "mol_cond_loaded")]
    out = {"pb_pass": bool(all(bool(rep[c]) for c in checks)), "pb_failed": ";".join(c for c in checks if not bool(rep[c]))}
    out |= {new: rep.get(old, np.nan) for old, new in PB_FIELDS.items()}
    return out


def stereo_ok(pose: Pose, template: Chem.Mol) -> bool:
    """Stereo vs the SMILES exactly as scripts/rnp_stereo_check.py (PoseBusters' InChI layers, SMILES-specified only)."""
    from posebusters.tools.inchi import standardize_and_get_inchi
    from rnp_stereo_check import stereo_layers
    t_t, t_b = stereo_layers(standardize_and_get_inchi(Chem.Mol(template), options="w"))
    if pose.lig_sdf is None:
        return False
    if not t_t and not t_b:
        return True
    m = Chem.Mol(pose.lig_sdf)
    Chem.AssignStereochemistryFrom3D(m)
    p_t, p_b = stereo_layers(standardize_and_get_inchi(m, options="w"))
    return all(p_t.get(c) == v for c, v in t_t.items()) and all(p_b.get(c) == v for c, v in t_b.items())


def one_system(system: str, smiles: str, samples: list[tuple], labels_only: bool = False) -> tuple[list, list]:
    from posebusters import PoseBusters
    buster = PoseBusters(config="dock")
    template = Chem.MolFromSmiles(smiles)
    poses, rows = {}, []
    with tempfile.TemporaryDirectory() as tmp:
        for gen, seed, k in samples:
            path = STRUCT / gen / system / f"seed-{seed}_sample-{k}.cif"
            row = {"id_generator": gen, "id_system": system, "id_seed": seed, "id_sample": k}
            try:
                p = Pose(path, template)
                poses[(gen, seed, k)] = p
                row |= {"graph_ok": p.graph_ok, "n_pocket_res": len(p.pocket)} | physics(p, Path(tmp), buster)
                if labels_only:
                    row["stereo_ok"] = stereo_ok(p, template)
            except Exception as e:  # missing file or unparsable structure
                row |= {"graph_ok": False, "error": f"{type(e).__name__}: {e}"[:120]}
            rows.append(row)
    if labels_only:
        return rows, []
    pairs = [{"id_system": system, "gen_i": a[0], "seed_i": a[1], "sample_i": a[2],
              "gen_j": b[0], "seed_j": b[1], "sample_j": b[2], "rmsd": pair_rmsd(poses[a], poses[b])}
             for a, b in combinations(sorted(poses), 2)]
    return rows, pairs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--gens", nargs="*", default=GENS)
    ap.add_argument("--seed-ranks", nargs="*", type=int, default=[0], help="0 = lowest seed per system (= pool seed0)")
    ap.add_argument("--labels-only", action="store_true", help="per-sample PB + stereo only, no pairs; output *_labels_<tag>")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    r = pd.read_csv(TRUST / "rnp.csv")
    r = r[(r.id_pool == "all25") & r.id_generator.isin(a.gens)].copy()
    r["seed_rank"] = r.groupby(["id_generator", "id_system"]).id_seed.rank(method="dense").astype(int) - 1
    r = r[r.seed_rank.isin(a.seed_ranks)]
    ann = pd.read_csv(RNP / "annotations.csv", low_memory=False)
    smi = ann[ann.ligand_is_proper == True].drop_duplicates("system_id").set_index("system_id").ligand_smiles  # noqa: E712
    systems = sorted(r.id_system.unique())
    if a.limit:
        systems = systems[:a.limit]
    jobs = {s: list(r[r.id_system == s][["id_generator", "id_seed", "id_sample"]].itertuples(index=False, name=None)) for s in systems}
    rows, pairs = [], []
    with ProcessPoolExecutor(a.workers) as ex:
        futs = {ex.submit(one_system, s, smi[s], jobs[s], a.labels_only): s for s in systems}
        for i, f in enumerate(as_completed(futs), 1):
            rr, pp = f.result()
            rows += rr
            pairs += pp
            if i % 100 == 0:
                print(f"{i}/{len(systems)} systems", flush=True)
    suffix = (f"_limit{a.limit}" if a.limit else "") + (f"_{a.tag}" if a.tag else "")
    s = pd.DataFrame(rows)
    if a.labels_only:
        s.to_csv(TRUST / f"rnp_struct_labels{suffix}.csv", index=False)
    else:
        s.to_csv(TRUST / f"rnp_struct_samples{suffix}.csv", index=False)
        pd.DataFrame(pairs).to_csv(TRUST / f"rnp_struct_pairs{suffix}.csv", index=False)
    print(f"{len(systems)} systems, {len(s)} samples (graph_ok {s.graph_ok.mean():.1%}, PB pass {s.pb_pass.mean():.1%}), "
          f"{len(pairs)} pairs; errors: {s.get('error', pd.Series(dtype=str)).notna().sum()}")


if __name__ == "__main__":
    main()
