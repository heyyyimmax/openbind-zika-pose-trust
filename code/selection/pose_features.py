"""Label-free per-pose features for one Boltz-layout run (step 3, trust table). Never reads a reference structure.

For every sample under <run>/**/boltz_results_*/predictions/<id>/<id>_model_<k>.pdb (with the split files in
<run>/_posebusters/ written by select_boltz_samples.py) this writes, in <run>/:

  pose_features.csv   one row per (Molecule_Name, sample):
    - Boltz confidence JSON fields (confidence_score, ptm, iptm, ligand_iptm, protein_iptm, complex_plddt,
      complex_iplddt, complex_pde, complex_ipde)
    - prot_lig_iptm_{avg,min,max} = pair_chains_iptm[protein][ligand] and lig_prot_iptm_{avg,min,max} =
      pair_chains_iptm[ligand][protein], over both protein chains: the same quantities Runs N' Poses reports
      (assumed mapping, see below)
    - lig_plddt (mean over ligand tokens), pae_lig_pocket and pae_pocket_lig (mean PAE between ligand tokens and the
      sample's own pocket tokens: protein residues with a heavy atom within 8 A of the ligand), n_pocket_res
    - PoseBusters "dock" full-report margins: rel_min_dist_protein, n_clashes_protein, volume_overlap_protein,
      energy_ratio, shortest_bond_rel, longest_bond_rel, extreme_angle_rel, shortest_noncov_rel
  pairwise_rmsd.csv   one row per within-compound pair (Molecule_Name, sample_i, sample_j, rmsd):
    symmetry-aware heavy-atom ligand RMSD after Kabsch superposition of the CA atoms of the pocket residues of
    either pose (union of both samples' 8 A pockets). RDKit CalcRMS computes it in place (no ligand alignment).

With --cross RUN_A RUN_B it instead writes RUN_A/pairwise_rmsd_cross_<RUN_B name>.csv: every pair (sample of A,
sample of B) for the compounds both runs share, so pools that mix runs (e.g. plain + potentials) get full agreement.

RnP mapping assumption: Runs N' Poses' prot_lig_chain_iptm_* / lig_prot_chain_iptm_* are taken to be
pair_chains_iptm[prot][lig] / [lig][prot]. On both sides prot→lig is the lower of the two (RnP Boltz-2 rows
0.74 vs 0.98; our dev_7H1H 0.79 vs 0.99), which is consistent with that reading but does not prove it.

Usage (from openbind-zika/):
  .venv/bin/python -I scripts/pose_features.py predictions/<run> [SMILES.csv]
  .venv/bin/python -I scripts/pose_features.py --cross predictions/<run_a> predictions/<run_b>
"""
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from posebusters import PoseBusters
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolAlign

RDLogger.DisableLog("rdApp.*")
ROOT = Path(__file__).resolve().parents[1]
CHALLENGE_CSV = ROOT / "data/raw/openbind-blind-challenge-1-TEST-BLINDED.csv"
POCKET_A = 8.0
JSON_FIELDS = ["confidence_score", "ptm", "iptm", "ligand_iptm", "protein_iptm", "complex_plddt",
               "complex_iplddt", "complex_pde", "complex_ipde"]
PB_FIELDS = {"most_extreme_relative_distance_protein": "rel_min_dist_protein",
             "num_pairwise_clashes_protein": "n_clashes_protein",
             "volume_overlap_protein": "volume_overlap_protein",
             "energy_ratio": "energy_ratio",
             "shortest_bond_relative_length": "shortest_bond_rel",
             "longest_bond_relative_length": "longest_bond_rel",
             "most_extreme_relative_angle": "extreme_angle_rel",
             "shortest_noncovalent_relative_distance": "shortest_noncov_rel"}


def read_protein(path: Path) -> pd.DataFrame:
    rows = [(l[21], int(l[22:26]), l[12:16].strip(), float(l[30:38]), float(l[38:46]), float(l[46:54]), l[76:78].strip())
            for l in path.read_text().splitlines() if l.startswith("ATOM")]
    return pd.DataFrame(rows, columns=["chain", "resi", "atom", "x", "y", "z", "el"])


class Sample:
    """One pose: ligand mol (bond orders from SMILES), protein atoms, pocket residues."""

    def __init__(self, lig_sdf: Path, prot_pdb: Path):
        self.lig = Chem.MolFromMolFile(str(lig_sdf))
        self.prot = read_protein(prot_pdb)
        heavy = self.prot[self.prot.el != "H"]
        lx = self.lig.GetConformer().GetPositions()
        d = np.linalg.norm(heavy[["x", "y", "z"]].to_numpy()[:, None, :] - lx[None, :, :], axis=2).min(axis=1)
        self.pocket = set(map(tuple, heavy.loc[d < POCKET_A, ["chain", "resi"]].drop_duplicates().to_numpy()))
        ca = self.prot[self.prot.atom == "CA"]
        self.ca = {(c, r): xyz for c, r, xyz in zip(ca.chain, ca.resi, ca[["x", "y", "z"]].to_numpy())}


def kabsch(p: np.ndarray, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Rotation r and translation t minimising |(q @ r + t) - p|."""
    pc, qc = p.mean(0), q.mean(0)
    u, _, vt = np.linalg.svd((q - qc).T @ (p - pc))
    s = np.diag([1, 1, np.sign(np.linalg.det(u @ vt))])
    r = u @ s @ vt
    return r, pc - qc @ r


def pair_rmsd(a: Sample, b: Sample) -> float:
    keys = sorted(k for k in a.pocket | b.pocket if k in a.ca and k in b.ca)
    r, t = kabsch(np.array([a.ca[k] for k in keys]), np.array([b.ca[k] for k in keys]))
    moved = Chem.Mol(b.lig)
    conf = moved.GetConformer()
    for i, xyz in enumerate(conf.GetPositions() @ r + t):
        conf.SetAtomPosition(i, xyz.tolist())
    try:
        return float(rdMolAlign.CalcRMS(moved, a.lig, maxMatches=10000))
    except RuntimeError:  # bond orders differ between the two poses' SDFs: fall back to element-only graphs
        from rnp_structure_features import skeleton
        try:
            return float(rdMolAlign.CalcRMS(skeleton(moved), skeleton(a.lig), maxMatches=10000))
        except RuntimeError:
            return float("nan")  # callers treat NaN as "no agreement"


def confidence_features(pred_dir: Path, name: str, k: int, n_lig: int, pocket_tokens: list[int]) -> dict:
    conf = json.loads((pred_dir / f"confidence_{name}_model_{k}.json").read_text())
    out = {f: conf[f] for f in JSON_FIELDS}
    pc = conf["pair_chains_iptm"]
    lig = str(len(pc) - 1)
    prot = [c for c in pc if c != lig]
    pl, lp = [pc[p][lig] for p in prot], [pc[lig][p] for p in prot]
    out |= {"prot_lig_iptm_avg": np.mean(pl), "prot_lig_iptm_min": min(pl), "prot_lig_iptm_max": max(pl),
            "lig_prot_iptm_avg": np.mean(lp), "lig_prot_iptm_min": min(lp), "lig_prot_iptm_max": max(lp)}
    plddt = np.load(pred_dir / f"plddt_{name}_model_{k}.npz")["plddt"]
    pae = np.load(pred_dir / f"pae_{name}_model_{k}.npz")["pae"]
    lig_tok = list(range(len(plddt) - n_lig, len(plddt)))
    out["lig_plddt"] = float(plddt[lig_tok].mean())
    out["pae_lig_pocket"] = float(pae[np.ix_(lig_tok, pocket_tokens)].mean()) if pocket_tokens else np.nan
    out["pae_pocket_lig"] = float(pae[np.ix_(pocket_tokens, lig_tok)].mean()) if pocket_tokens else np.nan
    return out


def resolve(arg: str) -> Path:
    return Path(arg) if Path(arg).is_absolute() else ROOT / arg


def samples_of(run: Path, name: str) -> dict[int, Sample]:
    pb_dir = run / "_posebusters"
    ks = sorted(int(p.stem.split("_model_")[1].split("_")[0]) for p in pb_dir.glob(f"{name}_model_*_lig.sdf"))
    return {k: Sample(pb_dir / f"{name}_model_{k}_lig.sdf", pb_dir / f"{name}_model_{k}_prot.pdb") for k in ks}


def cross(run_a: Path, run_b: Path) -> None:
    names = lambda r: {p.name.split("_model_")[0] for p in (r / "_posebusters").glob("*_lig.sdf")}
    rows = []
    for name in sorted(names(run_a) & names(run_b)):
        sa, sb = samples_of(run_a, name), samples_of(run_b, name)
        rows += [{"Molecule_Name": name, "sample_a": i, "sample_b": j, "rmsd": pair_rmsd(a, b)}
                 for i, a in sa.items() for j, b in sb.items()]
    out = run_a / f"pairwise_rmsd_cross_{run_b.name}.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"wrote {len(rows)} cross pairs to {out}")


def main() -> None:
    if sys.argv[1] == "--cross":
        return cross(resolve(sys.argv[2]), resolve(sys.argv[3]))
    run = resolve(sys.argv[1])
    smiles_of = pd.read_csv(sys.argv[2] if len(sys.argv) > 2 else CHALLENGE_CSV).set_index("Molecule_Name")["SMILES"]
    pb_dir = run / "_posebusters"
    pred_dirs = {p.name: p for p in run.glob("**/boltz_results_*/predictions/*") if p.is_dir()}
    buster = PoseBusters(config="dock")
    feats, pairs = [], []
    for name in sorted(pred_dirs):
        if name not in smiles_of.index:
            continue
        ks = sorted(int(p.stem.rsplit("_", 1)[1]) for p in pred_dirs[name].glob(f"{name}_model_*.pdb"))
        samples = {k: Sample(pb_dir / f"{name}_model_{k}_lig.sdf", pb_dir / f"{name}_model_{k}_prot.pdb") for k in ks}
        for k, s in samples.items():
            n_lig = s.lig.GetNumAtoms()
            # token index of residue (chain, resi): protein chains in file order, one token per residue
            order = s.prot[["chain", "resi"]].drop_duplicates().apply(tuple, axis=1).tolist()
            tok = {key: i for i, key in enumerate(order)}
            row = {"Molecule_Name": name, "sample": k, "n_pocket_res": len(s.pocket)}
            row |= confidence_features(pred_dirs[name], name, k, n_lig, sorted(tok[p] for p in s.pocket))
            rep = buster.bust([pb_dir / f"{name}_model_{k}_lig.sdf"], None, pb_dir / f"{name}_model_{k}_prot.pdb",
                              full_report=True).iloc[0]
            row |= {new: rep.get(old, np.nan) for old, new in PB_FIELDS.items()}
            feats.append(row)
        for i, j in combinations(ks, 2):
            pairs.append({"Molecule_Name": name, "sample_i": i, "sample_j": j, "rmsd": pair_rmsd(samples[i], samples[j])})
        print(f"{name}: {len(ks)} samples", flush=True)
    pd.DataFrame(feats).to_csv(run / "pose_features.csv", index=False)
    pd.DataFrame(pairs).to_csv(run / "pairwise_rmsd.csv", index=False)
    print(f"wrote {len(feats)} pose rows and {len(pairs)} pairs to {run}")


if __name__ == "__main__":
    main()
