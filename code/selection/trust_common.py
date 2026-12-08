"""Shared pieces for the trust table (step 3): feature allow-lists, Runs N' Poses exclusions, ligand descriptors,
pose clustering and the cluster bootstrap. Imported by trust_table.py and trust_baselines.py.

Feature columns are named f_<name> and come only from the allow-lists below (allow-list, never deny-list).
Everything else in a table is an id (id_*), a label (y_*, lab_*) or the PoseBusters gate (pb_pass).
"""
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdMolDescriptors
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

RDLogger.DisableLog("rdApp.*")
ROOT = Path(__file__).resolve().parents[1]
RNP = ROOT / "data/external/runs_n_poses"
TRUST = ROOT / "data/trust"

# Success gates (challenge): BiSyRMSD < 1.5 A and lDDT-PLI > 0.8; PoseBusters is a computable filter.
RMSD_CUT, LDDT_CUT = 1.5, 0.8
AGREE_A = 2.0  # agreement / clustering radius, symmetry-aware ligand RMSD after pocket superposition

# Allow-lists
# Self-confidence shared with Runs N' Poses (stage 1 trainable).
SHARED_CONF = ["ranking_score", "prot_lig_iptm_avg", "prot_lig_iptm_min", "prot_lig_iptm_max",
               "lig_prot_iptm_avg", "lig_prot_iptm_min", "lig_prot_iptm_max"]
# Boltz-only confidence and physics (stage 2 only; not in RnP).
BOLTZ_CONF = ["ptm", "iptm", "ligand_iptm", "protein_iptm", "complex_plddt", "complex_iplddt", "complex_pde",
              "complex_ipde", "lig_plddt", "pae_lig_pocket", "pae_pocket_lig", "n_pocket_res"]
PHYSICS = ["rel_min_dist_protein", "n_clashes_protein", "volume_overlap_protein", "energy_ratio",
           "shortest_bond_rel", "longest_bond_rel", "extreme_angle_rel", "shortest_noncov_rel"]
# Within-compound relative; computed per pool from ranking_score.
RELATIVE = ["conf_rank", "conf_gap_to_best", "conf_z"]
# Agreement within the pool (needs structures: Zika only for now; RnP structures not downloaded).
AGREEMENT = ["agree_frac", "mean_rmsd_others", "is_medoid", "cluster_frac", "cluster_frac_pb", "n_clusters"]
LIGAND = ["hvy", "rotb", "rings", "arom_rings", "charge", "stereo", "tpsa", "fragment"]

RNP_FEATURES = SHARED_CONF + RELATIVE + LIGAND
ZIKA_FEATURES = SHARED_CONF + BOLTZ_CONF + PHYSICS + RELATIVE + AGREEMENT + LIGAND

# Runs N' Poses exclusions, enforced here
# 7h1j = dev_7H1J itself; 7g90 carries ZA9 = dev_7H2G's ligand. RCSB sequence search at >=30% identity to NS2B and
# NS3 (2026-10-20) found no other RnP system; re-run that search if RnP or the dev set changes.
RNP_EXCLUDE_SYSTEMS = {"7h1j__1__1.B__1.E", "7g90__1__1.A__1.C"}
RNP_GENERATORS = {  # file -> training cutoff; AF3 is never loaded. Chai-1: RnP ran v0.5.1, Apache-2.0 code and weights.
    # RFAA (BSD) not added: weak in RnP, cutoff unverified
    "boltz2": "2023-06-01", "protenix": "2021-09-30", "boltz1x": "2021-09-30", "boltz": "2021-09-30",
    "chai": "2021-01-12"}


def conn_key(smiles: str) -> str | None:
    m = Chem.MolFromSmiles(smiles)
    return Chem.MolToInchiKey(m).split("-")[0] if m is not None else None


def protected_conn_keys() -> set[str]:
    """Connectivity keys of every dev (all 140, both splits) and blind ligand: RnP rows with these are dropped."""
    dev = pd.read_csv(ROOT / "data/devset/devset.csv").SMILES
    blind = pd.read_csv(ROOT / "data/raw/openbind-blind-challenge-1-TEST-BLINDED.csv").SMILES
    return {k for k in map(conn_key, pd.concat([dev, blind])) if k}


def ligand_descriptors(smiles: str) -> dict:
    m = Chem.MolFromSmiles(smiles)
    hvy = m.GetNumHeavyAtoms()
    return {"hvy": hvy, "rotb": rdMolDescriptors.CalcNumRotatableBonds(m), "rings": rdMolDescriptors.CalcNumRings(m),
            "arom_rings": rdMolDescriptors.CalcNumAromaticRings(m), "charge": Chem.GetFormalCharge(m),
            "stereo": len(Chem.FindMolChiralCenters(m, includeUnassigned=True, useLegacyImplementation=False)),
            "tpsa": Descriptors.TPSA(m), "fragment": int(hvy <= 16)}


def relative_conf(df: pd.DataFrame, by: list[str], col: str = "f_ranking_score") -> pd.DataFrame:
    g = df.groupby(by)[col]
    df["f_conf_rank"] = g.rank(ascending=False, method="min")
    df["f_conf_gap_to_best"] = g.transform("max") - df[col]
    sd = g.transform("std").replace(0, np.nan)
    df["f_conf_z"] = ((df[col] - g.transform("mean")) / sd).fillna(0.0)
    return df


def clusters(d: np.ndarray, radius: float = AGREE_A) -> np.ndarray:
    """Single-linkage clusters on a square distance matrix (cluster ids 1..k)."""
    if len(d) == 1:
        return np.array([1])
    return fcluster(linkage(squareform(d, checks=False), "single"), t=radius, criterion="distance")


def cluster_bootstrap(units: pd.DataFrame, stat, cluster_col: str = "id_cluster", n: int = 2000, seed: int = 0):
    """Percentile CI of stat(units) resampling ligand clusters with replacement. stat returns a float."""
    rng = np.random.default_rng(seed)
    groups = {c: g for c, g in units.groupby(cluster_col)}
    keys = list(groups)
    vals = []
    for _ in range(n):
        pick = rng.choice(len(keys), len(keys), replace=True)
        vals.append(stat(pd.concat([groups[keys[i]] for i in pick])))
    return float(np.nanpercentile(vals, 2.5)), float(np.nanpercentile(vals, 97.5))
