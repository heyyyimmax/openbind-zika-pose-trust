"""Label-free picks for PREREG-fragselect-2026-11-25: ARM CONF (the registered confidence pick) and ARM MASS (consensus-mass pick) for the
fine-tuned fragment samples.  READS NO LABEL, NO REFERENCE STRUCTURE, NO SCORE TABLE.

  .venv/bin/python -I scripts/fragselect_picks.py             # writes data/fragselect/* (refuses to overwrite anything)
  .venv/bin/python -I scripts/fragselect_picks.py --selftest  # synthetic checks only, writes nothing

What it reads (all label-free):
  - sample coordinates (flat PDBs: protein chains A = NS2B, B = NS3, ligand chain C, residue LIG, atoms in SMILES heavy-atom order) and the
    confidence json of every sample, under predictions/{ftpilot_phaseD_FT_flat, ftpilot_ftclean_FT_flat, fragblind_ft/ftpilot_fragblind_flat} and the
    base-draw controls ftpilot_phaseD_B15_flat and ftpilot_ftclean_B15_flat;
  - posebusters_samples.csv (PoseBusters in 'redock' mode against a SMILES-built reference: scripts/select_boltz_samples.py) and sample_map.csv
    and selection_summary.csv of each run (the registered rule's own output); NEVER scores_ost.csv or score.txt (they hold the labels);
  - SMILES and ids: data/devset/devset.csv (only the columns Molecule_Name, SMILES, hvy, cluster, split), data/cleanset/ligands.csv,
    data/raw/openbind-blind-challenge-1-TEST-BLINDED.csv, data/finetune/fragblind_names.txt; frozen blind picks data/finetune/fragblind_picks_2026-11-04.csv
    and data/forecast/freshzip_2026-11-07b/picks_2026-11-07b.csv (picks, no outcome).

DEFINITIONS (fixed here and in the registration before anything was computed; no tuning, no outcome was available):
  ARM CONF  = among the PoseBusters-passing samples of a compound, the one with the highest confidence (Protenix ranking score); ties go to the lowest
              seed, then the lowest sample index; if no sample passes, the same rule over all 15 samples (this is the fallback of ftclean_report.pick;
              a failing pick can never be right under the lenient label, so the arm and its fallback are the same for both arms).
  ARM MASS  = the consensus-mass pick.  Pairwise distance between two samples i, j of the SAME compound = heavy-atom ligand RMSD after superposing
              the pocket of j onto the pocket of i (Kabsch on the C-alpha atoms of the NS3 residues, chain B, that have any atom within 10.0 A of any
              ligand heavy atom of any PoseBusters-passing sample of the compound), minimised over the automorphisms of the element-labelled heavy-atom
              connectivity graph (bond orders and charges ignored, so carboxylate, nitro, guanidinium oxygens and ring flips are symmetry-equivalent).
              The mass of a passing sample = the number of OTHER passing samples of the compound with distance < 1.5 A (strict).  ARM MASS picks the
              passing sample of largest mass; ties go to the higher confidence, then the lowest seed, then the lowest sample index.  If fewer than
              3 samples pass, the arm falls back to ARM CONF.
Radius 1.5 A is the success cut of the challenge (BiSyRMSD < 1.5 A); no other
radius and no other pocket definition is used for any decision.  A label-free radius sensitivity (1.0 and 2.0 A) is written to
data/fragselect/radius_sensitivity.csv for information only.
"""
import hashlib
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from scipy.spatial.distance import cdist

RDLogger.DisableLog("rdApp.*")
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/fragselect"
RADIUS = 1.5
POCKET_CUT = 10.0
MIN_PASS = 3
POCKET_CHAIN = "B"
SENS_RADII = (1.0, 2.0)
MAX_AUTOS = 100000

CLEAN13 = ["7IAQ", "7IAR", "7IAS", "7IAT", "7IAU", "7IAV", "7IAW", "7IAX", "7IAZ", "7IB1", "7IB7", "9QS2", "9QSP"]  # PREREG-ftclean-2026-11-19 text
RUNS = {  # population -> (run folder, tag of the boltz_results_* folder, expected seeds)
    "holdout28": ("predictions/ftpilot_phaseD_FT_flat", "phaseD_FT", (101, 102, 103)),
    "clean13": ("predictions/ftpilot_ftclean_FT_flat", "ftclean_FT", (101, 102, 103)),
    "blind67": ("predictions/fragblind_ft/ftpilot_fragblind_flat", "fragblind", (101, 102, 103)),
    "holdout28_b15": ("predictions/ftpilot_phaseD_B15_flat", "phaseD_B15", (103, 104, 105)),
    "clean13_b15": ("predictions/ftpilot_ftclean_B15_flat", "ftclean_B15", (103, 104, 105)),
}
NEVER_OPEN = ("scores_ost.csv", "score.txt")  # label-carrying files: this script must not touch them
LOG: list = []


def say(msg: str) -> None:
    print(msg)
    LOG.append(msg)


def guard(p) -> Path:
    """Every file this script opens goes through here: the label-carrying score tables are refused by name."""
    assert Path(p).name not in NEVER_OPEN, f"{p}: label-carrying file; this script never opens it"
    return Path(p)


def sha(p) -> str:
    return hashlib.sha256(guard(p).read_bytes()).hexdigest()


# geometry
def kabsch(P: np.ndarray, Q: np.ndarray):
    """Rotation R and translation t such that (Q @ R.T + t) best fits P (least squares, proper rotation)."""
    pc, qc = P.mean(0), Q.mean(0)
    H = (Q - qc).T @ (P - pc)
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    D = np.diag([1.0, 1.0, d])
    R = Vt.T @ D @ U.T
    return R, pc - R @ qc


def automorphisms(smiles: str) -> tuple:
    """All automorphisms of the element-labelled heavy-atom graph (bond orders, aromaticity, charges, stereo ignored). Row = permutation: atom k of one
    pose is matched with atom perm[k] of the other."""
    mol = Chem.MolFromSmiles(smiles)
    assert mol is not None, f"unparsable SMILES {smiles}"
    q = Chem.RWMol(mol)
    for b in q.GetBonds():
        b.SetBondType(Chem.BondType.SINGLE)
        b.SetIsAromatic(False)
    for a in q.GetAtoms():
        a.SetIsAromatic(False)
        a.SetFormalCharge(0)
        a.SetNumExplicitHs(0)
        a.SetNoImplicit(True)
        a.SetChiralTag(Chem.ChiralType.CHI_UNSPECIFIED)
    q.UpdatePropertyCache(strict=False)
    Chem.FastFindRings(q)
    m = q.GetMol()
    ms = m.GetSubstructMatches(m, uniquify=False, useChirality=False, maxMatches=MAX_AUTOS)
    assert 0 < len(ms) < MAX_AUTOS, f"automorphism count {len(ms)} out of range for {smiles}"
    return np.array(ms, dtype=int), [a.GetSymbol() for a in mol.GetAtoms()]


def sym_rmsd(A: np.ndarray, B: np.ndarray, perms: np.ndarray) -> float:
    """min over automorphisms of the heavy-atom RMSD between ligand coordinates A and B (both n x 3, same frame)."""
    diff = A[None, :, :] - B[perms]  # (n_perm, n_atoms, 3)
    return float(np.sqrt((diff ** 2).sum(-1).mean(-1).min()))


def pair_rmsd(pi: dict, pj: dict, pocket: list, perms: np.ndarray) -> float:
    """Superpose the pocket C-alpha atoms of j onto i, then symmetry-aware ligand RMSD."""
    P = np.array([pi["ca"][r] for r in pocket])
    Q = np.array([pj["ca"][r] for r in pocket])
    R, t = kabsch(P, Q)
    return sym_rmsd(pi["lig"], pj["lig"] @ R.T + t, perms)


def parse_pdb(path: Path) -> dict:
    """Protein heavy-atom coordinates per chain/residue, C-alpha of the pocket chain, ligand chain C (residue LIG) heavy atoms in file order."""
    lig, lig_el, ca, prot = [], [], {}, []
    for ln in guard(path).read_text().splitlines():
        if ln.startswith("ATOM"):
            el = ln[76:78].strip().upper() or ln[12:16].strip()[0]
            if el == "H":
                continue
            ch, rid = ln[21], (ln[21], int(ln[22:26]))
            xyz = (float(ln[30:38]), float(ln[38:46]), float(ln[46:54]))
            prot.append((ch, int(ln[22:26]), xyz))
            if ch == POCKET_CHAIN and ln[12:16].strip() == "CA":
                ca[rid] = xyz
        elif ln.startswith("HETATM") and ln[17:20] == "LIG":
            el = ln[76:78].strip().upper()
            lig.append((float(ln[30:38]), float(ln[38:46]), float(ln[46:54])))
            lig_el.append(el)
    assert lig and ca, f"{path}: no ligand or no pocket-chain C-alpha atoms"
    pa = np.array([p[2] for p in prot if p[0] == POCKET_CHAIN])
    pr = [(p[0], p[1]) for p in prot if p[0] == POCKET_CHAIN]
    return {"lig": np.array(lig), "lig_el": lig_el, "ca": {k: np.array(v) for k, v in ca.items()}, "pocket_xyz": pa, "pocket_res": pr}


def pocket_residues(parsed: list) -> list:
    """NS3 residues with any atom within POCKET_CUT of any ligand heavy atom in any of the given (passing) samples; only residues with a C-alpha in all."""
    res = set()
    for p in parsed:
        d = cdist(p["lig"], p["pocket_xyz"]).min(0)
        res |= {p["pocket_res"][i] for i in np.where(d <= POCKET_CUT)[0]}
    keep = sorted(r for r in res if all(r in p["ca"] for p in parsed))
    assert len(keep) >= 10, f"only {len(keep)} pocket C-alpha atoms common to all samples"
    return keep


# picks
def conf_pick(rows: list) -> dict:
    """rows: dicts with sample, seed, conf, pb (bool). Registered rule."""
    pool = [r for r in rows if r["pb"]] or rows
    return sorted(pool, key=lambda r: (-r["conf"], r["seed"], r["sample"]))[0]


def mass_counts(dist: dict, passing: list, radius: float) -> dict:
    """dist[(a, b)] with a < b = pairwise distance; passing = list of sample ids. Returns sample -> number of OTHER passing samples strictly within radius."""
    cnt = {s: 0 for s in passing}
    for a, b in combinations(sorted(passing), 2):
        if dist[(a, b)] < radius:
            cnt[a] += 1
            cnt[b] += 1
    return cnt


def mass_pick(rows: list, cnt: dict) -> tuple:
    """(pick row, fallback flag). Fewer than MIN_PASS passing samples: ARM CONF."""
    passing = [r for r in rows if r["pb"]]
    if len(passing) < MIN_PASS:
        return conf_pick(rows), True
    return sorted(passing, key=lambda r: (-cnt[r["sample"]], -r["conf"], r["seed"], r["sample"]))[0], False


def compound_table(name: str, smiles: str, run_dir: Path, tag: str, pb: pd.DataFrame, smap: pd.DataFrame, seeds: tuple):
    """All label-free facts of one compound: sample rows, distance matrix over passing samples, picks at RADIUS and at the sensitivity radii."""
    d = run_dir / f"boltz_results_{tag}" / "predictions" / name
    perms, elems = automorphisms(smiles)
    pbm = pb[pb.Molecule_Name == name].merge(smap[smap.Molecule_Name == name], on=["Molecule_Name", "sample"], validate="1:1")
    assert len(pbm) == 15 and sorted(pbm["sample"]) == list(range(15)), f"{name}: expected 15 samples, got {sorted(pbm['sample'])}"
    assert sorted(pbm.seed.unique()) == sorted(seeds), f"{name}: seeds {sorted(pbm.seed.unique())} != {seeds}"
    rows, parsed, filehash = [], {}, []
    for r in pbm.sort_values("sample").itertuples():
        pdb, js = d / f"{name}_model_{r.sample}.pdb", d / f"confidence_{name}_model_{r.sample}.json"
        conf = json.loads(js.read_text())["confidence_score"]
        assert abs(conf - r.confidence) < 1e-6, f"{name} sample {r.sample}: json confidence {conf} != PB table {r.confidence}"
        p = parse_pdb(pdb)
        assert p["lig_el"] == [e.upper() for e in elems], f"{name} sample {r.sample}: ligand atoms differ from the SMILES heavy-atom order"
        parsed[int(r.sample)] = p
        rows.append({"sample": int(r.sample), "seed": int(r.seed), "k": int(r.k), "conf": float(r.confidence), "pb": bool(r.pb_pass)})
        filehash += [sha(pdb), sha(js)]
    passing = [r["sample"] for r in rows if r["pb"]]
    dist, pocket = {}, []
    if len(passing) >= 2:
        pocket = pocket_residues([parsed[s] for s in passing])
        for a, b in combinations(sorted(passing), 2):
            dist[(a, b)] = pair_rmsd(parsed[a], parsed[b], pocket, perms)
    out = {"rows": rows, "dist": dist, "n_pocket_ca": len(pocket), "n_autos": len(perms), "n_pass": len(passing),
           "inputs_sha256": hashlib.sha256((name + "".join(filehash) + pbm.to_csv(index=False)).encode()).hexdigest()}
    cp = conf_pick(rows)
    out["conf"] = cp
    for rad in (RADIUS,) + SENS_RADII:
        cnt = mass_counts(dist, passing, rad) if len(passing) >= MIN_PASS else {}
        mp, fb = mass_pick(rows, cnt)
        out[rad] = {"cnt": cnt, "pick": mp, "fallback": fb}
    return out


def pick_row(name, pop, cluster, ct, extra=None):
    cp, m = ct["conf"], ct[RADIUS]
    mp, cnt = m["pick"], m["cnt"]
    mx = max(cnt.values()) if cnt else np.nan
    row = {"Molecule_Name": name, "population": pop, "cluster_id": cluster, "n_samples": 15, "n_pass": ct["n_pass"],
           "conf_sample": cp["sample"], "conf_seed": cp["seed"], "conf_k": cp["k"], "conf_confidence": cp["conf"], "conf_pb_pass": cp["pb"],
           "mass_sample": mp["sample"], "mass_seed": mp["seed"], "mass_k": mp["k"], "mass_confidence": mp["conf"], "mass_pb_pass": mp["pb"],
           "mass_count_of_mass_pick": cnt.get(mp["sample"], np.nan) if not m["fallback"] else np.nan,
           "mass_count_of_conf_pick": cnt.get(cp["sample"], np.nan) if cnt else np.nan,
           "max_mass": mx, "n_tied_at_max": sum(1 for v in cnt.values() if v == mx) if cnt else 0,
           "fallback_to_conf": m["fallback"], "same_pick": mp["sample"] == cp["sample"], "n_pocket_ca": ct["n_pocket_ca"], "n_automorphisms": ct["n_autos"],
           "inputs_sha256": ct["inputs_sha256"]}
    row.update(extra or {})
    return row


def sample_rows(name, pop, ct):
    cnt = ct[RADIUS]["cnt"]
    return [{"Molecule_Name": name, "population": pop, "sample": r["sample"], "seed": r["seed"], "k": r["k"], "confidence": r["conf"], "pb_pass": r["pb"],
             "mass_count": cnt.get(r["sample"], np.nan) if r["pb"] else np.nan, "is_conf_pick": r["sample"] == ct["conf"]["sample"],
             "is_mass_pick": r["sample"] == ct[RADIUS]["pick"]["sample"]} for r in ct["rows"]]


# inputs
def load_inputs():
    dev = pd.read_csv(ROOT / "data/devset/devset.csv", usecols=["Molecule_Name", "SMILES", "hvy", "cluster", "split"]).set_index("Molecule_Name")
    hold = dev[(dev.split == "holdout") & (dev.hvy <= 16)]
    assert len(hold) == 28, f"{len(hold)} held-out fragments, expected 28"
    lig = pd.read_csv(ROOT / "data/cleanset/ligands.csv", usecols=["Molecule_Name", "SMILES"]).set_index("Molecule_Name")
    clean = [f"clean_{x}" for x in CLEAN13]
    assert all(n in lig.index for n in clean)
    blind_names = (ROOT / "data/finetune/fragblind_names.txt").read_text().split()
    assert len(blind_names) == 67
    chal = pd.read_csv(ROOT / "data/raw/openbind-blind-challenge-1-TEST-BLINDED.csv", usecols=["Molecule_Name", "SMILES"]).set_index("Molecule_Name")
    pops = {
        "holdout28": [(n, hold.SMILES[n], f"dev_cluster_{int(hold.cluster[n])}") for n in hold.index],
        "clean13": [(n, lig.SMILES[n], n) for n in clean],  # ftclean convention: each entry is its own cluster
        "blind67": [(n, chal.SMILES[n], n) for n in blind_names],
    }
    files = [ROOT / "data/devset/devset.csv", ROOT / "data/cleanset/ligands.csv", ROOT / "data/raw/openbind-blind-challenge-1-TEST-BLINDED.csv",
             ROOT / "data/finetune/fragblind_names.txt", ROOT / "data/finetune/fragblind_picks_2026-11-04.csv",
             ROOT / "data/forecast/freshzip_2026-11-07b/picks_2026-11-07b.csv"]
    return pops, files


def load_run_tables(key):
    d = ROOT / RUNS[key][0]
    pb = pd.read_csv(guard(d / "posebusters_samples.csv"))  # label-free
    assert pb.pb_pass.dtype == bool, f"{key}: pb_pass is not a clean boolean column"
    n_err = int(pb.pb_failed_checks.fillna("").str.contains("error:").sum())
    # blind67 carries one PoseBusters exception counted as a fail (PREREG-fragft Deviation 1: one sample of one compound); every other run must have none
    assert n_err == (1 if key == "blind67" else 0), f"{key}: {n_err} PoseBusters exception rows"
    smap = pd.read_csv(guard(d / "sample_map.csv"))
    sel = pd.read_csv(guard(d / "selection_summary.csv"))
    return d, pb, smap, sel, [d / "posebusters_samples.csv", d / "sample_map.csv", d / "selection_summary.csv"]


def merge_clusters(names, clusters, smiles):
    """Label-free check of the cluster map: Butina-style rule at Morgan r2 (2048 bits) Tanimoto >= 0.6 among the 41; returns the list of pairs at or above it."""
    from rdkit import DataStructs
    from rdkit.Chem import rdFingerprintGenerator
    g = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    fp = [g.GetFingerprint(Chem.MolFromSmiles(s)) for s in smiles]
    pairs = [(names[i], names[j], DataStructs.TanimotoSimilarity(fp[i], fp[j])) for i in range(len(fp)) for j in range(i)]
    return sorted(pairs, key=lambda t: -t[2])


def main():
    if OUT.exists() and any(OUT.iterdir()):
        sys.exit(f"{OUT} is not empty; the freeze is written once")
    pops, extra_files = load_inputs()
    input_hashes = {str(p.relative_to(ROOT)): sha(p) for p in extra_files}
    results, sample_tabs, picks = {}, [], {}
    for key in RUNS:
        pop = key.replace("_b15", "")
        names = pops[pop]
        d, pb, smap, sel, tabfiles = load_run_tables(key)
        input_hashes.update({str(p.relative_to(ROOT)): sha(p) for p in tabfiles})
        rows, srows = [], []
        for name, smi, clu in names:
            ct = compound_table(name, smi, d, RUNS[key][1], pb, smap, RUNS[key][2])
            results[(key, name)] = ct
            rows.append(pick_row(name, key, clu, ct))
            srows += sample_rows(name, key, ct)
            s = sel[sel.id == name].iloc[0]  # the registered rule's own output (select_boltz_samples.py): chosen_sample, rounded confidence
            assert int(s.chosen_sample) == ct["conf"]["sample"], f"{key} {name}: ARM CONF sample {ct['conf']['sample']} != selection_summary {int(s.chosen_sample)}"
            assert abs(float(s.confidence) - ct["conf"]["conf"]) < 6e-5 and int(s.n_passing) == ct["n_pass"], f"{key} {name}: confidence or pass count differ from selection_summary"
        picks[key] = pd.DataFrame(rows)
        # the registered pick function of the clean-set readout (scripts/ftclean_report.py pick(), imported, fed a label-free frame) must agree on every compound
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import ftclean_report as fcr  # noqa: E402  (module level reads nothing)
        frame = pb[pb.Molecule_Name.isin([n for n, _, _ in names])].merge(smap, on=["Molecule_Name", "sample"], validate="1:1")
        ref = fcr.pick(frame)
        mine = picks[key].set_index("Molecule_Name")
        assert all(int(ref.loc[n, "sample"]) == int(mine.conf_sample[n]) for n in mine.index) and len(ref) == len(mine), f"{key}: ARM CONF differs from ftclean_report.pick"
        sample_tabs.append(pd.DataFrame(srows))
        say(f"{key}: {len(rows)} compounds; ARM CONF reproduces selection_summary.csv and ftclean_report.pick on all; n_pass>=3 for {int((picks[key].n_pass >= MIN_PASS).sum())}; "
              f"same pick for {int(picks[key].same_pick.sum())}")
    # --- blind: ARM CONF must reproduce the frozen picks (64 FT + 3 frozen), both files
    bp = picks["blind67"].set_index("Molecule_Name")
    fz = pd.read_csv(ROOT / "data/finetune/fragblind_picks_2026-11-04.csv").set_index("Molecule_Name")
    z7 = pd.read_csv(ROOT / "data/forecast/freshzip_2026-11-07b/picks_2026-11-07b.csv").set_index("Molecule_Name")
    assert set(fz.index) == set(bp.index) and len(fz) == 67
    n_ft = 0
    for n in bp.index:
        if fz.source[n] == "FT":
            n_ft += 1
            assert int(fz.ft_sample[n]) == bp.conf_sample[n] and int(fz.ft_seed[n]) == bp.conf_seed[n] and int(fz.ft_k[n]) == bp.conf_k[n], f"{n}: frozen 4 Nov pick differs"
            assert abs(float(fz.ft_confidence[n]) - bp.conf_confidence[n]) < 6e-5
            assert z7.source[n] == "switched" and z7.gen[n] == "ft" and z7.arm[n] == "FT" and int(z7["sample"][n]) == bp.conf_sample[n] and bool(z7.pb_pass[n]), \
                f"{n}: 7 Nov zip pick differs from ARM CONF"
        else:
            assert bp.n_pass[n] == 0, f"{n}: frozen as 'no passing sample' but {bp.n_pass[n]} samples pass"
            assert z7.source[n] == "frozen" and z7.arm[n] == "R2", f"{n}: 7 Nov zip row is not a frozen R2 pick"
    assert n_ft == 64, f"{n_ft} FT picks, expected 64"
    say(f"blind67: ARM CONF reproduces the frozen picks of 4 Nov and the 7 Nov zip rows: {n_ft} FT picks identical, {67 - n_ft} compounds without a passing sample")
    # --- 41 table
    p41 = pd.concat([picks["holdout28"], picks["clean13"]], ignore_index=True)
    assert len(p41) == 41 and p41.Molecule_Name.is_unique
    p41_b15 = pd.concat([picks["holdout28_b15"], picks["clean13_b15"]], ignore_index=True)
    names41, smi41 = list(p41.Molecule_Name), [s for pop in ("holdout28", "clean13") for _, s, _ in pops[pop]]
    pairs = merge_clusters(names41, list(p41.cluster_id), smi41)
    n_pairs_06 = sum(1 for _, _, t in pairs if t >= 0.6)
    assert n_pairs_06 == 0, f"{n_pairs_06} pairs at Tanimoto >= 0.6 among the 41: the cluster map needs a merge rule that was not registered; stop"
    OUT.mkdir(parents=True, exist_ok=True)
    p41.to_csv(OUT / "picks_41.csv", index=False)
    picks["blind67"].to_csv(OUT / "picks_blind67.csv", index=False)
    p41_b15.to_csv(OUT / "picks_41_b15_control.csv", index=False)
    pd.concat([t[t.population.isin(["holdout28", "clean13"])] for t in sample_tabs], ignore_index=True).to_csv(OUT / "samples_41.csv", index=False)
    pd.concat([t[t.population == "blind67"] for t in sample_tabs], ignore_index=True).to_csv(OUT / "samples_blind67.csv", index=False)
    pd.concat([t[t.population.isin(["holdout28_b15", "clean13_b15"])] for t in sample_tabs], ignore_index=True).to_csv(OUT / "samples_41_b15_control.csv", index=False)
    pd.DataFrame({"item_id": p41.Molecule_Name, "cluster_id": p41.cluster_id, "changed": (~p41.same_pick).astype(int)}).to_csv(OUT / "layout_41.csv", index=False)
    sens = []
    for key in ("holdout28", "clean13", "blind67"):
        for name, _, _ in pops[key.replace("_b15", "")]:
            ct = results[(key, name)]
            r = {"Molecule_Name": name, "population": key, "conf_sample": ct["conf"]["sample"]}
            for rad in (SENS_RADII[0], RADIUS, SENS_RADII[1]):
                r[f"mass_sample_r{rad}"] = ct[rad]["pick"]["sample"]
            sens.append(r)
    pd.DataFrame(sens).to_csv(OUT / "radius_sensitivity.csv", index=False)
    summary = {
        "radius_A": RADIUS, "pocket_cut_A": POCKET_CUT, "pocket_chain": POCKET_CHAIN, "min_pass": MIN_PASS,
        "n41": len(p41), "n_pass_ge3_41": int((p41.n_pass >= MIN_PASS).sum()), "n_pass_zero_41": int((p41.n_pass == 0).sum()),
        "same_pick_41": int(p41.same_pick.sum()), "changed_41": int((~p41.same_pick).sum()),
        "changed_holdout28": int((~picks["holdout28"].same_pick).sum()), "changed_clean13": int((~picks["clean13"].same_pick).sum()),
        "n_clusters_41": int(p41.cluster_id.nunique()), "clusters_with_changed_41": int(p41[~p41.same_pick].cluster_id.nunique()),
        "n_pairs_tanimoto_ge_0.6_among_41": n_pairs_06, "max_tanimoto_among_41": round(pairs[0][2], 3),
        "blind67_n_pass_ge3": int((picks["blind67"].n_pass >= MIN_PASS).sum()), "blind67_same_pick": int(picks["blind67"].same_pick.sum()),
        "blind67_changed": int((~picks["blind67"].same_pick).sum()), "blind67_no_pass": int((picks["blind67"].n_pass == 0).sum()),
        "blind67_changed_among_64_ft_picks": int((~picks["blind67"].same_pick[picks["blind67"].n_pass > 0]).sum()),
        "b15_control_41_changed": int((~p41_b15.same_pick).sum()), "b15_control_41_n_pass_ge3": int((p41_b15.n_pass >= MIN_PASS).sum()),
        "sensitivity_changed_41": {str(rad): int(sum(results[(k, n)][rad]["pick"]["sample"] != results[(k, n)]["conf"]["sample"]
                                                      for k in ("holdout28", "clean13") for n, _, _ in pops[k])) for rad in (SENS_RADII[0], RADIUS, SENS_RADII[1])},
        "sensitivity_same_mass_pick_41_r1.0_vs_r1.5": int(sum(results[(k, n)][1.0]["pick"]["sample"] == results[(k, n)][RADIUS]["pick"]["sample"] for k in ("holdout28", "clean13") for n, _, _ in pops[k])),
        "sensitivity_same_mass_pick_41_r2.0_vs_r1.5": int(sum(results[(k, n)][2.0]["pick"]["sample"] == results[(k, n)][RADIUS]["pick"]["sample"] for k in ("holdout28", "clean13") for n, _, _ in pops[k])),
        "sensitivity_changed_blind67": {str(rad): int(sum(results[("blind67", n)][rad]["pick"]["sample"] != results[("blind67", n)]["conf"]["sample"] for n, _, _ in pops["blind67"]))
                                        for rad in (SENS_RADII[0], RADIUS, SENS_RADII[1])},
        "tie_at_max_41": int((p41.n_tied_at_max > 1).sum()),
        "median_max_mass_41_pass_ge3": float(p41[p41.n_pass >= MIN_PASS].max_mass.median()),
        "cluster_sizes_41": sorted(p41.groupby("cluster_id").size().tolist(), reverse=True),
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1))
    input_hashes["scripts/fragselect_picks.py"] = sha(Path(__file__))
    (OUT / "inputs_sha256.json").write_text(json.dumps(input_hashes, indent=1, sort_keys=True))
    say(json.dumps(summary, indent=1))
    (OUT / "picks_run_log.txt").write_text("\n".join(LOG) + "\n")
    print("wrote", ", ".join(sorted(p.name for p in OUT.iterdir())))


# self-test
def selftest():
    rng = np.random.default_rng(1)
    # kabsch recovers a known rigid motion
    X = rng.normal(size=(30, 3))
    th = 0.7
    Rz = np.array([[np.cos(th), -np.sin(th), 0], [np.sin(th), np.cos(th), 0], [0, 0, 1]])
    Y = X @ Rz.T + np.array([3.0, -2.0, 1.0])
    R, t = kabsch(X, Y)
    assert np.allclose(Y @ R.T + t, X, atol=1e-9) and abs(np.linalg.det(R) - 1) < 1e-9
    # a mirror image is not fitted by a proper rotation (no reflection)
    M = X * np.array([1, 1, -1])
    R2, t2 = kabsch(X, M)
    assert abs(np.linalg.det(R2) - 1) < 1e-9 and np.abs(M @ R2.T + t2 - X).max() > 0.1
    # automorphism counts
    for smi, n in (("CC(=O)[O-]", 2), ("c1ccccc1", 12), ("Cc1ccccc1", 2), ("OC(=O)c1ccc(cc1)C(=O)O", 16), ("N#Cc1ccccc1O", 1), ("CC(C)(C)c1ccccc1", 12)):
        assert len(automorphisms(smi)[0]) == n, (smi, len(automorphisms(smi)[0]))
    # symmetry-aware RMSD: toluene ring flip is 0, a real displacement is not
    perms, _ = automorphisms("Cc1ccccc1")
    A = rng.normal(size=(7, 3)) * 2
    B = A[perms[1]]  # the same pose with the symmetric atoms swapped
    assert sym_rmsd(A, B, perms) < 1e-9
    assert abs(sym_rmsd(A, A + np.array([0.5, 0, 0]), perms) - 0.5) < 1e-9
    # picks: ties and fallbacks
    rows = [{"sample": i, "seed": 101 + i // 5, "k": i % 5, "conf": c, "pb": p} for i, (c, p) in enumerate(
        [(0.9, False), (0.8, True), (0.8, True), (0.7, True), (0.95, False), (0.6, True)])]
    assert conf_pick(rows)["sample"] == 1  # highest-confidence passing; the 0.8 tie goes to the lowest sample
    assert conf_pick([{**r, "pb": False} for r in rows])["sample"] == 4  # none passes: highest confidence overall
    rows2 = [{"sample": 0, "seed": 101, "k": 0, "conf": 0.9, "pb": True}, {"sample": 1, "seed": 101, "k": 1, "conf": 0.8, "pb": True}, {"sample": 2, "seed": 102, "k": 0, "conf": 0.7, "pb": True},
             {"sample": 3, "seed": 102, "k": 1, "conf": 0.99, "pb": True}, {"sample": 4, "seed": 103, "k": 0, "conf": 0.5, "pb": False}]
    # samples 1, 2, 3 form a tight cluster; sample 0 is alone: mass of 1, 2, 3 is 2 each; the tie goes to the highest confidence (sample 3)
    dist = {(a, b): (0.5 if {a, b} <= {1, 2, 3} else 3.0) for a, b in combinations([0, 1, 2, 3], 2)}
    cnt = mass_counts(dist, [0, 1, 2, 3], 1.5)
    assert cnt == {0: 0, 1: 2, 2: 2, 3: 2}
    mp, fb = mass_pick(rows2, cnt)
    assert mp["sample"] == 3 and not fb and conf_pick(rows2)["sample"] == 3
    rows3 = [dict(r) for r in rows2]
    rows3[3]["conf"] = 0.6  # now ARM CONF picks sample 0 but the mass pick is sample 1 (highest confidence in the cluster)
    mp, fb = mass_pick(rows3, cnt)
    assert conf_pick(rows3)["sample"] == 0 and mp["sample"] == 1
    assert mass_pick(rows3[:2], {})[1] is True  # fewer than 3 passing -> fallback to ARM CONF
    # strict radius: a distance exactly at the radius does not count
    assert mass_counts({(0, 1): 1.5}, [0, 1], 1.5) == {0: 0, 1: 0} and mass_counts({(0, 1): 1.4999}, [0, 1], 1.5) == {0: 1, 1: 1}
    # pocket residues need a C-alpha in every passing sample
    lig = np.zeros((3, 3))
    P = {"lig": lig, "pocket_xyz": np.array([[1.0, 0, 0]] * 12), "pocket_res": [("B", i) for i in range(12)], "ca": {("B", i): np.array([float(i), 0, 0]) for i in range(12)}}
    assert len(pocket_residues([P, P])) == 12
    for bad in ("scores_ost.csv", "score.txt"):
        try:
            guard(Path("/x") / bad)
            raise SystemExit("guard did not refuse a label file")
        except AssertionError:
            pass
    assert guard(Path("/x/posebusters_samples.csv")).name == "posebusters_samples.csv"
    print("fragselect_picks self-test: all checks passed (synthetic inputs only)")


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        selftest()
    else:
        main()
