"""Score every Boltz sample of a dev-set run against the references, with the organisers' own scorer.

Runs inside the ost-score image (OpenStructure 2.12.0 + loguru; docker/ost-score/Dockerfile) and calls
tutorial/evaluation's score_single_structure unchanged. Each sample is scored against every reference
copy (data/devset/ref_scoring/<id>__c<k>.pdb), and the best copy is kept with the official ordering
(highest LDDT-PLI, then lowest BiSyRMSD). Scoring failures stay NaN here; the official penalties
(LDDT-PLI 0, BiSyRMSD 20 Å) are applied at analysis time.

Writes <run>/scores_ost.csv: Molecule_Name, sample, n_copies, best_copy, LDDT-PLI, BiSyRMSD, LDDT-LP (official),
and the same columns with a _lenient suffix (see score_lenient: the official chain-mapping check rejects
single-chain binding sites).

Usage (from openbind-zika/):
  docker run --rm --platform linux/amd64 -v "$PWD":/work -w /work --entrypoint ost ost-score:2.12.0 \
    scripts/score_poses.py predictions/devset_tune_plain [more runs...]
"""
import os
import sys
import multiprocessing
from pathlib import Path

import pandas as pd

ROOT = Path.cwd()  # the `ost` launcher runs scripts without __file__; run from openbind-zika/
sys.path.insert(0, str(ROOT / "tutorial"))
from evaluation.evaluate_predictions import score_single_structure  # noqa: E402
from loguru import logger  # noqa: E402

logger.remove()  # the official scorer logs every file; keep only errors
logger.add(sys.stderr, level="ERROR")
REFS = ROOT / "data/devset/ref_scoring"


def score_lenient(model_path: str, ref_path: str) -> dict[str, float]:
    """The official scorer with one change: accept chain mappings that agree wherever both are defined.

    The official check raises "Chain mapping mismatch" when the binding site touches one chain only:
    SCRMSDScorer then maps just that chain ({'B': 'B'}) while LDDTPLIScorer maps both. The reference
    scored against itself returns NaN in that case (found 2026-10-20 on dev_7H2C copies 1-2). The reverse
    also happens, with LDDT-PLI mapping one chain and SCRMSD two. Everything
    else matches tutorial/evaluation/evaluate_predictions.py.
    """
    from ost.mol.alg.ligand_scoring import LDDTPLIScorer, SCRMSDScorer
    from ost.mol.alg.scoring_base import PDBPrep

    model, ref = PDBPrep(model_path, fault_tolerant=True), PDBPrep(ref_path, fault_tolerant=True)
    kw = dict(model=model, target=ref, model_ligands=[model.Select("rname=LIG")],
              target_ligands=[ref.Select("rname=LIG")])
    scrmsd_sc, pli_sc = SCRMSDScorer(**kw), LDDTPLIScorer(**kw)
    results = []
    for i, j in scrmsd_sc.assignment:
        scrmsd_aux, pli_map = scrmsd_sc.aux_matrix[i, j], pli_sc.aux_matrix[i, j]["chain_mapping"]
        scrmsd_map = scrmsd_aux["chain_mapping"]
        inverted = {v: k for k, v in scrmsd_map.items()}
        if not (consistent(scrmsd_map, pli_map) or consistent(inverted, pli_map)):
            raise ValueError(f"Chain mapping mismatch: {scrmsd_map} vs {pli_map}")
        results.append({"LDDT-PLI": pli_sc.score_matrix[i, j], "BiSyRMSD": scrmsd_sc.score_matrix[i, j],
                        "LDDT-LP": scrmsd_aux["lddt_lp"]})
    return min(results, key=lambda r: (-r["LDDT-PLI"], r["BiSyRMSD"])) if results else dict(NAN)


def consistent(a: dict, b: dict) -> bool:
    """True if two chain mappings agree on every chain they both map."""
    return all(b[k] == v for k, v in a.items() if k in b)


NAN = {"LDDT-PLI": float("nan"), "BiSyRMSD": float("nan"), "LDDT-LP": float("nan")}


def best_over_copies(score, name: str, model_path: str) -> dict:
    per_copy = []
    for ref in sorted(REFS.glob(f"{name}__c*.pdb")):
        try:
            s = score(model_path, str(ref))
        except Exception:  # noqa: BLE001 - mirrors the official NaN-on-failure behaviour
            s = dict(NAN)
        per_copy.append({"best_copy": int(ref.stem.rsplit("__c", 1)[1]), **s})
    scored = [c for c in per_copy if c["LDDT-PLI"] == c["LDDT-PLI"]]  # drop NaN copies
    return min(scored, key=lambda c: (-c["LDDT-PLI"], c["BiSyRMSD"])) if scored else {"best_copy": None, **NAN}


def score_sample(task: tuple[str, int, str]) -> dict:
    name, k, model_path = task
    official = best_over_copies(score_single_structure, name, model_path)
    lenient = best_over_copies(score_lenient, name, model_path)
    return {"Molecule_Name": name, "sample": k, "n_copies": len(list(REFS.glob(f"{name}__c*.pdb"))),
            **official, **{f"{c}_lenient": v for c, v in lenient.items()}}


def main() -> None:
    for run in map(Path, sys.argv[1:]):
        tasks = []
        for pred_dir in sorted(p for p in run.glob("**/boltz_results_*/predictions/*") if p.is_dir()):  # **/ covers Modal shard_<k>/
            for pdb in pred_dir.glob(f"{pred_dir.name}_model_*.pdb"):
                tasks.append((pred_dir.name, int(pdb.stem.rsplit("_", 1)[1]), str(pdb)))
        # Holdout lockbox (C54): refuse holdout compounds unless the single opening is declared explicitly.
        split = pd.read_csv(ROOT / "data/devset/devset.csv").set_index("Molecule_Name").split
        held = sorted({t[0] for t in tasks if split.get(t[0]) == "holdout"})
        if held and os.environ.get("OPENBIND_OPEN_HOLDOUT") != "yes-max-approved":
            sys.exit(f"{run}: {len(held)} holdout compounds; refusing to score (set OPENBIND_OPEN_HOLDOUT only at the approved opening)")
        with multiprocessing.get_context("fork").Pool(os.cpu_count()) as pool:  # 3.14 defaults to forkserver
            rows = pool.map(score_sample, sorted(tasks), chunksize=1)
        df = pd.DataFrame(rows).sort_values(["Molecule_Name", "sample"])
        df.to_csv(run / "scores_ost.csv", index=False)
        print(f"{run.name}: {len(df)} samples, {df['LDDT-PLI'].isna().sum()} unscored, "
              f"{((df.BiSyRMSD < 1.5) & (df['LDDT-PLI'] > 0.8)).sum()} pass RMSD+LDDT-PLI; lenient: "
              f"{df['LDDT-PLI_lenient'].isna().sum()} unscored, "
              f"{((df.BiSyRMSD_lenient < 1.5) & (df['LDDT-PLI_lenient'] > 0.8)).sum()} pass")


if __name__ == "__main__":
    main()
