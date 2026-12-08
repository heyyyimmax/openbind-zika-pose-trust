"""Multi-seed Protenix output -> the flat Boltz-style layout our scoring scripts read (PREREG-finetune Deviation 3).

Why a second converter: scripts/protenix_to_boltz_layout.py names files by the per-seed sample index, so with `-s 101,102,103` the
seeds overwrite each other (15 samples silently become 5). Here the samples of one compound are renumbered
    n = seed_index * samples_per_seed + k        (seeds ascending; k = Protenix's sample index within the seed)
and sample_map.csv records (Molecule_Name, sample, seed, k). The per-CIF conversion is the unchanged `convert` of the old converter,
so for one seed the output is byte-identical to it (checked against the frozen protenix_tune run).

Fails loudly (exit 1, after writing everything it could) if any compound, seed or sample is missing or unexpected, if a run folder holds
an ERR directory, or if a run_manifest.json says the run was incomplete: Protenix exits 0 even when single compounds failed.
Never overwrites: OUT_DIR must not exist.

  .venv/bin/python -I scripts/protenix_flatten_multiseed.py OUT_DIR TAG LIGANDS.csv RUN_DIR [RUN_DIR ...] \
      --expect-compounds N --expect-seeds S [--expect-samples 5] [--seed-list 101,102,103] [--names-file FILE]
RUN_DIR = a downloaded Modal output folder (contains <compound>/seed_<s>/predictions/...); several are merged (shards); a compound
may appear in only one of them. OUT_DIR gets boltz_results_TAG/predictions/<compound>/{<compound>_model_<n>.pdb, confidence_*_model_<n>.json}.
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from protenix_to_boltz_layout import convert  # noqa: E402  (unchanged per-CIF converter: LIG chain, CONECT from the SMILES)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out"), ap.add_argument("tag"), ap.add_argument("ligands"), ap.add_argument("runs", nargs="+")
    ap.add_argument("--expect-compounds", type=int, required=True)
    ap.add_argument("--expect-seeds", type=int, required=True)
    ap.add_argument("--expect-samples", type=int, default=5)
    ap.add_argument("--seed-list", help="exact seed numbers expected in every compound folder, e.g. 101,102,103 (checked in addition to the count)")
    ap.add_argument("--names-file", help="exact expected compound set (one name per line), in addition to the count")
    a = ap.parse_args()
    out = Path(a.out)
    assert not out.exists(), f"{out} exists; flattened runs are never overwritten"
    smiles = pd.read_csv(a.ligands).set_index("Molecule_Name").SMILES
    dest = out / f"boltz_results_{a.tag}" / "predictions"
    rows, warnings, problems, seen = [], [], [], {}
    for run in map(Path, a.runs):
        if (run / "ERR").exists() and any((run / "ERR").iterdir()):
            problems.append(f"{run}: ERR folder is not empty: {sorted(p.name for p in (run / 'ERR').iterdir())[:5]}")
        mf = run / "run_manifest.json"
        if mf.exists():
            m = json.loads(mf.read_text())
            if m.get("returncode") not in (0, None):
                problems.append(f"{run}: manifest returncode {m['returncode']}")
            if m.get("checks") and m["checks"].get("missing", 0):
                problems.append(f"{run}: manifest reports {m['checks']['missing']} missing samples")
        for comp in sorted(p for p in run.iterdir() if p.is_dir() and p.name in smiles.index):
            if comp.name in seen:
                problems.append(f"{comp.name}: present in two run folders ({seen[comp.name]} and {run})")
                continue
            seen[comp.name] = str(run)
    names = sorted(seen)
    if len(names) != a.expect_compounds:
        problems.append(f"{len(names)} compound folders, expected {a.expect_compounds}")
    if a.names_file:
        want = set(Path(a.names_file).read_text().split())
        if set(names) != want:
            problems.append(f"compound set differs: missing {sorted(want - set(names))[:6]}, extra {sorted(set(names) - want)[:6]}")
    for name in names:
        comp = Path(seen[name]) / name
        seeds = sorted((int(p.name.split("_")[1]), p) for p in comp.glob("seed_*") if p.is_dir())
        if len(seeds) != a.expect_seeds:
            problems.append(f"{name}: {len(seeds)} seeds, expected {a.expect_seeds}")
        if a.seed_list and [sd for sd, _ in seeds] != sorted(int(x) for x in a.seed_list.split(",")):
            problems.append(f"{name}: seeds {[sd for sd, _ in seeds]}, expected {a.seed_list}")
        (dest / name).mkdir(parents=True, exist_ok=True)
        n = 0
        for seed, sd in seeds:
            cifs = sorted(sd.glob(f"predictions/{name}_sample_*.cif"), key=lambda p: int(p.stem.rsplit("_", 1)[1]))
            ks = [int(c.stem.rsplit("_", 1)[1]) for c in cifs]
            if ks != list(range(a.expect_samples)):
                problems.append(f"{name} seed {seed}: sample indices {ks}, expected 0..{a.expect_samples - 1}")
            for cif in cifs:
                k = int(cif.stem.rsplit("_", 1)[1])
                cj = cif.with_name(f"{name}_summary_confidence_sample_{k}.json")
                if not cj.exists():
                    problems.append(f"{name} seed {seed} sample {k}: no confidence json")
                    continue
                w = convert(cif, smiles[name], dest / name / f"{name}_model_{n}.pdb")
                if w and w not in warnings:
                    warnings.append(w)
                conf = json.loads(cj.read_text())
                conf["confidence_score"] = conf["ranking_score"]
                (dest / name / f"confidence_{name}_model_{n}.json").write_text(json.dumps(conf))
                rows.append({"Molecule_Name": name, "sample": n, "seed": seed, "k": k})
                n += 1
    pd.DataFrame(rows).to_csv(out / "sample_map.csv", index=False)
    (out / "conversion_warnings.txt").write_text("\n".join(warnings) + "\n")
    (out / "flatten_problems.txt").write_text("\n".join(problems) + "\n")
    want_total = a.expect_compounds * a.expect_seeds * a.expect_samples
    print(f"{len(names)} compounds, {len(rows)} samples (expected {want_total}), {len(warnings)} conversion warnings, {len(problems)} PROBLEMS")
    if problems or len(rows) != want_total:
        sys.exit("INCOMPLETE OUTPUT: " + "; ".join(problems[:8]) + ("" if len(rows) == want_total else f"; {len(rows)} samples != {want_total}"))


if __name__ == "__main__":
    main()
