"""Convert OpenBind-0 (OpenFold3 0.5.0) outputs into the Boltz-style layout our scripts read.

Input: <run_dir>/shard_*/<name>/seed_<s>/<name>_seed_<s>_sample_<k>_model.cif (k = 1..5) and
*_confidences_aggregated.json. Output under <out_dir>/boltz_results_converted/predictions/<name>/:
  <name>_model_<k-1>.pdb               chains A (NS2B), B (NS3), C = LIG, CONECT from the SMILES graph
  confidence_<name>_model_<k-1>.json   {"confidence_score": sample_ranking_score, iptm, ptm, avg_plddt, gpde, has_clash,
                                         pair_chains_iptm (Boltz-style, symmetric from chain_pair_iptm; diagonal = chain_ptm)}
OpenFold3 writes ligand heavy atoms in SMILES order (checked on one compound),
so the Protenix converter's CONECT logic is reused; mismatches go to conversion_warnings.txt.
Use is restricted by a project rule (blind pool only, never weighted on dev numbers).

Usage (from openbind-zika/):  .venv/bin/python -I scripts/ob0_to_boltz_layout.py RUN_DIR OUT_DIR LIGANDS.csv
"""
import json
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from protenix_to_boltz_layout import convert  # noqa: E402

CHAINS = {"A": 0, "B": 1, "C": 2}


def main() -> None:
    run, out, csv = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    smiles = pd.read_csv(csv).set_index("Molecule_Name").SMILES
    dest = out / "boltz_results_converted" / "predictions"
    warnings, n = [], 0
    for cif in sorted(run.glob("shard_*/*/seed_*/*_sample_*_model.cif")):
        name = cif.parent.parent.name
        if name not in smiles.index:
            continue
        k = int(re.search(r"_sample_(\d+)_model", cif.name).group(1)) - 1
        (dest / name).mkdir(parents=True, exist_ok=True)
        w = convert(cif, smiles[name], dest / name / f"{name}_model_{k}.pdb")
        if w and w not in warnings:
            warnings.append(w)
        agg = json.loads(cif.with_name(cif.name.replace("_model.cif", "_confidences_aggregated.json")).read_text())
        pair = {str(i): {str(j): 0.0 for j in range(3)} for i in range(3)}
        for key, v in agg["chain_pair_iptm"].items():
            a, b = (x.strip() for x in key.strip("()").split(","))
            pair[str(CHAINS[a])][str(CHAINS[b])] = pair[str(CHAINS[b])][str(CHAINS[a])] = float(v)
        for c, v in agg.get("chain_ptm", {}).items():
            pair[str(CHAINS[c.strip("()").split(",")[0].strip()])][str(CHAINS[c.strip("()").split(",")[0].strip()])] = float(v)
        conf = {"confidence_score": float(agg["sample_ranking_score"]), "iptm": agg["iptm"], "ptm": agg["ptm"],
                "avg_plddt": agg["avg_plddt"], "gpde": agg["gpde"], "has_clash": agg["has_clash"], "pair_chains_iptm": pair}
        (dest / name / f"confidence_{name}_model_{k}.json").write_text(json.dumps(conf))
        n += 1
    (out / "conversion_warnings.txt").write_text("\n".join(warnings) + "\n")
    print(f"converted {n} samples; warnings: {len(warnings)}")


if __name__ == "__main__":
    main()
