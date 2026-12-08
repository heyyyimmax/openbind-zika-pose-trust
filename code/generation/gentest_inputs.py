"""Build the inputs for the pre-registered generation test (PREREG-gentest-2026-10-20.md).

Writes under predictions/:
  gentest_A0_control/inputs/*.yaml   Boltz-2, 35 compounds, no constraints (run with seed 43)
  gentest_A2_soft/inputs/*.yaml      A0 + contact constraints, force false (29 compounds with an anchor)
  gentest_A3_forced/inputs/*.yaml    A0 + contact constraints, force true
  gentest_A1_protenix/inputs/        Protenix JSON (inputs.json) + shared a3m MSAs converted from data/msa/*.csv
The a3m files and JSON use the placeholder MSADIR, which scripts/modal_protenix.py replaces in the container.

Usage (from openbind-zika/):  .venv/bin/python -I scripts/gentest_inputs.py
"""
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
SET = ROOT / "data/devset/gentest/set.csv"
MSA = {"A": ROOT / "data/msa/chainA_NS2B.csv", "B": ROOT / "data/msa/chainB_NS3.csv"}


def boltz_inputs() -> None:
    cons = json.loads((ROOT / "data/devset/gentest/constraints.json").read_text())
    for arm in ("A0_control", "A2_soft", "A3_forced"):
        out = ROOT / f"predictions/gentest_{arm}/inputs"
        assert not out.exists(), f"{out} exists; refusing to overwrite"
    subprocess.run([sys.executable, "-I", str(ROOT / "scripts/make_boltz_inputs.py"),
                    str(ROOT / "predictions/gentest_A0_control/inputs"), "--csv", str(SET),
                    "--msa-a", str(MSA["A"]), "--msa-b", str(MSA["B"])], check=True)
    base = ROOT / "predictions/gentest_A0_control/inputs"
    for arm, force in (("A2_soft", False), ("A3_forced", True)):
        out = ROOT / f"predictions/gentest_{arm}/inputs"
        out.mkdir(parents=True)
        n = 0
        for y in sorted(base.glob("*.yaml")):
            c = cons.get(f"{y.stem}|strict")
            if not c:
                continue
            d = yaml.safe_load(y.read_text())
            d["constraints"] = [{"contact": {"token1": ["C", x["atom"]], "token2": ["B", x["residue"]],
                                             "max_distance": x["max_distance"], "force": force}} for x in c]
            (out / y.name).write_text(yaml.safe_dump(d, sort_keys=False))
            n += 1
        print(f"{arm}: {n} YAMLs")


def a3m(df: pd.DataFrame, paired: bool) -> str:
    rows = df[df.key != -1] if paired else pd.concat([df.iloc[[0]], df[df.key == -1]])
    return "".join(f">{'query' if i == 0 else f'row{i}_key{k}'}\n{s}\n" for i, (k, s) in enumerate(zip(rows.key, rows.sequence)))


def protenix_inputs() -> None:
    out = ROOT / "predictions/gentest_A1_protenix/inputs"
    assert not out.exists(), f"{out} exists; refusing to overwrite"
    (out / "msa").mkdir(parents=True)
    seq = {}
    for chain, path in MSA.items():
        df = pd.read_csv(path)
        assert df.key.iloc[0] == 0
        seq[chain] = df.sequence.iloc[0]
        (out / "msa" / chain).mkdir()
        (out / "msa" / chain / "pairing.a3m").write_text(a3m(df, True))
        (out / "msa" / chain / "non_pairing.a3m").write_text(a3m(df, False))
    tgt = pd.read_csv(SET)
    jobs = [{"name": n, "sequences": [
        {"proteinChain": {"sequence": seq[c], "count": 1, "pairedMsaPath": f"MSADIR/{c}/pairing.a3m",
                          "unpairedMsaPath": f"MSADIR/{c}/non_pairing.a3m"}} for c in ("A", "B")
    ] + [{"ligand": {"ligand": smi, "count": 1}}]} for n, smi in zip(tgt.Molecule_Name, tgt.SMILES)]
    (out / "inputs.json").write_text(json.dumps(jobs, indent=1))
    print(f"A1_protenix: {len(jobs)} jobs; paired rows {(pd.read_csv(MSA['A']).key != -1).sum()}")


if __name__ == "__main__":
    boltz_inputs()
    protenix_inputs()
