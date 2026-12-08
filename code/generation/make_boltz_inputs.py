"""Write one Boltz-2 YAML per challenge compound.

Chains follow the FASTA headers and the submission layout: A = NS2B, B = NS3, C = ligand (resname LIG).
SMILES are taken verbatim from the challenge CSV and single-quoted (brackets are YAML syntax otherwise).

Usage:
  python scripts/make_boltz_inputs.py OUT_DIR [--csv LIGANDS.csv] [--ids ID1 ID2 ...] [--msa-a A.csv --msa-b B.csv]

--csv takes any file with Molecule_Name and SMILES columns (default: the challenge CSV), e.g. data/devset/devset.csv.

Without --msa-*, no msa key is written, so Boltz needs --use_msa_server. With them, every YAML reuses the
same precomputed MSAs: the protein is identical for all 400 compounds, so the MSA only has to be computed once.
"""
import argparse
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CSV = ROOT / "data/raw/openbind-blind-challenge-1-TEST-BLINDED.csv"
FASTA = ROOT / "tutorial/inputs/NS2B-NS3_protein_sequence.fasta"


def read_chains(fasta: Path) -> dict[str, str]:
    """Chain ID (from headers like '>29HN_1|Chain A|...') -> sequence."""
    chains = {}
    for record in fasta.read_text().strip().split(">")[1:]:
        header, *lines = record.splitlines()
        chains[header.split("|")[1].removeprefix("Chain ")] = "".join(line.strip() for line in lines)
    return chains


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("--csv", type=Path, default=CSV, help="ligand table with Molecule_Name, SMILES (default: challenge CSV)")
    parser.add_argument("--ids", nargs="*", help="compound IDs (default: all in the CSV)")
    parser.add_argument("--msa-a", type=Path, help="precomputed MSA for chain A (NS2B)")
    parser.add_argument("--msa-b", type=Path, help="precomputed MSA for chain B (NS3)")
    args = parser.parse_args()

    chains = read_chains(FASTA)
    assert (len(chains["A"]), len(chains["B"])) == (46, 168), chains.keys()

    ligands = pd.read_csv(args.csv)
    if args.ids:
        ligands = ligands[ligands["Molecule_Name"].isin(args.ids)]
        assert len(ligands) == len(args.ids), "unknown compound ID"

    msa = {"A": args.msa_a, "B": args.msa_b}
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name, smiles in zip(ligands["Molecule_Name"], ligands["SMILES"]):
        assert "'" not in smiles
        lines = ["version: 1", "sequences:"]
        for chain_id in ("A", "B"):
            msa_part = f", msa: {msa[chain_id].resolve()}" if msa[chain_id] else ""
            lines.append(f"- protein: {{id: {chain_id}, sequence: {chains[chain_id]}{msa_part}}}")
        lines.append(f"- ligand: {{id: C, smiles: '{smiles}'}}")
        (args.out_dir / f"{name}.yaml").write_text("\n".join(lines) + "\n")
    print(f"wrote {len(ligands)} YAML files to {args.out_dir}")


if __name__ == "__main__":
    main()
