"""Submission zip assembler (review G F4a, 2026-11-01). Label-free; reads no reference, score or label.

The frozen fallback was built by copying each pick's complex PDB verbatim (final_pipeline.py: shutil.copyfile(row.pdb, ...) into
predictions/final_blind/submission/; gen4 arms the same through select_boltz_samples.py). Protenix CIF -> PDB conversion happened
earlier, when the run folders were flattened into the Boltz layout. So this script converts nothing: it resolves every pick to
exactly one file predictions/<run>/**/boltz_results_*/predictions/<id>/<id>_model_<k>.pdb, copies its bytes into a deterministic
zip, checks every file and the zip independently, runs the official validator and writes a receipt next to the zip.

Template-derived (gen4 TD / TDf / SA) picks are the complexes gen4_blind.py `assemble` writes with poolwiden.write_complex: the
query ligand in the anchor or template crystal's protein (chains A/B renumbered to the construct; unresolved residues absent).
That is the pre-registered choice, PREREG-gen4-holdout-2026-10-26.md "Leakage and biology checks": "A docked pose sits in a
**crystal** protein while an R2 pose sits in a **predicted** protein". It is also what the holdout scoring of gen4_holdout_td/_sa
tests. For these files the protein check is "every present residue matches the construct at its number", with coverage stated;
model-derived files must carry both chains complete.

  .venv/bin/python -I scripts/zip_assemble.py build PICKS_CSV METHOD --format final|gen4|resolved [--tag blind] [--pool P3]
        [--run GEN=RUN ...] [--out PATH] [--ids-csv CSV --subset]
  .venv/bin/python -I scripts/zip_assemble.py check-fallback --out-dir DIR

  --format final    : data/forecast/final_blind_2026-10-20.csv style (Molecule_Name, gen boltz2|protenix, sample, pb_pass);
                      runs from final_pipeline.SETS["blind"] (read from its source, not imported).
  --format gen4     : gen4_blind.py picks.csv style (query, pool, pick_gen, pick_sample), one pool (--pool, default P3);
                      b42/px -> the frozen blind R2 runs, td/tdf/sa -> predictions/gen4_<tag>_<arm>; any other gen (ss10, ft, ...)
                      needs --run GEN=RUN, otherwise the script refuses.
  --format resolved : Molecule_Name, run, sample[, source].
  Default --out is submissions/<UTC date>_<METHOD>.zip; the script never overwrites. The receipt (<zip>.receipt.json) and the
  resolved pick table (<zip>.picks.csv) are written beside the zip.
  --subset (tests only): a zip of fewer than 400 files; the official validator function then runs with the subset's IDs and
  SMILES from --ids-csv instead of the 400-compound wrapper.
"""
import argparse
import ast
import hashlib
import json
import os
import subprocess
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
BLIND_CSV = ROOT / "data/raw/openbind-blind-challenge-1-TEST-BLINDED.csv"
FASTA = ROOT / "tutorial/inputs/NS2B-NS3_protein_sequence.fasta"
FALLBACK = ROOT / "submissions/2026-10-20_boltz2-protenix-final-candidate.zip"
FALLBACK_SHA = "8e9b833cb4857a446a5af7ae93e49002ee842e919a4cbf730a3d74712e622803"
FALLBACK_SUBDIR = ROOT / "predictions/final_blind/submission"
FINAL_CSV = ROOT / "data/forecast/final_blind_2026-10-20.csv"
ZIP_DATE = (1980, 1, 1, 0, 0, 0)  # fixed member timestamp: same picks -> same zip bytes on this machine
SOURCE = {"b42": "boltz2", "px": "protenix", "boltz2": "boltz2", "protenix": "protenix", "td": "template-TD", "tdf": "template-TDF",
          "sa": "template-SA", "ss10": "boltz2-SS", "ft": "protenix-FT"}
AA = {"ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
      "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P", "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V"}


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def construct() -> dict:
    """Chain A = NS2B (46 aa), chain B = NS3 (168 aa), from the challenge FASTA."""
    seqs, cur = {}, None
    for line in FASTA.read_text().splitlines():
        if line.startswith(">"):
            cur = "A" if "Chain A" in line else "B" if "Chain B" in line else None
            seqs[cur] = ""
        elif cur:
            seqs[cur] += line.strip()
    assert len(seqs["A"]) == 46 and len(seqs["B"]) == 168, {k: len(v) for k, v in seqs.items()}
    return seqs


def final_sets() -> dict:
    """final_pipeline.SETS["blind"], read from the frozen script's source (no import, so no PoseBusters / sklearn start-up)."""
    tree = ast.parse((HERE / "final_pipeline.py").read_text())
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "SETS" for t in node.targets):
            return ast.literal_eval(node.value)["blind"]
    raise SystemExit("SETS not found in final_pipeline.py")


def find_pdb(run: str, mol: str, k: int) -> Path:
    hits = sorted((ROOT / "predictions" / run).glob(f"**/boltz_results_*/predictions/{mol}/{mol}_model_{k}.pdb"))
    assert len(hits) == 1, f"{run} {mol} sample {k}: {len(hits)} files (need exactly 1)"
    return hits[0]


def resolve(picks: Path, fmt: str, tag: str, pool: str, runs_extra: dict) -> pd.DataFrame:
    p = pd.read_csv(picks)
    if fmt == "final":
        sets = final_sets()
        r = pd.DataFrame({"Molecule_Name": p.Molecule_Name, "source": p.gen.map(SOURCE), "run": p.gen.map(sets),
                          "sample": p["sample"].astype(int), "pb_pass_picks_csv": p.pb_pass.astype(bool)})
    elif fmt == "gen4":
        sets = final_sets()
        assert tag in ("blind", "blindsmoke"), "gen4 format: --tag blind (or the pre-opening smoke tag blindsmoke)"
        rmap = {"b42": sets["boltz2"], "px": sets["protenix"], "td": f"gen4_{tag}_td", "tdf": f"gen4_{tag}_tdf", "sa": f"gen4_{tag}_sa"}
        rmap |= runs_extra
        p = p[p["pool"] == pool]
        assert p["query"].is_unique, f"{pool}: duplicate queries"
        unknown = sorted(set(p.pick_gen) - set(rmap))
        assert not unknown, f"no run for pick_gen {unknown}: pass --run GEN=RUN"
        r = pd.DataFrame({"Molecule_Name": p["query"], "source": p.pick_gen.map(lambda g: SOURCE.get(g, g)), "run": p.pick_gen.map(rmap),
                          "sample": p.pick_sample.astype(int)})
    else:
        r = p[["Molecule_Name", "run", "sample"] + (["source"] if "source" in p else [])].copy()
        r["sample"] = r["sample"].astype(int)
        if "source" not in r:
            r["source"] = r.run.map(lambda x: next((v for k, v in (("_td", "template-TD"), ("_tdf", "template-TDF"), ("_sa", "template-SA"))
                                                    if x.startswith("gen4_") and x.endswith(k)), "model"))
    assert r.Molecule_Name.is_unique, "duplicate Molecule_Name in picks"
    assert r.run.notna().all() and r.source.notna().all(), "unmapped generator in picks"
    paths, pbs = [], []
    for row in r.itertuples():
        f = find_pdb(row.run, row.Molecule_Name, row.sample)
        paths.append(str(f.relative_to(ROOT)))
        pbf = ROOT / "predictions" / row.run / "posebusters_samples.csv"
        if pbf.exists():
            pb = pd.read_csv(pbf)
            hit = pb[(pb.Molecule_Name == row.Molecule_Name) & (pb["sample"] == row.sample)]
            pbs.append(bool(hit.pb_pass.iloc[0]) if len(hit) == 1 else None)
        else:
            pbs.append(None)
    r["path"], r["pb_pass"] = paths, pbs
    if "pb_pass_picks_csv" in r:
        assert (r.pb_pass == r.pb_pass_picks_csv).all(), "pb_pass in the picks CSV differs from the run's posebusters_samples.csv"
        r = r.drop(columns="pb_pass_picks_csv")
    r["pdb_sha256"] = [sha((ROOT / x).read_bytes()) for x in r.path]
    return r.sort_values("Molecule_Name").reset_index(drop=True)


def heavy_elements(smiles: str) -> dict:
    """Heavy-atom element counts of the SMILES (connectivity itself is checked by the official validator)."""
    from collections import Counter
    from rdkit import Chem
    return dict(Counter(a.GetSymbol().upper() for a in Chem.MolFromSmiles(smiles).GetAtoms()))


def check_pdb(text: str, smiles: str, template: bool, seqs: dict) -> dict:
    """Independent per-file checks: no MODEL records, END present, finite coordinates, chains A/B (+ one ligand chain),
    protein vs the construct, exactly one LIG residue with the SMILES heavy-atom count."""
    issues = []
    lines = text.splitlines()
    if any(l.startswith(("MODEL", "ENDMDL")) for l in lines):
        issues.append("MODEL/ENDMDL record")
    if not any(l.startswith("END") and not l.startswith("ENDMDL") for l in lines):
        issues.append("no END")
    atoms = [l for l in lines if l.startswith(("ATOM", "HETATM"))]
    try:
        xyz = np.array([[float(l[30:38]), float(l[38:46]), float(l[46:54])] for l in atoms])
        if not np.isfinite(xyz).all():
            issues.append("non-finite coordinate")
    except ValueError:
        issues.append("unparsable coordinate")
    res = {}
    for l in atoms:
        if l.startswith("ATOM"):
            res.setdefault((l[21], int(l[22:26])), l[17:20].strip())
    chains = sorted({c for c, _ in res})
    cover = {}
    if chains != ["A", "B"]:
        issues.append(f"protein chains {chains}")
    for c in ("A", "B"):
        got = {n: AA.get(rn, "X") for (cc, n), rn in res.items() if cc == c}
        s = seqs[c]
        bad = [n for n, a in got.items() if not (1 <= n <= len(s)) or s[n - 1] != a]
        if bad:
            issues.append(f"chain {c}: {len(bad)} residues differ from the construct (first {bad[:3]})")
        cover[c] = f"{len(got)}/{len(s)}"
        if not template and sorted(got) != list(range(1, len(s) + 1)):
            issues.append(f"chain {c}: model-derived protein incomplete ({len(got)}/{len(s)})")
    lig = [l for l in atoms if l[17:20] == "LIG"]
    lig_res = {(l[21], l[22:27]) for l in lig}
    if len(lig_res) != 1:
        issues.append(f"{len(lig_res)} LIG residues")
    from collections import Counter
    els = dict(Counter(e for e in ((l[76:78].strip() or l[12:16].strip()[0]).upper() for l in lig) if e not in ("H", "D")))
    if els != heavy_elements(smiles):
        issues.append(f"LIG heavy-atom elements {els} vs SMILES {heavy_elements(smiles)}")
    other_het = sorted({l[17:20] for l in atoms if l.startswith("HETATM") and l[17:20] != "LIG"})
    if other_het:
        issues.append(f"other HETATM residues {other_het}")
    all_chains = sorted({l[21] for l in atoms})
    if len(all_chains) > 3:
        issues.append(f"{len(all_chains)} chains")
    return {"ok": not issues, "issues": issues, "coverage": cover, "n_chains": len(all_chains)}


def write_zip(members: dict, out: Path) -> None:
    assert not out.exists(), f"{out} exists; zips are never overwritten"
    part = out.with_name(out.name + ".part")
    assert not part.exists(), f"{part} exists"
    with zipfile.ZipFile(part, "w") as z:
        for name in sorted(members):
            zi = zipfile.ZipInfo(name, date_time=ZIP_DATE)
            zi.compress_type = zipfile.ZIP_DEFLATED
            zi.create_system = 3
            zi.external_attr = 0o100644 << 16
            z.writestr(zi, members[name], compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)
    os.link(part, out)  # fails if out appeared meanwhile: never overwrite
    part.unlink()


def official_validator(zpath: Path, subset_ids: set | None, smiles: dict) -> dict:
    if subset_ids is None:
        r = subprocess.run([str(ROOT / ".venv/bin/python"), "-I", str(HERE / "validate_submission.py"), str(zpath)],
                           capture_output=True, text=True, cwd=ROOT)
        lines = [x for x in (r.stdout + r.stderr).strip().splitlines() if "warn" not in x.lower()]  # MDAnalysis CRYST1 noise
        return {"tool": "scripts/validate_submission.py (400 IDs + SMILES)", "valid": r.returncode == 0, "output": lines[:20]}
    sys.path.insert(0, str(ROOT / "tutorial"))
    from validation.structure_validation import validate_structure_submission
    ok, errors = validate_structure_submission(str(zpath), expected_ids=subset_ids,
                                               expected_ligand_smiles={k: smiles[k] for k in subset_ids})
    return {"tool": "tutorial validate_structure_submission (subset IDs + SMILES)", "valid": bool(ok), "output": errors[:20]}


def check_zip(zpath: Path, r: pd.DataFrame, expected_ids: set, smiles: dict, seqs: dict) -> dict:
    out = {}
    with zipfile.ZipFile(zpath) as z:
        names = z.namelist()
        out["testzip_clean"] = z.testzip() is None
        out["n_entries"] = len(names)
        out["unique"] = len(set(names)) == len(names)
        out["no_dirs_or_junk"] = not any(n.endswith("/") or "/" in n or n.startswith("__MACOSX") or not n.endswith(".pdb") for n in names)
        out["ids_equal_expected"] = {Path(n).stem for n in names} == expected_ids
        src = dict(zip(r.Molecule_Name, r.path))
        same = bad = 0
        per_file = {}
        for n in names:
            b = z.read(n)
            mol = Path(n).stem
            same += b == (ROOT / src[mol]).read_bytes()
            t = r.set_index("Molecule_Name").source[mol].startswith("template")
            c = check_pdb(b.decode(), smiles[mol], t, seqs)
            if not c["ok"]:
                bad += 1
                per_file[mol] = c["issues"]
            if t:
                per_file.setdefault("_template_coverage", {})[mol] = c["coverage"]
        out["members_equal_source_files"] = f"{same}/{len(names)}"
        out["per_file_failures"] = bad
        out["per_file_detail"] = per_file
    out["ok"] = (out["testzip_clean"] and out["unique"] and out["no_dirs_or_junk"] and out["ids_equal_expected"]
                 and same == len(names) and bad == 0)
    return out


def cmd_build(a) -> dict:
    seqs = construct()
    runs_extra = dict(x.split("=", 1) for x in a.run)
    r = resolve(Path(a.picks), a.format, a.tag, a.pool, runs_extra)
    ids_csv = Path(a.ids_csv) if a.ids_csv else BLIND_CSV
    smiles = pd.read_csv(ids_csv).set_index("Molecule_Name").SMILES.to_dict()
    if a.subset:
        expected = set(r.Molecule_Name)
        assert expected <= set(smiles), "picks outside --ids-csv"
    else:
        expected = set(pd.read_csv(BLIND_CSV).Molecule_Name)
        assert len(expected) == 400 and set(r.Molecule_Name) == expected, f"picks cover {len(set(r.Molecule_Name) & expected)}/400 blind IDs"
    out = Path(a.out) if a.out else ROOT / "submissions" / f"{datetime.now(timezone.utc):%Y-%m-%d}_{a.method}.zip"
    out = out if out.is_absolute() else ROOT / out
    members = {f"{m}.pdb": (ROOT / p).read_bytes() for m, p in zip(r.Molecule_Name, r.path)}
    write_zip(members, out)
    picks_out = out.with_name(out.name + ".picks.csv")
    assert not picks_out.exists()
    r.to_csv(picks_out, index=False)
    chk = check_zip(out, r, expected, smiles, seqs)
    val = official_validator(out, expected if a.subset else None, smiles)
    rel = lambda p: str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p)  # noqa: E731
    receipt = {"created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "method": a.method, "zip": rel(out),
               "zip_sha256": sha(out.read_bytes()), "picks_csv": rel(Path(a.picks).resolve()), "picks_csv_sha256": sha(Path(a.picks).read_bytes()),
               "picks_format": a.format, "pool": a.pool if a.format == "gen4" else None, "resolved_picks": rel(picks_out),
               "resolved_picks_sha256": sha(picks_out.read_bytes()), "n_files": len(r),
               "by_source": r.source.value_counts().sort_index().to_dict(),
               "template_derived": int(r.source.str.startswith("template").sum()),
               "pb_pass": int(r.pb_pass.fillna(False).astype(bool).sum()), "pb_unknown": int(r.pb_pass.isna().sum()),
               "independent_checks": chk, "official_validator": val, "subset_test": bool(a.subset),
               "script_sha256": sha(Path(__file__).read_bytes()), "all_ok": bool(chk["ok"] and val["valid"])}
    rec = out.with_name(out.name + ".receipt.json")
    assert not rec.exists()
    rec.write_text(json.dumps(receipt, indent=1) + "\n")
    show = {k: v for k, v in receipt.items() if k != "independent_checks"} | {
        "independent_checks": {k: v for k, v in chk.items() if k != "per_file_detail"}}
    print(json.dumps(show, indent=1))
    if chk["per_file_detail"]:
        det = {k: v for k, v in chk["per_file_detail"].items() if k != "_template_coverage"}
        if det:
            print("per-file failures:", json.dumps(dict(list(det.items())[:10]), indent=1))
        if "_template_coverage" in chk["per_file_detail"]:
            print("template-derived protein coverage:", json.dumps(chk["per_file_detail"]["_template_coverage"]))
    return receipt


def cmd_check_fallback(a) -> None:
    """Equivalence test: the frozen final picks must reproduce all 400 members of the frozen fallback zip byte for byte."""
    assert sha(FALLBACK.read_bytes()) == FALLBACK_SHA, "fallback zip SHA-256 differs from the logged value"
    outdir = Path(a.out_dir).resolve()
    outdir.mkdir(parents=True, exist_ok=True)
    ns = argparse.Namespace(picks=str(FINAL_CSV), method="fallback-rebuild", format="final", tag="blind", pool="P3", run=[],
                            out=str(outdir / "fallback-rebuild.zip"), ids_csv=None, subset=False)
    rec = cmd_build(ns)
    new = zipfile.ZipFile(outdir / "fallback-rebuild.zip")
    old = zipfile.ZipFile(FALLBACK)
    on, nn = sorted(old.namelist()), sorted(new.namelist())
    same_names = on == nn
    eq = sum(old.read(n) == new.read(n) for n in on if n in nn)
    sub = sum((FALLBACK_SUBDIR / n).read_bytes() == new.read(n) for n in nn if (FALLBACK_SUBDIR / n).exists())
    res = {"fallback_sha256_ok": True, "member_names_equal": same_names, "members_byte_identical_to_fallback_zip": f"{eq}/{len(on)}",
           "members_byte_identical_to_final_blind_submission_dir": f"{sub}/{len(nn)}",
           "zip_sha256_rebuild": rec["zip_sha256"], "zip_sha256_equal_to_fallback": rec["zip_sha256"] == FALLBACK_SHA,
           "rebuild_validator_valid": rec["official_validator"]["valid"], "rebuild_independent_checks_ok": rec["independent_checks"]["ok"]}
    res["EQUIVALENCE"] = "PASSED" if same_names and eq == len(on) == 400 and sub == 400 and rec["all_ok"] else "FAILED"
    (outdir / "check_fallback.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    b = sp.add_parser("build")
    b.add_argument("picks")
    b.add_argument("method")
    b.add_argument("--format", required=True, choices=("final", "gen4", "resolved"))
    b.add_argument("--tag", default="blind")
    b.add_argument("--pool", default="P3")
    b.add_argument("--run", action="append", default=[], help="GEN=RUN for generators outside b42/px/td/tdf/sa")
    b.add_argument("--out")
    b.add_argument("--ids-csv")
    b.add_argument("--subset", action="store_true")
    c = sp.add_parser("check-fallback")
    c.add_argument("--out-dir", required=True)
    a = ap.parse_args()
    if a.cmd == "build":
        assert a.method.replace("-", "").replace("_", "").isalnum(), "METHOD: letters, digits, - and _ only"
        rec = cmd_build(a)
        sys.exit(0 if rec["all_ok"] else 1)
    cmd_check_fallback(a)


if __name__ == "__main__":
    main()
