"""Label-free per-sample table of the blind lead-like compounds: confidence, PoseBusters pass, selection score and core RMSD to the
compound's frozen anchor, for BOTH generators' 5 samples each (the frozen base pool: Boltz-2 `interim_potentials_modal` seed 42,
Protenix `protenix_blind` seed 101). One table serves two readers:
  * B67  PREREG-veto16dec-2026-11-04 §2 steps 2-5 (band every sample, drop disagree samples when a non-disagree one remains);
  * B86  "does a second generator agreeing with the series crystal sharpen 'Design on it'" (exploratory, backlog B86): counts of
         PoseBusters-passing samples within 1.5 A of the anchor per generator, computed from this table.
No label, score or reference outcome exists for the blind set, and none is read. Fragments (heavy_smiles <= 16) are not banded.

  .venv/bin/python -I scripts/blind_sample_bands.py pool  --out DIR
        no anchors: builds the pool and the frozen picker; must reproduce all 400 frozen picks (C109 equivalence, PREREG-veto16dec step 5)
  .venv/bin/python -I scripts/blind_sample_bands.py bands --library tune --out DIR
        CODE-PATH TEST ONLY: compounds whose frozen anchor is a tune crystal, tune-only anchor library (no holdout reference opened);
        --out must be outside data/. Never a freeze.
  OPENBIND_OPEN_HOLDOUT=yes-max-approved .venv/bin/python -I scripts/blind_sample_bands.py freeze
        the real table, all 140 dev crystals as anchors (blind anchors may be holdout crystals, as in the frozen v2): needs Max's
        explicit yes for the re-freeze. Written once to data/forecast/blind_sample_bands_<TAG>.csv, read-only, with SHA-256.
Acceptance checks (all asserted): the picker reproduces the 400 frozen picks; the anchor of every banded compound is the frozen anchor
(trustv0_blind_2026-10-29.csv); the core RMSD recomputed for every frozen lead-like pick equals the frozen value; dev_7HP3 (C156,
chain-B numbering +6) is never an anchor; every alignment uses enough pocket residues."""
import argparse
import hashlib
import os
import pickle
import stat
import sys
import tempfile
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from sklearn.isotonic import IsotonicRegression

warnings.filterwarnings("ignore")
RDLogger.DisableLog("rdApp.*")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import analogue as an  # noqa: E402
import trust_v2_freeze as tv  # noqa: E402
from select_boltz_samples import ligand_and_protein  # noqa: E402
from trust_common import ROOT  # noqa: E402

GATE = "yes-max-approved"
TAG = "2026-11-05"
RUNS = {"boltz2": "interim_potentials_modal", "protenix": "protenix_blind"}
BLIND_CSV = ROOT / "data/raw/openbind-blind-challenge-1-TEST-BLINDED.csv"
FROZEN_PICKS = ROOT / "data/forecast/final_blind_2026-10-20.csv"
FROZEN_V0 = ROOT / "data/forecast/trustv0_blind_2026-10-29.csv"
MIN_POCKET_RES = 15  # dev alignments use a median of 48 residues; dev_7HP3's wrong frame used 1-2


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def selection_maps() -> dict:
    """The frozen picker's per-generator isotonic map of y_len on confidence, fitted on tune b42 + p101 (as logs/explore-2026-11-04
    plddt_selection/task2.py and the 77/77 holdout reproduction)."""
    d = pickle.loads((ROOT / "data/rerun/samples_tune.pkl").read_bytes())[0]
    d = d[d.src.isin({"b42", "p101"})]
    return {g: IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(x.confidence, x.y_len) for g, x in d.groupby("gen")}


def pool_table() -> pd.DataFrame:
    iso = selection_maps()
    smiles = pd.read_csv(BLIND_CSV).set_index("Molecule_Name").SMILES
    v0 = pd.read_csv(FROZEN_V0).set_index("Molecule_Name")
    rows = []
    for gen, run in RUNS.items():
        pb = pd.read_csv(ROOT / "predictions" / run / "posebusters_samples.csv")
        pb["gen"] = gen
        rows.append(pb[["Molecule_Name", "gen", "sample", "confidence", "pb_pass"]])
    s = pd.concat(rows, ignore_index=True)
    s["pb_pass"] = s.pb_pass.astype(bool)
    s["p_sel"] = [float(iso[g].predict([c])[0]) + 1e-6 * c for g, c in zip(s.gen, s.confidence)]
    s["heavy_smiles"] = s.Molecule_Name.map(v0.heavy_smiles)
    s["lead_like"] = s.heavy_smiles > 16
    s["frozen_anchor"] = s.Molecule_Name.map(v0.anchor)
    return s


def pick_frozen(s: pd.DataFrame) -> pd.DataFrame:
    out = []
    for n, g in s.groupby("Molecule_Name"):
        gp = g[g.pb_pass] if g.pb_pass.any() else g
        out.append(gp.sort_values("p_sel").iloc[-1])
    return pd.DataFrame(out).set_index("Molecule_Name")


def check_picks(s: pd.DataFrame) -> pd.DataFrame:
    pk = pick_frozen(s)
    fz = pd.read_csv(FROZEN_PICKS).set_index("Molecule_Name").reindex(pk.index)
    same = (pk.gen == fz.gen) & (pk["sample"].astype(int) == fz["sample"].astype(int))
    print(f"picker reproduces the frozen picks: {int(same.sum())}/{len(fz)}; p_sel max abs diff vs frozen (4 dp) "
          f"{float((pk.p_sel - fz.p_sel).abs().max()):.5f}")
    assert same.all(), f"{list(pk.index[~same])[:10]}"
    return pk


def band(c: float) -> str:
    return "none" if not np.isfinite(c) else ("agree" if c <= an.AGREE else ("disagree" if c > an.DISAGREE else "between"))


def cmd_bands(library: str, out_dir: Path, freeze: bool) -> None:
    d = an.dev()
    s = pool_table()
    pk = check_picks(s)
    smi = pd.read_csv(BLIND_CSV).set_index("Molecule_Name").SMILES
    v0 = pd.read_csv(FROZEN_V0).set_index("Molecule_Name")
    lead = sorted(v0.index[v0.heavy_smiles > 16])
    has_anchor = [q for q in lead if isinstance(v0.anchor[q], str)]
    assert "dev_7HP3" not in set(v0.anchor.dropna()), "C156: dev_7HP3 must not be a frozen anchor"
    if library == "tune":
        assert not freeze and not str(out_dir.resolve()).startswith(str(ROOT / "data")), "--library tune is a code-path test outside data/"
        targets = [q for q in has_anchor if d.split.get(v0.anchor[q]) == "tune"]
        lib = [a for a in d.index if d.split[a] == "tune"]
    else:
        assert os.environ.get("OPENBIND_OPEN_HOLDOUT") == GATE, (
            "the anchor library holds holdout crystals: set OPENBIND_OPEN_HOLDOUT=yes-max-approved only on Max's explicit yes")
        targets, lib = has_anchor, list(d.index)
    print(f"library {library}: {len(lib)} crystals; lead-like blind compounds {len(lead)}, with a frozen anchor {len(has_anchor)}, "
          f"banded here {len(targets)}")
    anchors = tv.anchors_for({q: smi[q] for q in targets}, lib, {})
    wrong = [q for q in targets if q not in anchors or anchors[q]["anchor"] != v0.anchor[q]]
    assert not wrong, f"anchor differs from the frozen anchor for {len(wrong)} compounds: {wrong[:8]}"
    work = Path(tempfile.mkdtemp())
    rows = []
    for i, q in enumerate(targets):
        anc = anchors[q]
        for gen, run in RUNS.items():
            for k in range(5):
                rec = {"Molecule_Name": q, "gen": gen, "sample": k, "anchor": anc["anchor"], "n_pocket_res": np.nan, "core_rmsd": np.nan}
                try:
                    pdb = an.sample_pdb(run, q, k)
                    rr, tt_, nres = an.pocket_transform(anc, pdb.read_text().splitlines(True))
                    rec["n_pocket_res"] = nres
                    if nres >= MIN_POCKET_RES:
                        lp, _ = ligand_and_protein(pdb, smi[q], work)
                        lig = Chem.MolFromMolFile(str(lp))
                        rec["core_rmsd"] = float(an.core_rmsd(lig, lig.GetConformer().GetPositions() @ rr + tt_, anc))
                except (AssertionError, ValueError, KeyError, OSError, AttributeError) as e:
                    rec["error"] = type(e).__name__
                rows.append(rec)
        if (i + 1) % 25 == 0:
            print(f"  {i + 1}/{len(targets)} compounds", flush=True)
    t = pd.DataFrame(rows).merge(s[["Molecule_Name", "gen", "sample", "confidence", "pb_pass", "p_sel", "heavy_smiles"]],
                                 on=["Molecule_Name", "gen", "sample"], how="left", validate="1:1")
    assert t.n_pocket_res.isna().sum() == 0 and (t.n_pocket_res >= MIN_POCKET_RES).all(), \
        f"pocket alignment too small (numbering problem, cf. C156): {t[t.n_pocket_res < MIN_POCKET_RES].Molecule_Name.unique()[:5]}"
    t["band"] = [band(c) for c in t.core_rmsd]
    t["is_frozen_pick"] = [(pk.gen[q] == g) and (int(pk["sample"][q]) == k) for q, g, k in zip(t.Molecule_Name, t.gen, t["sample"])]
    # equivalence: the recomputed core RMSD of every frozen lead-like pick equals the frozen value
    fp_ = t[t.is_frozen_pick].set_index("Molecule_Name")
    dif = (fp_.core_rmsd - v0.core_rmsd.reindex(fp_.index)).abs()
    print(f"frozen picks banded here {len(fp_)}; core RMSD recomputed vs frozen: max abs diff {float(dif.max()):.2e}, "
          f"samples with no core RMSD {int(t.core_rmsd.isna().sum())}/{len(t)}, alignment residues min {int(t.n_pocket_res.min())} "
          f"median {int(t.n_pocket_res.median())}")
    assert (dif.fillna(0) < 1e-3).all(), dif.sort_values().tail(5)
    print("bands (all samples):", t.band.value_counts().to_dict(), "| by generator, PB-passing agree:",
          t[t.pb_pass & (t.band == "agree")].gen.value_counts().to_dict())
    out_dir.mkdir(parents=True, exist_ok=True)
    name = f"blind_sample_bands_{TAG}.csv" if freeze else f"codepath_blind_sample_bands_{library}.csv"
    p = out_dir / name
    assert not p.exists(), f"{p} exists; frozen files are never overwritten"
    t.drop(columns=["heavy_smiles"]).to_csv(p, index=False)
    if freeze:
        p.chmod(stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
    print(f"wrote {p} sha256 {sha(p)} rows {len(t)}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["pool", "bands", "freeze"])
    ap.add_argument("--library", choices=["tune", "all"], default="all")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    if a.mode == "pool":
        check_picks(pool_table())
    elif a.mode == "bands":
        assert a.library == "tune" and a.out is not None, "bands is the tune-only code-path test; use `freeze` for the real table"
        cmd_bands("tune", a.out, False)
    else:
        cmd_bands("all", ROOT / "data/forecast", True)


if __name__ == "__main__":
    main()
