"""Pick table of the changed zip for the 11 Nov upload: frozen 20 Oct picks + the series-check veto (PREREG-veto16dec-2026-11-04 §2,
backlog B67) on the lead-like picks + the fine-tuned fragment picks (PREREG-fragft-2026-11-04 §3, Deviation 1). Label-free: it reads
no label, score or reference outcome; the only inputs are the frozen per-sample table (scripts/blind_sample_bands.py `freeze`) and the
frozen pick files.

  .venv/bin/python -I scripts/veto_picks.py derive            print the counts and checks, write nothing
  .venv/bin/python -I scripts/veto_picks.py derive --write    write once, read-only, with SHA-256:
        data/forecast/picks_veto_ft_blind_2026-11-07.csv       the 400-row pick table for scripts/freshzip_freeze.py freeze --picks
        data/forecast/veto_changes_blind_2026-11-07.csv        the lead-like picks the veto changes (compound, anchor, old and new sample)

Rule (PREREG-veto16dec §2), per lead-like compound with a frozen anchor:
  1. candidates = the frozen picker's gate (PoseBusters-passing samples; all samples if none passes);
  2. band each sample by core RMSD to the frozen anchor (agree <= 1.5 A, between 1.5-2.0, disagree > 2.0);
  3. drop the disagree samples, but only if a non-disagree PoseBusters-passing sample remains, else the frozen pick stays;
  4. pick the remaining sample with the highest frozen selection score (isotonic of y_len on confidence + 1e-6 x confidence).
Checks asserted: the picker reproduces all 400 frozen picks (step 5, C109); the table's p_sel and PoseBusters flags equal the pool
table's; every frozen lead-like pick's band equals the frozen trust v0 file's band; the fragment table's frozen rows are the frozen
picks; each fine-tuned pick resolves to exactly one pose file whose PoseBusters flag is True."""
import argparse
import hashlib
import stat
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import blind_sample_bands as bsb  # noqa: E402
from trust_common import ROOT  # noqa: E402

TAG = "2026-11-07"
TABLE = ROOT / "data/forecast/blind_sample_bands_2026-11-05.csv"
FT_PICKS = ROOT / "data/finetune/fragblind_picks_2026-11-04.csv"
FT_PICKS_SHA = "2e1254cedc81abb0ae395b5411ecf8890709924eb4b4f9d6602bff68d60325ee"
FT_RUN = "fragblind_ft/ftpilot_fragblind_flat"
OUT_PICKS = ROOT / f"data/forecast/picks_veto_ft_blind_{TAG}.csv"
OUT_CHANGES = ROOT / f"data/forecast/veto_changes_blind_{TAG}.csv"


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def derive() -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    s = bsb.pool_table()
    fz = bsb.check_picks(s)                       # 400/400 frozen picks, asserted
    v0 = pd.read_csv(bsb.FROZEN_V0).set_index("Molecule_Name")
    t = pd.read_csv(TABLE)
    # the table's selection score and PoseBusters flag are the pool table's
    m = t.merge(s[["Molecule_Name", "gen", "sample", "p_sel", "pb_pass"]], on=["Molecule_Name", "gen", "sample"], suffixes=("", "_pool"),
                validate="1:1")
    assert len(m) == len(t) and (m.pb_pass == m.pb_pass_pool).all() and np.allclose(m.p_sel, m.p_sel_pool, atol=1e-12)
    t = t.sort_values(["Molecule_Name", "gen", "sample"]).reset_index(drop=True)
    lead = sorted(v0.index[v0.heavy_smiles > 16])
    anchored = sorted(set(t.Molecule_Name))
    assert set(anchored) <= set(lead) and len(anchored) == 305, len(anchored)
    assert all(t.groupby("Molecule_Name").size() == 10), "each banded compound must have 10 samples"
    # a sample without a core RMSD (band "none") can only be a PoseBusters failure here, and failures are never kept or counted
    assert not t[t.core_rmsd.isna()].pb_pass.any(), "a PoseBusters-passing sample without a core RMSD needs a rule"
    # equivalence: the table's band of every frozen pick equals the frozen trust v0 file's band
    fp = t[t.is_frozen_pick].set_index("Molecule_Name")
    assert len(fp) == 305 and (fp.band == v0.analogue_band.reindex(fp.index)).all(), \
        fp.index[fp.band != v0.analogue_band.reindex(fp.index)].tolist()[:5]
    rows, changes = [], []
    for q in lead:
        old = fz.loc[q]
        new_gen, new_k, src = old.gen, int(old["sample"]), "frozen"
        if q in set(anchored):
            c = t[t.Molecule_Name == q]
            keep = c[c.pb_pass & (c.band != "disagree")]
            if len(keep):
                best = keep.sort_values("p_sel").iloc[-1]
                new_gen, new_k = best.gen, int(best["sample"])
                if (new_gen, new_k) != (old.gen, int(old["sample"])):
                    src = "base"
                    o = c[(c.gen == old.gen) & (c["sample"] == int(old["sample"]))].iloc[0]
                    changes.append({"Molecule_Name": q, "anchor": o.anchor, "old_gen": old.gen, "old_sample": int(old["sample"]),
                                    "old_band": o.band, "old_core_rmsd": round(float(o.core_rmsd), 3), "old_pb_pass": bool(o.pb_pass),
                                    "new_gen": new_gen, "new_sample": new_k, "new_band": best.band,
                                    "new_core_rmsd": round(float(best.core_rmsd), 3), "new_pb_pass": bool(best.pb_pass)})
        pb = bool(s[(s.Molecule_Name == q) & (s.gen == new_gen) & (s["sample"] == new_k)].pb_pass.iloc[0])
        rows.append({"Molecule_Name": q, "source": src, "gen": new_gen, "sample": new_k, "arm": "R2", "pb_pass": pb})
    ch = pd.DataFrame(changes)
    # fragments: PREREG-fragft §3 as run (Deviation 1); the pick table's SHA is fixed in the PREREG
    assert sha(FT_PICKS) == FT_PICKS_SHA, "the fine-tuned pick table is not the frozen one"
    ft = pd.read_csv(FT_PICKS)
    frag = sorted(v0.index[v0.heavy_smiles <= 16])
    assert sorted(ft.Molecule_Name) == frag and len(frag) == 67
    pbt = pd.read_csv(ROOT / "predictions" / FT_RUN / "posebusters_samples.csv").set_index(["Molecule_Name", "sample"])
    for r in ft.itertuples():
        old = fz.loc[r.Molecule_Name]
        if r.source == "frozen":
            assert (r.frozen_gen, int(r.frozen_sample)) == (old.gen, int(old["sample"])), r.Molecule_Name
            rows.append({"Molecule_Name": r.Molecule_Name, "source": "frozen", "gen": old.gen, "sample": int(old["sample"]), "arm": "R2",
                         "pb_pass": bool(s[(s.Molecule_Name == r.Molecule_Name) & (s.gen == old.gen) & (s["sample"] == int(old["sample"]))].pb_pass.iloc[0])})
        else:
            assert r.source == "FT"
            k = int(r.ft_sample)
            pdbs = sorted((ROOT / "predictions" / FT_RUN).glob(f"**/boltz_results_*/predictions/{r.Molecule_Name}/{r.Molecule_Name}_model_{k}.pdb"))
            assert len(pdbs) == 1, (r.Molecule_Name, k)
            assert bool(pbt.loc[(r.Molecule_Name, k), "pb_pass"]) is True, "a fine-tuned pick must pass PoseBusters"
            rows.append({"Molecule_Name": r.Molecule_Name, "source": "switched", "gen": "ft", "sample": k, "arm": "FT", "pb_pass": True})
    picks = pd.DataFrame(rows).sort_values("Molecule_Name").reset_index(drop=True)
    assert len(picks) == 400 and picks.Molecule_Name.is_unique
    # the counts the PREREG asks for before the freeze (§3), label-free
    info = {"lead_like": len(lead), "lead_like_with_anchor": len(anchored), "changed": len(ch), "sources": picks.source.value_counts().to_dict(),
            "ft_picks": int((picks.source == "switched").sum())}
    if len(ch):
        info["old_band"] = ch.old_band.value_counts().to_dict()
        info["new_band"] = ch.new_band.value_counts().to_dict()
        info["generator_move"] = (ch.old_gen + " -> " + ch.new_gen).value_counts().to_dict()
        info["old_pb_fail"] = int((~ch.old_pb_pass).sum())
    # frozen picks that are disagree and keep their pick because nothing non-disagree passes PoseBusters
    dis = fp[fp.band == "disagree"]
    info["frozen_picks_disagree"] = len(dis)
    info["disagree_kept"] = int(len(dis) - (ch.old_band == "disagree").sum()) if len(ch) else len(dis)
    # B86 (label-free): the final lead-like picks in band agree whose other generator also has a PoseBusters-passing agree sample
    def flag_counts(pick_gen_k: dict) -> dict:
        n_a = n_both = 0
        for q, (g, k) in pick_gen_k.items():
            c = t[t.Molecule_Name == q]
            me = c[(c.gen == g) & (c["sample"] == k)].iloc[0]
            if me.band != "agree":
                continue
            n_a += 1
            other = c[(c.gen != g) & c.pb_pass & (c.band == "agree")]
            n_both += int(len(other) > 0)
        return {"row_A_picks": n_a, "other_generator_also_agrees": n_both}
    old_pick = {q: (fz.gen[q], int(fz["sample"][q])) for q in anchored}
    new_pick = {r.Molecule_Name: (r.gen, int(r.sample)) for r in picks.itertuples() if r.Molecule_Name in set(anchored)}
    info["b86_frozen_picks"], info["b86_changed_zip_picks"] = flag_counts(old_pick), flag_counts(new_pick)
    return picks, ch, info


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["derive"])
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args()
    picks, ch, info = derive()
    print(info)
    if len(ch):
        print(ch.to_string(index=False))
    if a.write:
        for p, df in ((OUT_PICKS, picks), (OUT_CHANGES, ch)):
            assert not p.exists(), f"{p} exists; frozen files are never overwritten"
            p.write_text(df.to_csv(index=False))
            p.chmod(stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
            print(f"wrote {p} sha256 {sha(p)} rows {len(df)}")


if __name__ == "__main__":
    main()
