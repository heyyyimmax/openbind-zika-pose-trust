"""Clean-set test of the Phase D fine-tuned Protenix checkpoint on the 23 post-cutoff entries (PREREG-ftclean-2026-11-19.md, v2 after review).

  .venv/bin/python -I scripts/ftclean_report.py --check-raw            # after download, BEFORE flatten and scoring: manifests only, no label read
  .venv/bin/python -I scripts/ftclean_report.py                        # the one real readout (refused if the results file or a LOOK line exists)
  .venv/bin/python -I scripts/ftclean_report.py --make-fixture DIR     # synthetic runs, no real outcome; DIR must not exist
  .venv/bin/python -I scripts/ftclean_report.py --fixture DIR          # same code path on the synthetic runs; writes nothing, logs nothing

Question: does the fine-tuned checkpoint (tune-only, 63 crystals) raise per-sample lenient success on the 13 active-site fragments of the clean set
over fresh base draws of the same compounds run through the same Modal path (B15: base checkpoint, seeds 103 to 105, 15 samples; FT: seeds 101 to 103,
15 samples)? One confirmatory hypothesis, exact one-sided sign-flip test over the 13 per-compound differences (each compound its own cluster), SCREEN
tier 0.20, three words SUPPORTED / HARM / NOT RESOLVED. Everything else is descriptive. The 30 Oct Protenix base draws (seeds 101, 102; 10 samples) are
context only.

Real-mode inputs: FT run predictions/ftpilot_ftclean_FT_flat and B15 run predictions/ftpilot_ftclean_B15_flat ({scores_ost.csv, posebusters_samples.csv,
sample_map.csv}; flatten, PoseBusters and scripts/cleanset_score.py; 23 x 3 x 5 = 345 rows each); raw shards predictions/ftclean_ft/ftclean_{FT,B15}_s{0,1};
old base predictions/cleanset_protenix_s101 and _s102; label-free tables data/cleanset/{checks,refs,selfscore_check}.csv; earlier picks data/cleanset/results.json.
"""
import datetime
import hashlib
import itertools
import json
import sys
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PREREG = ROOT / "PREREG-ftclean-2026-11-19.md"
LOG = ROOT / "data/swapcheck/LOOKS.log"
OUT = ROOT / "data/cleanset/ftclean_results.json"
RAW = ROOT / "predictions/ftclean_ft"
FT_FLAT = ROOT / "predictions/ftpilot_ftclean_FT_flat"
B15_FLAT = ROOT / "predictions/ftpilot_ftclean_B15_flat"
OLD_BASE = ["cleanset_protenix_s101", "cleanset_protenix_s102"]
ARMS = {"FT": {"shards": ("ftclean_FT_s0", "ftclean_FT_s1"), "prefix": "e5535c03", "seeds": (101, 102, 103), "flags": "-s 101,102,103"},
        "B15": {"shards": ("ftclean_B15_s0", "ftclean_B15_s1"), "prefix": "2b7d5a8b3049", "seeds": (103, 104, 105), "flags": "-s 103,104,105"}}
SIZES = (12, 11)
RMSD_CUT, LDDT_CUT = 1.5, 0.8
ALPHA = 0.20
NS = 5


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def check_raw() -> int:
    """Manifest integrity of the downloaded shards; reads no score and no label."""
    names_all = [j["name"] for j in json.loads((ROOT / "predictions/cleanset_protenix/inputs/inputs.json").read_text())]
    ok = True
    for arm, a in ARMS.items():
        got = []
        for shard, size in zip(a["shards"], SIZES):
            f = RAW / shard / "run_manifest.json"
            if not f.exists():
                print(f"FAIL {arm} {shard}: no run_manifest.json")
                ok = False
                continue
            m = json.loads(f.read_text())
            good = (m.get("complete") is True and m.get("returncode") == 0 and str(m.get("checkpoint_sha256", "")).startswith(a["prefix"])
                    and len(m.get("compounds", [])) == size and a["flags"] in m.get("flags", "") and "-e 5" in m.get("flags", ""))
            print(f"{'OK  ' if good else 'FAIL'} {arm} {shard}: complete={m.get('complete')} rc={m.get('returncode')} ckpt={str(m.get('checkpoint_sha256'))[:12]} "
                  f"(want {a['prefix']}) compounds={len(m.get('compounds', []))} (want {size}) flags='{m.get('flags')}'")
            ok &= good
            got += m.get("compounds", [])
        if sorted(got) != sorted(names_all):
            print(f"FAIL {arm}: compound union differs from the 23 clean entries")
            ok = False
    print("RAW CHECK", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def load_run(d: Path, tag: str) -> pd.DataFrame:
    pb = pd.read_csv(d / "posebusters_samples.csv")
    assert pb.pb_pass.dtype == bool, f"{d}: pb_pass is not a clean boolean column"
    assert not pb.pb_failed_checks.fillna("").str.contains("error:").any(), f"{d}: PoseBusters rows carry an exception"
    s = pd.read_csv(d / "scores_ost.csv").merge(pb, on=["Molecule_Name", "sample"], validate="1:1")
    for v, sfx in (("len", "_lenient"), ("off", "")):
        rm = (s[f"BiSyRMSD{sfx}"].fillna(99) < RMSD_CUT) & (s[f"LDDT-PLI{sfx}"].fillna(0) > LDDT_CUT)
        s[f"y_{v}"] = (rm & s.pb_pass).astype(int)
        s[f"y_{v}_nopb"] = rm.astype(int)  # descriptive: RMSD and LDDT-PLI without the PoseBusters gate
    s["arm"] = tag
    return s


def sign_flip_p(d: np.ndarray, direction: int = 1) -> float:
    """Exact one-sided sign-flip test of mean(d) (direction +1: large positive sums extreme; -1: large negative). Zeros contribute nothing."""
    d = d[d != 0]
    if len(d) == 0:
        return 1.0
    obs = direction * d.sum()
    sums = np.array([direction * (np.array(sg) * d).sum() for sg in itertools.product((1, -1), repeat=len(d))])
    return float((sums >= obs - 1e-12).mean())


def sign_p(g: int, l: int) -> float:
    n = g + l
    return 1.0 if n == 0 else sum(comb(n, k) for k in range(g, n + 1)) / 2 ** n


def populations() -> pd.DataFrame:
    chk, refs = pd.read_csv(ROOT / "data/cleanset/checks.csv"), pd.read_csv(ROOT / "data/cleanset/refs.csv")
    chk["copy"] = chk.groupby("pdb").cumcount() + 1
    c = chk.merge(refs[["pdb", "copy", "active_site"]], on=["pdb", "copy"], validate="1:1")
    ent = {}
    for pdb, g in c.groupby("pdb"):
        act = bool(g.active_site.any())
        site = g[g.active_site] if act else g
        ent[f"clean_{pdb}"] = {"fragment": bool(g.fragment.iloc[0]), "active": act, "c6": bool(site.c6_ok.any())}
    return pd.DataFrame(ent).T.astype(bool)


def per_compound(df: pd.DataFrame, ids, col="y_len") -> pd.Series:
    return df[df.Molecule_Name.isin(ids)].groupby("Molecule_Name")[col].mean().reindex(ids)


def pick(df: pd.DataFrame) -> pd.DataFrame:
    rows = [(g[g.pb_pass] if g.pb_pass.any() else g).sort_values(["confidence", "seed", "k"], ascending=[False, True, True]).iloc[0] for _, g in df.groupby("Molecule_Name")]
    return pd.DataFrame(rows).set_index("Molecule_Name")


def compare(ft, other, sub, name):
    out = {}
    for v, col in (("lenient", "y_len"), ("official", "y_off")):
        rf, ro = per_compound(ft, sub, col), per_compound(other, sub, col)
        d = (rf - ro).to_numpy()
        assert not np.isnan(d).any(), f"NaN in per-compound differences ({name}, {v})"
        g, l = int((d > 0).sum()), int((d < 0).sum())
        out[v] = {"per_sample_ft": float(ft[ft.Molecule_Name.isin(sub)][col].mean()), f"per_sample_{name}": float(other[other.Molecule_Name.isin(sub)][col].mean()),
                  "mean_paired_diff": float(d.mean()), "up": g, "down": l, "tied": int((d == 0).sum()),
                  "sign_flip_p_one_sided_up": sign_flip_p(d, 1), "sign_flip_p_one_sided_down": sign_flip_p(d, -1), "sign_test_p_up": sign_p(g, l)}
    nop = {}
    for v, col in (("lenient_without_PB_gate", "y_len_nopb"), ("official_without_PB_gate", "y_off_nopb")):
        nop[v] = {"ft": float(ft[ft.Molecule_Name.isin(sub)][col].mean()), name: float(other[other.Molecule_Name.isin(sub)][col].mean())}
    out["descriptive_without_PB_gate"] = nop
    return out


def analyse(ft, b15, old, ent, context):
    ids_all = sorted(ft.Molecule_Name.unique())
    assert len(ids_all) == 23 and set(b15.Molecule_Name) == set(ids_all) == set(old.Molecule_Name) and set(ent.index) == set(ids_all), "compound sets differ"
    assert int((ent.fragment & ent.active).sum()) == 13
    assert (ft.groupby("Molecule_Name").size() == 15).all() and (b15.groupby("Molecule_Name").size() == 15).all() and (old.groupby("Molecule_Name").size() == 10).all()
    pops = {"primary: active-site fragments": ent.fragment & ent.active, "all fragments": ent.fragment,
            "remote-site fragments": ent.fragment & ~ent.active, "lead-like (3 entries)": ~ent.fragment, "all 23": ent.fragment | ~ent.fragment}
    res = {"populations": {}}
    for pname, mask in pops.items():
        sel = list(ent.index[mask])
        for filt, sub in (("all", sel), ("C6 ok", [n for n in sel if ent.loc[n, "c6"]])):
            if not sub:
                continue
            row = {"n": len(sub), "vs_B15": compare(ft, b15, sub, "b15"), "vs_old_base_10_context": compare(ft, old, sub, "old_base")}
            m10 = ft[ft.seed.isin([101, 102])]
            b10 = b15[b15.seed.isin([103, 104])]
            row["any_right"] = {k: {"ft_15": int(ft[ft.Molecule_Name.isin(sub)].groupby("Molecule_Name")[c].max().sum()),
                                    "ft_10_seeds_101_102": int(m10[m10.Molecule_Name.isin(sub)].groupby("Molecule_Name")[c].max().sum()),
                                    "b15_15": int(b15[b15.Molecule_Name.isin(sub)].groupby("Molecule_Name")[c].max().sum()),
                                    "b15_10_seeds_103_104": int(b10[b10.Molecule_Name.isin(sub)].groupby("Molecule_Name")[c].max().sum()),
                                    "old_base_10": int(old[old.Molecule_Name.isin(sub)].groupby("Molecule_Name")[c].max().sum())}
                                for k, c in (("lenient", "y_len"), ("official", "y_off"))}
            row["pb_pass"] = {"ft": float(ft[ft.Molecule_Name.isin(sub)].pb_pass.mean()), "b15": float(b15[b15.Molecule_Name.isin(sub)].pb_pass.mean()),
                              "old_base": float(old[old.Molecule_Name.isin(sub)].pb_pass.mean())}
            res["populations"][f"{pname} | {filt}"] = row
    st = res["populations"]["primary: active-site fragments | all"]["vs_B15"]["lenient"]
    if st["mean_paired_diff"] > 0 and st["sign_flip_p_one_sided_up"] <= ALPHA:
        word = "SUPPORTED"
    elif st["mean_paired_diff"] < 0 and st["sign_flip_p_one_sided_down"] <= ALPHA:
        word = "HARM"
    else:
        word = "NOT RESOLVED"
    res["verdict"] = {"word": word, "statistic": st, "rule": f"exact one-sided sign-flip over the 13 per-compound lenient differences FT(15) minus B15(15), alpha {ALPHA}, unrounded values"}
    prim = list(ent.index[pops["primary: active-site fragments"]])
    picks = {"FT": pick(ft), "B15": pick(b15), "old_base_10": pick(old)}
    res["picks_same_rule"] = {a: {"primary_right_lenient": int(p.loc[prim, "y_len"].sum()), "primary_right_official": int(p.loc[prim, "y_off"].sum()),
                                  "all23_right_lenient": int(p.y_len.sum()), "all23_right_official": int(p.y_off.sum())} for a, p in picks.items()}
    res["ft_pick_detail"] = {n: {"seed": int(picks["FT"].loc[n, "seed"]), "k": int(picks["FT"].loc[n, "k"]), "y_len": int(picks["FT"].loc[n, "y_len"]),
                                 "y_off": int(picks["FT"].loc[n, "y_off"])} for n in ids_all}
    if context:
        res["context_frozen_pipeline_picks_primary (BASE = Boltz-2 for 22 of 23 entries, not a Protenix pick)"] = {
            a: {"right_lenient": int(sum(v["y_len"] for n, v in pk.items() if n in prim)), "right_official": int(sum(v["y_off"] for n, v in pk.items() if n in prim))}
            for a, pk in context.items()}
    sc = pd.read_csv(ROOT / "data/cleanset/selfscore_check.csv")
    scorable = {f"clean_{x}" for x in sc[sc.active_site & sc.off_ok].pdb}
    off_sub = [n for n in prim if n in scorable]
    res["official_scorable_primary"] = {"entries": off_sub, "n": len(off_sub), "unscorable_of_13": 13 - len(off_sub)}
    if off_sub:
        res["official_scorable_primary"]["vs_B15"] = compare(ft, b15, off_sub, "b15")["official"]
    res["holdout_context"] = "holdout fragments (28): FT 0.181 vs base 0.036 per sample, paired +0.145 [0.050, 0.250] (descriptive)"
    return res


def make_fixture(d: Path):
    assert not d.exists(), f"{d} exists"
    rng = np.random.default_rng(5)
    ids = [j["name"] for j in json.loads((ROOT / "predictions/cleanset_protenix/inputs/inputs.json").read_text())]
    ent = populations()
    act = set(ent.index[ent.fragment & ent.active])
    for scen, (pft, pb) in {"supported": (0.35, 0.08), "null": (0.12, 0.12), "harm": (0.05, 0.30)}.items():
        for tag, ns, seeds, p0 in (("ft", 15, (101, 102, 103), pft), ("b15", 15, (103, 104, 105), pb), ("old_base_s101", 5, (101,), pb), ("old_base_s102", 5, (102,), pb)):
            rows_s, rows_p, rows_m = [], [], []
            for n in ids:
                p = p0 if n in act else 0.02
                for i in range(ns):
                    ok = rng.random() < p
                    rows_s.append({"Molecule_Name": n, "sample": i, "n_copies": 1, "best_copy": 1, "LDDT-PLI": 0.9 if ok else 0.3, "BiSyRMSD": 0.8 if ok else 5.0,
                                   "LDDT-LP": 0.9, "best_copy_lenient": 1, "LDDT-PLI_lenient": 0.9 if ok else 0.3, "BiSyRMSD_lenient": 0.8 if ok else 5.0, "LDDT-LP_lenient": 0.9})
                    rows_p.append({"Molecule_Name": n, "sample": i, "confidence": float(rng.random()), "pb_pass": bool(rng.random() < 0.8), "pb_failed_checks": ""})
                    rows_m.append({"Molecule_Name": n, "sample": i, "seed": seeds[i // NS], "k": i % NS})
            (d / scen / tag).mkdir(parents=True)
            pd.DataFrame(rows_s).to_csv(d / scen / tag / "scores_ost.csv", index=False)
            pd.DataFrame(rows_p).to_csv(d / scen / tag / "posebusters_samples.csv", index=False)
            pd.DataFrame(rows_m).to_csv(d / scen / tag / "sample_map.csv", index=False)
    print(f"fixtures written under {d} (supported, null, harm); outcomes are random draws, not real results")


def with_map(run: pd.DataFrame, d: Path) -> pd.DataFrame:
    return run.merge(pd.read_csv(d / "sample_map.csv"), on=["Molecule_Name", "sample"], validate="1:1")


def run_fixture(d: Path):
    ent = populations()
    for scen in ("supported", "null", "harm"):
        b = d / scen
        ft, b15 = with_map(load_run(b / "ft", "ft"), b / "ft"), with_map(load_run(b / "b15", "b15"), b / "b15")
        old = pd.concat([with_map(load_run(b / "old_base_s101", "o101"), b / "old_base_s101"), with_map(load_run(b / "old_base_s102", "o102"), b / "old_base_s102")], ignore_index=True)
        r = analyse(ft, b15, old, ent, None)
        v, p = r["verdict"], r["populations"]["primary: active-site fragments | all"]
        st = v["statistic"]
        print(f"FIXTURE {scen}: verdict {v['word']}; mean diff {st['mean_paired_diff']:.3f}, up {st['up']} down {st['down']}, p_up {st['sign_flip_p_one_sided_up']:.4f}, "
              f"p_down {st['sign_flip_p_one_sided_down']:.4f}; any-right lenient ft15/b15 {p['any_right']['lenient']['ft_15']}/{p['any_right']['lenient']['b15_15']}; "
              f"picks same rule {r['picks_same_rule']['FT']['primary_right_lenient']}/{r['picks_same_rule']['B15']['primary_right_lenient']}")
    assert abs(sign_flip_p(np.array([1.0, 1.0, 1.0]), 1) - 0.125) < 1e-12 and abs(sign_flip_p(np.array([1.0, -1.0]), 1) - 0.75) < 1e-12
    assert sign_flip_p(np.zeros(4), 1) == 1.0 and abs(sign_p(3, 0) - 0.125) < 1e-12 and abs(sign_p(4, 1) - 0.1875) < 1e-12 and abs(sign_p(6, 2) - 0.14453125) < 1e-12
    print("exact test self checks ok")


def frozen_ok() -> None:
    """The prereg and this script must equal their SCRIPT-FROZEN entry; the readout may be logged only once."""
    lines = LOG.read_text().splitlines() if LOG.exists() else []
    assert not any("stage=ftclean-readout" in l for l in lines), "a stage=ftclean-readout LOOK line already exists; the readout is one look"
    fz = [l for l in lines if l.startswith("SCRIPT-FROZEN") and "stage=ftclean" in l]
    assert fz, "no SCRIPT-FROZEN line for stage=ftclean: register the hashes before the readout"
    last = fz[-1]
    assert f"prereg={sha(PREREG)}" in last and f"script={sha(Path(__file__))}" in last, "registration or script differs from its SCRIPT-FROZEN entry (a disclosed deviation is needed)"


def main():
    if "--check-raw" in sys.argv:
        return check_raw()
    if "--make-fixture" in sys.argv:
        return make_fixture(Path(sys.argv[sys.argv.index("--make-fixture") + 1]).resolve())
    if "--fixture" in sys.argv:
        return run_fixture(Path(sys.argv[sys.argv.index("--fixture") + 1]).resolve())
    assert not OUT.exists(), f"{OUT} exists; the readout is written once"
    frozen_ok()
    assert check_raw() == 0, "raw shard check failed"
    ft = with_map(load_run(FT_FLAT, "ft"), FT_FLAT)
    b15 = with_map(load_run(B15_FLAT, "b15"), B15_FLAT)
    assert len(ft) == 345 and len(b15) == 345 and sorted(ft.seed.unique()) == [101, 102, 103] and sorted(b15.seed.unique()) == [103, 104, 105], "arm tables are not 23 x 3 x 5"
    old = pd.concat([load_run(ROOT / "predictions" / r, r).assign(seed=int(r[-3:]), k=lambda x: x["sample"]) for r in OLD_BASE], ignore_index=True)
    ctx = json.loads((ROOT / "data/cleanset/results.json").read_text())["picks"]
    res = analyse(ft, b15, old, populations(), {a: ctx[a] for a in ("BASE", "OB0")})
    files = [FT_FLAT / "scores_ost.csv", FT_FLAT / "posebusters_samples.csv", FT_FLAT / "sample_map.csv", B15_FLAT / "scores_ost.csv", B15_FLAT / "posebusters_samples.csv",
             B15_FLAT / "sample_map.csv", ROOT / "predictions/cleanset_protenix_s101/scores_ost.csv", ROOT / "predictions/cleanset_protenix_s101/posebusters_samples.csv",
             ROOT / "predictions/cleanset_protenix_s102/scores_ost.csv", ROOT / "predictions/cleanset_protenix_s102/posebusters_samples.csv"]
    files += [RAW / s / "run_manifest.json" for a in ARMS.values() for s in a["shards"]]
    res["inputs_sha256"] = {str(p.relative_to(ROOT)): sha(p) for p in files}
    OUT.write_text(json.dumps(res, indent=1))
    now = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    with LOG.open("a") as f:
        f.write(f"LOOK\tstage=ftclean-readout\tnote=one registered look at the clean-set labels for the fine-tune; verdict {res['verdict']['word']}; logged {now}\t"
                f"prereg={sha(PREREG)}\tscript={sha(Path(__file__))}\tfiles={json.dumps(res['inputs_sha256'])}\n")
    v = res["verdict"]
    print("VERDICT:", v["word"], "|", {k: (round(x, 4) if isinstance(x, float) else x) for k, x in v["statistic"].items()})
    print("PICKS (same rule):", json.dumps(res["picks_same_rule"]))
    print("OFFICIAL-SCORABLE PRIMARY:", json.dumps(res["official_scorable_primary"]))
    for k in ("context_frozen_pipeline_picks_primary (BASE = Boltz-2 for 22 of 23 entries, not a Protenix pick)", "holdout_context"):
        if k in res:
            print(k, ":", res[k])
    for k, v in res["populations"].items():
        print(f"\n== {k} (n={v['n']})")
        for cmp_ in ("vs_B15", "vs_old_base_10_context"):
            print(f"  {cmp_} lenient:", {a: (round(b, 4) if isinstance(b, float) else b) for a, b in v[cmp_]["lenient"].items()})
            print(f"  {cmp_} official:", {a: (round(b, 4) if isinstance(b, float) else b) for a, b in v[cmp_]["official"].items()})
        print("  any-right:", v["any_right"], "| PB pass:", v["pb_pass"])
        print("  without PB gate (descriptive), vs B15:", v["vs_B15"]["descriptive_without_PB_gate"])
    print(f"\nwrote {OUT.relative_to(ROOT)}; logged to data/swapcheck/LOOKS.log at {now}")


if __name__ == "__main__":
    sys.exit(main())
