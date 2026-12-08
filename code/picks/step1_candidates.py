"""Step 1 (label-free): item table and candidate-level table for the 57 flagged items (56 CONTRADICT + one L211-only flagged item), all gen4 template candidates, own-pool samples,
OpenDDE samples and the OpenBind-0 chosen sample, each against the item's L211 nearest-crystal anchor.

Run: .venv/bin/python -I step1_candidates.py
Writes: item_table.csv, candidate_table_gen4.csv, candidate_table_r2.csv, candidate_table_opendde.csv.
No outcome column is read. The geometry code is the project's (analogue.py, library_v2_k.py, pose_features.py), unchanged.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import *  # noqa: E402,F401,F403

# Frozen inputs
FROZEN = {"data/gen4/blind/picks.csv": "a53455a3ba4dd22dae5cc3a4d8f5943b9bdea25ed4af863007d2e7fcd86725d4",
          "data/gen4/blind/candidates.csv": "f287d0cc40b0ebf13f1e0e8e95b82eeeae496f7a0838a86f6900e94e86e2c08d"}
note = (G4 / "FREEZE-NOTE-2026-11-07.md").read_text()
for p, h in FROZEN.items():
    assert h in note and sha_file(ROOT / p) == h, p
print("picks.csv and candidates.csv SHA-256 equal the freeze note")
manifest = {}
for line in (G4 / "manifest.sha256").read_text().splitlines():
    h, _, p = line.partition("  ")
    manifest[p.strip()] = h
print("manifest.sha256 SHA-256:", sha_file(G4 / "manifest.sha256"), "(freeze note records db5b7105...)")
assert sha_file(G4 / "manifest.sha256").startswith("db5b71055cbe")
xsha, XM, xpicks = load_x()
print("X zip SHA-256 equals its receipt:", xsha, "; 400 members equal picks.csv sha")

univ, flagged, swapped, grp, kt, aud = load_groups()
print(f"universe U: {len(univ)} items (56 CONTRADICT + {sorted(set(univ) - set(flagged))}); groups:", pd.Series(grp).value_counts().to_dict())
smiles, anchors, dev, new, lib_smiles, excluded = load_anchors(univ)
sel = pd.read_csv(ROOT / "predictions/ob0_blind/selection_summary.csv").set_index("id")
picks = pd.read_csv(G4 / "picks.csv")
p3 = picks[picks.pool == "P3"].set_index("query")
cand = pd.read_csv(G4 / "candidates.csv")
gen4_lib = {l.strip() for l in (G4 / "ref_reads.txt").read_text().splitlines() if l.strip()}
print("gen4 library entries (ref_reads.txt):", len(gen4_lib))
prev = pd.read_csv(ROOT / "data/forecast/gen4-agreement-check-2026-11-25/gen4_vs_L211_anchor_per_item.csv").set_index("id")

# Item table with self-checks
items = []
for n in univ:
    a = anchors[n]
    assert a is not None and a["anchor"] == kt.anchor[n], n
    xr = xpicks.loc[n]
    xrun, xk = xr.run, int(xr["sample"])
    xc, _, xnote = core_of(a, xrun, n, xk)
    k_ob0 = int(sel.loc[n, "chosen_sample"])
    yc, _, ynote = core_of(a, "ob0_blind", n, k_ob0)
    st, nst = stereo_status(smiles[n], lib_smiles[a["anchor"]])
    items.append({"id": n, "group": grp[n], "anchor": a["anchor"], "anchor_sim": a["tanimoto"], "anchor_is_new_public_ref": a["anchor"] in new,
                  "anchor_in_gen4_library": a["anchor"] in gen4_lib, "anchor_racemate": a["anchor"] in RACEMATE_ANCHORS,
                  "stereo_item_vs_anchor": st, "n_stereo_item": nst,
                  "x_run": xrun, "x_sample": xk, "x_source": xr.source, "x_core": xc, "x_core_table": kt.x_core[n], "x_core_ok": abs(xc - kt.x_core[n]) <= 0.011,
                  "ob0_sample": k_ob0, "ob0_valid_table": bool(kt.y_valid[n]), "ob0_valid_selection": bool(sel.loc[n, "chosen_passes"]),
                  "ob0_core": yc, "ob0_core_table": kt.y_core[n], "ob0_core_ok": abs(yc - kt.y_core[n]) <= 0.011, "d_ob0_x_table": kt.d_y_x[n],
                  "k_card_L211": bool(kt.k_card[n]), "status_L211": kt.status[n]})
it = pd.DataFrame(items).set_index("id")
print(f"SELF-CHECK anchor equals k_tables_v2 L211: 57/57; x_core within 0.011 A of the table: {int(it.x_core_ok.sum())}/57; "
      f"ob0 chosen-sample core within 0.011 A: {int(it.ob0_core_ok.sum())}/57; ob0 valid flag table vs selection summary equal: "
      f"{int((it.ob0_valid_table == it.ob0_valid_selection).sum())}/57")
bad = it[~(it.x_core_ok & it.ob0_core_ok)]
for r in bad.itertuples():
    print("  MISMATCH", r.Index, r.x_core, r.x_core_table, r.ob0_core, r.ob0_core_table)
it["handed_excluded"] = it.anchor_racemate | (it.stereo_item_vs_anchor == "inverted")
lane = it[it.k_card_L211 & ~it.handed_excluded]
print(f"lane-A' rule recomputed (K_card L211, class C lead-like, anchor not racemate, anchor not inverted): {len(lane)} items; equals explore-data 'swapped': {set(lane.index) == set(swapped)}")
assert set(lane.index) == set(swapped)
# cross-check the census against the stereo concordance table where it used the same anchor
sc = pd.read_csv(ROOT / "docs/final-phase-2026-11-19/stage2/stereo-concordance/stereo_conc.csv").set_index("item")
same = [i for i in it.index if i in sc.index and sc.anchor[i] == it.anchor[i]]
agree_ = [i for i in same if sc.status[i] == it.stereo_item_vs_anchor[i]]
print(f"stereo census vs stereo_conc.csv (same anchor): {len(agree_)}/{len(same)} equal;",
      "differences:", {i[-3:]: (sc.status[i], it.stereo_item_vs_anchor[i]) for i in same if i not in agree_})
print("items with a different anchor than stereo_conc.csv used (frozen V1 anchor):", sorted(i[-3:] for i in it.index if i in sc.index and sc.anchor[i] != it.anchor[i]), "; not in stereo_conc:", sorted(i[-3:] for i in it.index if i not in sc.index))

# gen4 template candidates and own-pool samples
X_S, OB_S = {}, {}
for n in univ:
    X_S[n] = sample_obj(it.x_run[n], n, int(it.x_sample[n]))
    OB_S[n] = sample_obj("ob0_blind", n, int(it.ob0_sample[n]))
rows, rows_r2 = [], []
for n in univ:
    a = anchors[n]
    c = cand[cand["query"] == n].copy()
    c = c.reset_index(drop=True)
    assert len(c) == int(p3.n_candidates[n]), (n, len(c), p3.n_candidates[n])
    # reproduce gen4's own pick: max occ over ALL candidates (R2, TD, SA)
    top = c.loc[c.occ.idxmax()]
    pk = p3.loc[n]
    assert (top.arm, top.gen, int(top["sample"])) == (pk.pick_arm, pk.pick_gen, int(pk.pick_sample)), (n, "gen4 pick is not argmax occ", top.arm, top.gen, top["sample"], pk.pick_arm, pk.pick_gen, pk.pick_sample)
    for r in c.itertuples():
        arm, gen, k = r.arm, r.gen, int(r.sample)
        run = RUN4[f"{arm}:{gen}"]
        pdb = an.sample_pdb(run, n, k)
        rel = str(pdb.relative_to(ROOT))
        sha_ok = (sha_file(pdb) == manifest[rel]) if rel in manifest else None
        core, nres, cnote = core_of(a, run, n, k)
        samp = sample_obj(run, n, k)
        # SDF used for the core equals the PDB ligand coordinates (the manifest covers the PDB, not the derived SDF)
        pxyz = np.array([xyz_of(l) for l in lig_lines(pdb.read_text().splitlines()) if l[76:78].strip() != "H"])
        sxyz = samp.lig.GetConformer().GetPositions()
        sdf_ok = bool(len(pxyz) == len(sxyz) and np.abs(pxyz - sxyz).max() < 0.002)
        row = {"id": n, "arm": arm, "gen": gen, "sample": k, "run": run, "pose": rel, "manifest_sha_ok": sha_ok, "sdf_matches_pdb": sdf_ok, "occ": r.occ,
               "confidence_col": r.confidence, "core_to_anchor": core, "core_note": cnote, "pocket_res": nres, "band": band(core),
               "d_to_X": dist(X_S[n], samp), "d_to_OB0": dist(OB_S[n], samp), "is_gen4_pick": (arm, gen, k) == (pk.pick_arm, pk.pick_gen, int(pk.pick_sample))}
        if arm in ("TD", "SA"):
            conf = json.loads((ROOT / "predictions" / run / f"boltz_results_{arm.lower()}/predictions/{n}/confidence_{n}_model_{k}.json").read_text())
            if arm == "TD":
                donor = json.loads((G4 / f"targets/{n}.json").read_text())["anchor"]
                row["tether_dev_A"], row["vina"] = conf["core_dev"], conf["vina"]
            else:
                donor = conf["template"]
                row["tether_dev_A"], row["vina"] = np.nan, conf["vina"]
            row["donor"] = donor
            row["donor_is_anchor"] = donor == a["anchor"]
            row["donor_sim_exact"] = DataStructs.TanimotoSimilarity(FP.GetFingerprint(Chem.MolFromSmiles(smiles[n])), FP.GetFingerprint(Chem.MolFromSmiles(lib_smiles[donor])))
            st, _ = stereo_status(smiles[n], lib_smiles[donor])
            row["stereo_item_vs_donor"] = st
            rows.append(row)
        else:
            row["gen_label"] = gen
            rows_r2.append(row)
ct = pd.DataFrame(rows)
cr = pd.DataFrame(rows_r2)
print(f"template candidates (TD+SA, PoseBusters-passing in the donor frame) for the 57 items: {len(ct)} (TD {int((ct.arm == 'TD').sum())}, SA {int((ct.arm == 'SA').sum())}); own-pool samples {len(cr)}")
print("manifest SHA ok:", ct.manifest_sha_ok.value_counts(dropna=False).to_dict(), "; ligand SDF equals PDB ligand coordinates:", ct.sdf_matches_pdb.value_counts().to_dict())
print("NaN core among template candidates:", int(ct.core_to_anchor.isna().sum()), "; own-pool:", int(cr.core_to_anchor.isna().sum()))
# audit cross-check of the pick-level numbers (d_t_x, d_t_y, donor) for gen4's own template picks
chk = []
for n in univ:
    pk = p3.loc[n]
    if pk.pick_arm in ("TD", "SA"):
        r = ct[(ct.id == n) & (ct.arm == pk.pick_arm) & (ct["sample"] == int(pk.pick_sample))].iloc[0]
        chk.append((n, r.donor == aud.donor[n], abs(r.d_to_X - aud.d_t_x[n]) if aud.d_t_x[n] == aud.d_t_x[n] else np.nan,
                    abs(r.d_to_OB0 - aud.d_t_y[n]) if aud.d_t_y[n] == aud.d_t_y[n] else np.nan, abs(r.donor_sim_exact - aud.donor_tan_exact[n]),
                    abs(r.core_to_anchor - prev.gen4_core[n]) if prev.gen4_core[n] == prev.gen4_core[n] else np.nan))
chk = pd.DataFrame(chk, columns=["id", "donor_equal", "d_x_diff", "d_y_diff", "donor_sim_diff", "core_diff_vs_agreement_check"])
print(f"CROSS-CHECK vs audit and agreement-check tables for gen4's {len(chk)} template picks among the 57: donor equal {int(chk.donor_equal.sum())}/{len(chk)}; "
      f"max |d_t_x diff| {chk.d_x_diff.max():.4f}; max |d_t_y diff| {chk.d_y_diff.max():.4f}; max |donor sim diff| {chk.donor_sim_diff.max():.5f}; "
      f"max |core diff| {chk.core_diff_vs_agreement_check.max():.6f}")
it["gen4_pick_arm"] = [p3.pick_arm[n] for n in it.index]
it["gen4_pick_gen"] = [p3.pick_gen[n] for n in it.index]
it["gen4_pick_sample"] = [int(p3.pick_sample[n]) for n in it.index]
it["gen4_switched"] = [bool(p3.switched[n]) for n in it.index]
it["gen4_pick_core"] = [prev.gen4_core[n] if n in prev.index else np.nan for n in it.index]
# the L211-only flagged item is not in the previous table: compute directly
for n in it.index:
    if n not in prev.index:
        pk = p3.loc[n]
        r = pd.concat([ct, cr])
        r = r[(r.id == n) & (r.arm == pk.pick_arm) & (r["sample"] == int(pk.pick_sample)) & (r.gen == pk.pick_gen)]
        it.loc[n, "gen4_pick_core"] = float(r.core_to_anchor.iloc[0])
it["gen4_pick_agrees"] = it.gen4_pick_core <= AGREE

# Duplicates, clusters and support among the template candidates of each item
ct["occ_rank_template"] = ct.groupby("id").occ.rank(ascending=False, method="first").astype(int)
ct = ct.sort_values(["id", "occ_rank_template"]).reset_index(drop=True)
ct["dup_of"] = ""
ct["cluster"] = -1
for n in univ:
    sub = ct[ct.id == n]
    objs = {i: sample_obj(r.run, n, int(r["sample"])) for i, r in sub.iterrows()}
    reps = []  # (cluster id, index of representative)
    dups = []
    for i in sub.index:
        dup = None
        for j in sub.index:
            if j >= i:
                break
            d = dist(objs[j], objs[i])
            if d == d and d <= 0.10:
                dup = j
                break
        if dup is not None:
            ct.loc[i, "dup_of"] = f"{ct.arm[dup]}{ct['sample'][dup]}"
            ct.loc[i, "cluster"] = ct.cluster[dup]
            continue
        cl = None
        for cid, rep in reps:
            d = dist(objs[rep], objs[i])
            if d == d and d <= 1.0:
                cl = cid
                break
        if cl is None:
            cl = len(reps)
            reps.append((cl, i))
        ct.loc[i, "cluster"] = cl
ct["is_duplicate"] = ct.dup_of != ""
ct["agrees"] = ct.core_to_anchor <= AGREE

supp = []
for n in univ:
    s = ct[ct.id == n]
    d = s[~s.is_duplicate]
    ag = d[d.agrees]
    r2 = cr[cr.id == n]
    supp.append({"id": n, "n_valid_template": len(s), "n_valid_template_distinct": len(d), "n_pose_clusters_1A": d.cluster.nunique(),
                 "n_agree_template": int(s.agrees.sum()), "n_agree_distinct": len(ag), "n_agree_pose_clusters": ag.cluster.nunique(),
                 "n_donors": s.donor.nunique(), "n_agree_donors": ag.donor.nunique(), "n_valid_td": int((s.arm == "TD").sum()), "n_valid_sa": int((s.arm == "SA").sum()),
                 "n_agree_td": int((s.agrees & (s.arm == "TD")).sum()), "n_agree_sa": int((s.agrees & (s.arm == "SA")).sum()),
                 "support_frac_distinct": (len(ag) / len(d)) if len(d) else np.nan,
                 "n_valid_R2": len(r2), "n_agree_R2": int((r2.core_to_anchor <= AGREE).sum())})
sp = pd.DataFrame(supp).set_index("id")
it = it.join(sp)
ct = ct.merge(sp[["n_valid_template_distinct", "n_agree_distinct", "n_agree_donors", "n_agree_pose_clusters"]], left_on="id", right_index=True, how="left")

# OpenDDE samples
op_pb = pd.read_csv(ROOT / f"predictions/{OPENDDE_RUN}/posebusters_samples.csv")
op_map = pd.read_csv(ROOT / f"predictions/{OPENDDE_RUN}/sample_map.csv")
orows = []
for n in univ:
    a = anchors[n]
    for r in op_pb[op_pb.Molecule_Name == n].itertuples():
        k = int(r.sample)
        core, _, cnote = core_of(a, OPENDDE_RUN, n, k)
        samp = sample_obj(OPENDDE_RUN, n, k)
        pdb = an.sample_pdb(OPENDDE_RUN, n, k)
        orows.append({"id": n, "sample": k, "pose": str(pdb.relative_to(ROOT)), "pose_sha256": sha_file(pdb), "ranking_score": r.confidence, "pb22_table": bool(r.pb_pass),
                      "pb_failed_table": r.pb_failed_checks if isinstance(r.pb_failed_checks, str) else "", "core_to_anchor": core, "band": band(core), "core_note": cnote,
                      "d_to_X": dist(X_S[n], samp), "d_to_OB0": dist(OB_S[n], samp)})
co = pd.DataFrame(orows)
co["agrees"] = co.core_to_anchor <= AGREE
co["rank_by_score"] = co.groupby("id").ranking_score.rank(ascending=False, method="first").astype(int)
print(f"OpenDDE samples for the 57 items: {len(co)} ({co.id.nunique()} items); table-valid {int(co.pb22_table.sum())}; agreeing {int(co.agrees.sum())}; agreeing and table-valid {int((co.agrees & co.pb22_table).sum())}")
cmp_ = pd.read_csv(ROOT / "docs/fresh-eyes-2026-11-18/oddeveto_count_items.csv")
m = co.merge(cmp_[["id", "sample", "core", "valid"]], on=["id", "sample"], how="left")
print(f"cross-check vs oddeveto_count_items.csv (committed count table): core max |diff| {(m.core_to_anchor - m.core).abs().max():.5f} over {int(m.core.notna().sum())} samples; valid flag equal {int((m.pb22_table == m.valid).sum())}/{len(m)}")
it["n_odde_valid"] = co.groupby("id").pb22_table.sum().reindex(it.index).astype(int)
it["n_odde_agree_valid"] = co[co.pb22_table & co.agrees].groupby("id").size().reindex(it.index).fillna(0).astype(int)
it["n_odde_agree_any"] = co[co.agrees].groupby("id").size().reindex(it.index).fillna(0).astype(int)

it.to_csv(OUT / "item_table.csv")
ct.to_csv(OUT / "candidate_table_gen4.csv", index=False)
cr.to_csv(OUT / "candidate_table_r2.csv", index=False)
co.to_csv(OUT / "candidate_table_opendde.csv", index=False)
print("\nitem_table.csv", it.shape, "candidate_table_gen4.csv", ct.shape, "candidate_table_r2.csv", cr.shape, "candidate_table_opendde.csv", co.shape)
