"""Step 5 (label-free): final per-item decision table (ladder_decisions.csv) for the default lane: chosen member, member-level checks, support, reason codes,
TD/SA status diagnostics, pose-to-pose distances between suppliers, and overlap tables. Reads the step-1, step-3 and step-4 outputs; recomputes nothing about the rules.

Run: .venv/bin/python -I data/forecast/ladder-lane-2026-11-25/code/step5_final_table.py > data/forecast/ladder-lane-2026-11-25/step5_stdout.txt
"""
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import *  # noqa: E402,F401,F403

it = pd.read_csv(OUT / "item_table.csv").set_index("id")
ct = pd.read_csv(OUT / "candidate_table_gen4.csv")
tp = pd.read_csv(OUT / "transplant_candidates.csv").set_index(["id", "arm", "sample"])
odf = pd.read_csv(OUT / "opendde_members_checked.csv")
ld = pd.read_csv(OUT / "ladder_decisions_prelim.csv").set_index("item")
bi = pd.read_csv(OUT / "sensitivities_by_item.csv").set_index("id")
dry = pd.read_csv(ROOT / "data/forecast/final-zip-dryrun-2026-11-25/posebusters_both_tiers.csv")
dry = dry[dry.group == "swap_Yprime"].set_index("id")
dsrc = pd.read_csv(ROOT / "data/forecast/final-zip-dryrun-2026-11-25/lane_A18_Yprime_sources.csv").set_index("Molecule_Name")
univ, flagged, swapped, grp, kt, aud = load_groups()
G4 = ROOT / "data/gen4/blind"
lane_A = set(swapped)

# ---- TD / SA status diagnostics (why gen4 may have no candidate)
pbtd = pd.read_csv(ROOT / "predictions/gen4_blind_td/posebusters_samples.csv")
pbsa = pd.read_csv(ROOT / "predictions/gen4_blind_sa/posebusters_samples.csv")
diag = {}
for n in univ:
    d = {}
    tt = G4 / f"targets/{n}.json"
    if not tt.exists():
        d["td_status"] = "no TD target (no usable anchor with a shared core in gen4's library)"
        d["td_donor_planned"] = ""
    else:
        t = json.loads(tt.read_text())
        raw = json.loads((G4 / f"td_raw/{n}.json").read_text())
        d["td_donor_planned"] = t["anchor"]
        nconf, nposes = raw["log"]["conformers"], len(raw["poses"])
        npb = int(pbtd[(pbtd.Molecule_Name == n)].pb_pass.sum())
        nvalid = int(it.n_valid_td[n])
        if nconf == 0:
            d["td_status"] = "TD built no pose: 0 conformers embedded on the tether"
        elif nposes == 0:
            d["td_status"] = f"TD built no pose: {nconf} conformers, none kept"
        elif nvalid == 0:
            d["td_status"] = f"TD built {nposes} poses, none passed PoseBusters (clash with the donor protein)"
        else:
            d["td_status"] = f"TD {nvalid} valid candidates (donor {t['anchor']})"
    st = G4 / f"sa_targets/{n}.json"
    if not st.exists():
        d["sa_status"] = "no SA targets file"
    else:
        s = json.loads(st.read_text())
        nt = len(s["templates"])
        if nt == 0:
            d["sa_status"] = "SA: no template at Tanimoto >= 0.25"
        else:
            nvalid = int(it.n_valid_sa[n])
            nraw = len(json.loads((G4 / f"sa_raw/{n}.json").read_text())["poses"]) if (G4 / f"sa_raw/{n}.json").exists() else 0
            d["sa_status"] = f"SA {nvalid} valid candidates from {nt} templates ({nraw} raw poses)" if nvalid else f"SA built {nraw} poses from {nt} templates, none passed PoseBusters"
    diag[n] = d
dg = pd.DataFrame(diag).T

# ---- chosen member details
rows = []
objs = {}
for n in univ:
    r = ld.loc[n].to_dict()
    rung = r["rung_chosen"]
    out = {"item": n, "group": r["group"], "our_pick_model": r["x_pick"], "x_core_to_anchor_A": r["x_core_to_anchor"], "anchor": r["anchor"], "anchor_similarity": r["anchor_sim"],
           "anchor_in_gen4_139_library": r["anchor_in_gen4_library"], "anchor_stereo_vs_item": r["anchor_stereo_vs_item"], "handedness_excluded": r["handedness_excluded"],
           "in_laneAprime": r["in_laneAprime"], "rung_chosen": rung, "supplier": r["supplier"] if rung != "X" else "keep X"}
    if rung == "D":
        k = int(r["supplier"].split("s")[-1])
        o = odf[(odf.id == n) & (odf["sample"] == k)].iloc[0]
        out.update({"pose_file": o.pose, "member_note": "OpenDDE sample file as is (full construct protein)", "core_to_anchor_member_A": o.core_member, "donor": "", "donor_is_anchor": "",
                    "donor_similarity": np.nan, "tether_dev_A": np.nan, "pb22_after": "pass" if o.pb22_pass else "FAIL " + o.pb22_failed, "pb18_after": "pass" if o.pb18_pass else "FAIL " + o.pb18_failed,
                    "d_to_X_A": o.d_to_X_pocketfit, "d_to_OB0_A": o.d_to_OB0_member, "repaired": False, "c142_ok": bool(o.c142_ok)})
        objs[(n, "D")] = sample_obj(OPENDDE_RUN, n, k)
    elif rung == "G":
        arm, k = r["supplier"].split()[1], int(r["supplier"].split("s")[-1])
        t = tp.loc[(n, arm, k)]
        c = ct[(ct.id == n) & (ct.arm == arm) & (ct["sample"] == k)].iloc[0]
        out.update({"pose_file": c.pose, "member_note": "ligand moved rigidly into X's own protein file" + (" then repaired (frozen baseline repair)" if bool(t.final_is_repaired) else ""),
                    "core_to_anchor_member_A": t.final_core, "donor": c.donor, "donor_is_anchor": bool(c.donor_is_anchor), "donor_similarity": c.donor_sim_exact,
                    "tether_dev_A": c.tether_dev_A, "pb22_after": "pass" if t.final_pb22_pass else "FAIL", "pb18_after": "pass" if t.final_pb18_pass else "FAIL",
                    "d_to_X_A": t.final_d_to_X, "d_to_OB0_A": t.final_d_to_OB0, "repaired": bool(t.final_is_repaired), "c142_ok": bool(t.final_c142_ok),
                    "pocket_CA_fit_A": t.pocket_CA_fit_A, "pocket_res_used": t.pocket_res_used, "repair_disp_A": t.get("repair_disp_A", np.nan) if bool(t.final_is_repaired) else np.nan,
                    "gen4_occ": c.occ, "supplier_is_gen4_frozen_own_pick": bool(c.is_gen4_pick)})
        wd = "gen4_repaired" if bool(t.final_is_repaired) else "gen4"
        objs[(n, "G")] = pf.Sample(OUT / "pb_work" / wd / n / f"{arm}{k}" / f"{n}_lig.sdf", OUT / "pb_work" / wd / n / f"{arm}{k}" / f"{n}_prot.pdb")
    elif rung == "O":
        k = int(it.ob0_sample[n])
        out.update({"pose_file": str(dsrc.y_path[n]), "member_note": "stamped OpenBind-0 chosen sample as is (lane A')", "core_to_anchor_member_A": it.ob0_core[n], "donor": "", "donor_is_anchor": "",
                    "donor_similarity": np.nan, "tether_dev_A": np.nan, "pb22_after": "pass" if dry.pb22_pass[n] else "FAIL " + str(dry.pb22_failed[n]),
                    "pb18_after": "pass" if dry.pb18_pass[n] else "FAIL " + str(dry.pb18_failed[n]), "d_to_X_A": it.d_ob0_x_table[n], "d_to_OB0_A": 0.0, "repaired": False, "c142_ok": True})
        objs[(n, "O")] = sample_obj("ob0_blind", n, k)
    # supplier availability independent of order (default parameters)
    out.update({"gen4_could_supply": bool(ld.loc[n, "gen4_supplies_default"]), "opendde_could_supply": bool(ld.loc[n, "opendde_supplies"]), "ob0_could_supply_laneAprime": bool(ld.loc[n, "ob0_supplies_laneA"])})
    out.update({"n_valid_template": r["n_valid_template"], "n_valid_template_distinct": r["n_valid_template_distinct"], "n_agree_template_distinct": r["n_agree_template_distinct"],
                "n_agree_pose_clusters": r["n_agree_pose_clusters"], "n_pose_clusters": r["n_pose_clusters"], "n_agree_donors": r["n_agree_donors"], "n_donors": r["n_donors"], "support_frac": r["support_frac"],
                "n_opendde_valid": r["n_opendde_valid"], "n_opendde_agree_valid": r["n_opendde_agree_valid"], "n_opendde_agree_any": r["n_opendde_agree_any"],
                "gen4_frozen_own_pick": r["gen4_own_pick"], "gen4_frozen_own_pick_agrees": r["gen4_own_pick_agrees"]})
    out["reason_code_no_gen4_supplier_default"] = "" if out["gen4_could_supply"] else r["reason_code_no_gen4_supplier_default"]
    out["reason_code_no_gen4_supplier_no_floor"] = r["reason_code_no_gen4_supplier_nofloor"] if isinstance(r["reason_code_no_gen4_supplier_nofloor"], str) else ""
    out["reason_detail"] = r["reason_detail"] if isinstance(r["reason_detail"], str) else ""
    out["td_status"], out["sa_status"], out["td_donor_planned"] = dg.td_status[n], dg.sa_status[n], dg.td_donor_planned[n]
    for v in ("lead_order_G_first", "no_floor", "cap_N1", "cap_N5", "TD_tether_le_0.5", "floor_plus_support2donors", "without_OpenDDE", "without_OB0", "no_move_condition", "pure_OB0_lane_Aprime"):
        out["rung_if_" + v] = bi.loc[n, v]
    rows.append(out)
fin = pd.DataFrame(rows).set_index("item")
# fix the reason column for items G can supply but another rung took
fin["gen4_supplier_if_G_only_default"] = [bi.loc[n, "G_only_floor"] for n in fin.index]
fin.to_csv(OUT / "ladder_decisions.csv")
print("ladder_decisions.csv rows:", len(fin), "; rung counts:", fin.rung_chosen.value_counts().to_dict())

# ---- pose-to-pose distances between suppliers where two or more could supply (default parameters, floor 0.40 for G)
sup = pd.read_csv(OUT / "suppliers_by_item.csv").set_index("id")


def g_sample(n, arm, k):
    t = tp.loc[(n, arm, k)]
    wd = "gen4_repaired" if bool(t.final_is_repaired) else "gen4"
    return pf.Sample(OUT / "pb_work" / wd / n / f"{arm}{k}" / f"{n}_lig.sdf", OUT / "pb_work" / wd / n / f"{arm}{k}" / f"{n}_prot.pdb")


dd = []
for n in univ:
    if it.handed_excluded[n]:
        continue
    have = {}
    if sup.D_sample[n] >= 0:
        have["D"] = sample_obj(OPENDDE_RUN, n, int(sup.D_sample[n]))
    if sup.G_floor_sample[n] >= 0:
        have["G"] = g_sample(n, sup.G_floor_arm[n], int(sup.G_floor_sample[n]))
    if bool(sup.O_available[n]):
        have["O"] = sample_obj("ob0_blind", n, int(it.ob0_sample[n]))
    if len(have) >= 2:
        r = {"item": n, "suppliers": "".join(sorted(have))}
        for a, b in (("D", "G"), ("D", "O"), ("G", "O")):
            if a in have and b in have:
                r[f"d_{a}_{b}_A"] = dist(have[a], have[b])
        dd.append(r)
dd = pd.DataFrame(dd).set_index("item")
dd.to_csv(OUT / "supplier_pairwise_distances.csv")
print("\nitems where at least two rungs could supply (floor 0.40 on G):", len(dd), dd.suppliers.value_counts().to_dict())
for c in ("d_D_G_A", "d_D_O_A", "d_G_O_A"):
    if c in dd:
        v = dd[c].dropna()
        print(f"  {c}: n={len(v)} median {v.median():.2f} A, range {v.min():.2f} to {v.max():.2f}; within 2.0 A: {int((v <= 2.0).sum())}")

# ---- overlap tables
print("\nDEFAULT lane by group (rows) and rung (columns):")
print(pd.crosstab(fin.group, fin.rung_chosen).to_string())
print("\nDEFAULT lane versus lane A' (18 OB0 swaps):")
print(pd.crosstab(fin.in_laneAprime, fin.rung_chosen).to_string())
print("\nreason codes (items with no gen4 supplier; default floor 0.40) by group:")
nog = fin[~fin.gen4_could_supply]
print(pd.crosstab(nog.group, nog.reason_code_no_gen4_supplier_default).to_string())
print("\nreason codes (no floor) by group:")
nog2 = fin[fin.reason_code_no_gen4_supplier_no_floor != ""]
print(pd.crosstab(nog2.group, nog2.reason_code_no_gen4_supplier_no_floor).to_string())
print("\nTD status among items with no gen4 supplier (no floor):", dict(Counter(nog2.td_status.str.split(" (", regex=False).str[0].str.replace(r"\d+", "N", regex=True))))
print("SA status among items with no gen4 supplier (no floor):", dict(Counter(nog2.sa_status.str.replace(r"\d+", "N", regex=True))))
print("anchor not in gen4's 139-crystal library:", fin[~fin.anchor_in_gen4_139_library][["anchor", "rung_chosen", "supplier"]].to_dict("index"))
chosen = fin[fin.rung_chosen != "X"]
print("\nCHOSEN members: rung counts", chosen.rung_chosen.value_counts().to_dict(), "; PB22 after:", Counter(chosen.pb22_after.str[:4]), "; PB18 after:", Counter(chosen.pb18_after.str[:4]))
g = chosen[chosen.rung_chosen == "G"]
print("gen4 suppliers: arm", Counter(g.supplier.str.split().str[1]), "; donor = anchor:", int(g.donor_is_anchor.astype(bool).sum()), "of", len(g), "; repaired:", int(g.repaired.sum()),
      "; supplier is gen4's frozen own pick:", int(g.supplier_is_gen4_frozen_own_pick.sum()), "; donor similarity median %.2f min %.2f" % (g.donor_similarity.median(), g.donor_similarity.min()))
print("core to anchor of the chosen members: median %.2f max %.2f; d to X: median %.2f min %.2f" % (chosen.core_to_anchor_member_A.median(), chosen.core_to_anchor_member_A.max(), chosen.d_to_X_A.median(), chosen.d_to_X_A.min()))
