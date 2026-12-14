"""Step 4 (label-free): apply the declared rules (RULES-declared.md v1 + v2) mechanically to the step-1 and step-3 tables.

Run: .venv/bin/python -I data/forecast/ladder-lane-2026-11-25/code/step4_decide.py > data/forecast/ladder-lane-2026-11-25/step4_stdout.txt
Writes ladder_decisions_prelim.csv (default lane, 57 rows; step 5 writes the final ladder_decisions.csv), suppliers_by_item.csv, sensitivities_by_item.csv and sensitivities_summary.csv.
The parameters of every variant are written in this file before it is run; the default lane is VARIANTS['default'].
"""
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import *  # noqa: E402,F401,F403

RULES_V2_SHA = (CODE / "rules_v2.sha256").read_text().split()[0]
assert sha_file(OUT / "RULES-declared.md") == RULES_V2_SHA, "rules file changed since v2"
assert (OUT / "RULES-declared.md").read_bytes().startswith((CODE / "RULES-declared.v1.copy.md").read_bytes())
print("rules file SHA-256 (v2):", RULES_V2_SHA, "; v1 is a byte prefix:", True)

it = pd.read_csv(OUT / "item_table.csv").set_index("id")
ct = pd.read_csv(OUT / "candidate_table_gen4.csv")
tp = pd.read_csv(OUT / "transplant_candidates.csv")
odf = pd.read_csv(OUT / "opendde_members_checked.csv")
univ, flagged, swapped, grp, kt, aud = load_groups()
lane_A = set(it[it.k_card_L211 & ~it.handed_excluded].index)
assert lane_A == set(swapped)

ct["rank_nd"] = ct[~ct.is_duplicate].groupby("id").cumcount() + 1
tpi = tp.set_index(["id", "arm", "sample"])
DEFAULT = dict(order="DGO", floor=0.40, N=3, S_donors=0, move=True, tether_max=None, use_D=True, use_G=True, use_O=True, D_min_agree=1)
VARIANTS = {
    "default": DEFAULT,
    "no_floor": {**DEFAULT, "floor": None},
    "floor_plus_support2donors": {**DEFAULT, "S_donors": 2},
    "lead_order_G_first": {**DEFAULT, "order": "GDO"},
    "no_move_condition": {**DEFAULT, "move": False},
    "TD_tether_le_0.5": {**DEFAULT, "tether_max": 0.5},
    "cap_N1": {**DEFAULT, "N": 1},
    "cap_N5": {**DEFAULT, "N": 5},
    "without_OpenDDE": {**DEFAULT, "use_D": False},
    "without_OB0": {**DEFAULT, "use_O": False},
    "no_floor_G_first": {**DEFAULT, "floor": None, "order": "GDO"},
    "G_only_floor": {**DEFAULT, "use_D": False, "use_O": False},
    "G_only_no_floor": {**DEFAULT, "use_D": False, "use_O": False, "floor": None},
    "pure_OB0_lane_Aprime": {**DEFAULT, "use_D": False, "use_G": False},
    # added after the default per-item table had been seen (post-hoc sensitivities, not forks of the default):
    "POSTHOC_D_needs_2_agreeing_samples": {**DEFAULT, "D_min_agree": 2},
    "POSTHOC_lead_lane_G_then_O_no_floor": {**DEFAULT, "use_D": False, "floor": None},
}
STAGES = ["DONOR_INVERTED", "TEMPLATE_DISAGREES", "DONOR_BELOW_FLOOR", "TETHER_OR_SUPPORT", "TRANSPLANT_INVALID", "POST_TRANSPLANT_DISAGREES", "DOES_NOT_MOVE_PICK"]


def eval_candidate(n, r, p):
    """Return (None if it passes else the failing stage name, details dict)."""
    if r.stereo_item_vs_donor == "inverted":
        return "DONOR_INVERTED", {}
    if not r.agrees:
        return "TEMPLATE_DISAGREES", {}
    if p["floor"] is not None and r.donor_sim_exact < p["floor"]:
        return "DONOR_BELOW_FLOOR", {}
    if p["tether_max"] is not None and r.arm == "TD" and r.tether_dev_A > p["tether_max"]:
        return "TETHER_OR_SUPPORT", {}
    if p["S_donors"] and it.n_agree_donors[n] < p["S_donors"]:
        return "TETHER_OR_SUPPORT", {}
    key = (n, r.arm, r.sample)
    if key not in tpi.index:
        return "TRANSPLANT_INVALID", {"why": "not transplanted"}
    t = tpi.loc[key]
    if not bool(t.final_valid):
        why = "clash, repair rejected" if bool(t.repair_tried) else ("failed " + str(t.pb22_failed) if isinstance(t.pb22_failed, str) else "failed")
        return "TRANSPLANT_INVALID", {"why": why}
    if not t.final_core <= AGREE:
        return "POST_TRANSPLANT_DISAGREES", {}
    if p["move"] and not t.final_d_to_X > DISAGREE:
        return "DOES_NOT_MOVE_PICK", {}
    return None, {}


def g_decide(n, p):
    sub = ct[(ct.id == n) & (~ct.is_duplicate)].sort_values("rank_nd")
    if len(sub) == 0:
        return None, "NO_VALID_TEMPLATE", {}
    top = sub[sub.rank_nd <= p["N"]]
    best_stage, best_reach, details = None, -1, {}
    for r in top.itertuples():
        stage, det = eval_candidate(n, r, p)
        if stage is None:
            return r, None, det
        reach = STAGES.index(stage)
        if reach > best_reach:
            best_stage, best_reach, details = stage, reach, det
    if best_stage == "TEMPLATE_DISAGREES":
        beyond = sub[(sub.rank_nd > p["N"]) & sub.agrees]
        if len(beyond):
            best_stage = "AGREES_ONLY_BEYOND_CAP"
    return None, best_stage, details


def d_decide(n, p):
    s = odf[(odf.id == n)]
    if int((s.valid_as_member & (s.core_member <= AGREE)).sum()) < p.get("D_min_agree", 1):
        return None
    ok = s[s.valid_as_member & (s.core_member <= AGREE) & (s.d_to_X_pocketfit > DISAGREE)]
    if len(ok) == 0:
        return None
    return ok.sort_values(["ranking_score", "sample"], ascending=[False, True]).iloc[0]


def o_decide(n):
    return n in lane_A


def decide(n, p):
    out = {"id": n, "rung": "X", "reason_G": "", "G_available": False, "D_available": False, "O_available": False, "reason_G_detail": ""}
    if it.handed_excluded[n]:
        out["reason_G"] = "H_RACEMATE_ANCHOR" if it.anchor_racemate[n] else "H_ANCHOR_INVERTED"
        out["reason_all"] = out["reason_G"]
        return out
    g_row, g_reason, g_det = g_decide(n, p) if p["use_G"] else (None, "G_OFF", {})
    d_row = d_decide(n, p) if p["use_D"] else None
    o_ok = o_decide(n) if p["use_O"] else False
    out["G_available"], out["D_available"], out["O_available"] = g_row is not None, d_row is not None, bool(o_ok)
    out["reason_G"] = "" if g_row is not None else str(g_reason)
    out["reason_G_detail"] = g_det.get("why", "") if g_row is None else ""
    for rung in p["order"]:
        if rung == "D" and d_row is not None:
            out.update({"rung": "D", "supplier": f"OpenDDE s{int(d_row['sample'])}", "sample": int(d_row["sample"])})
            return out
        if rung == "G" and g_row is not None:
            out.update({"rung": "G", "supplier": f"gen4 {g_row.arm} s{g_row.sample}", "arm": g_row.arm, "sample": int(g_row.sample)})
            return out
        if rung == "O" and o_ok:
            out.update({"rung": "O", "supplier": f"OB0 s{int(it.ob0_sample[n])}", "sample": int(it.ob0_sample[n])})
            return out
    return out


# All variants
byitem = {}
summ = []
for v, p in VARIANTS.items():
    dec = pd.DataFrame([decide(n, p) for n in univ]).set_index("id")
    byitem[v] = dec
    c = dec.rung.value_counts().to_dict()
    swapped_items = dec[dec.rung != "X"]
    summ.append({"variant": v, "params": json.dumps(p), "D": c.get("D", 0), "G": c.get("G", 0), "O": c.get("O", 0), "keep_X": c.get("X", 0), "items_changed_vs_X": len(swapped_items),
                 "changed_inside_laneAprime": int(swapped_items.index.isin(list(lane_A)).sum()), "changed_outside_laneAprime": int((~swapped_items.index.isin(list(lane_A))).sum()),
                 "laneAprime_items_kept_X": int((dec.loc[list(lane_A)].rung == "X").sum())})
sm = pd.DataFrame(summ)
sm.to_csv(OUT / "sensitivities_summary.csv", index=False)
pd.DataFrame({v: d.rung for v, d in byitem.items()}).to_csv(OUT / "sensitivities_by_item.csv")
print("\nVARIANT SUMMARY (57 universe items; rung counts: D = OpenDDE, G = gen4 template, O = OpenBind-0, X = keep the 7 Nov pick)")
print(sm.drop(columns=["params"]).to_string(index=False))

# Who could supply, independent of order (for the overlap tables)
sup = pd.DataFrame(index=univ)
gf, gn, dd_ = byitem["G_only_floor"], byitem["G_only_no_floor"], byitem["without_OB0"]
sup["G_floor_arm"] = [gf.loc[n].get("arm") if gf.loc[n].rung == "G" else "" for n in univ]
sup["G_floor_sample"] = [int(gf.loc[n]["sample"]) if gf.loc[n].rung == "G" else -1 for n in univ]
sup["G_nofloor_arm"] = [gn.loc[n].get("arm") if gn.loc[n].rung == "G" else "" for n in univ]
sup["G_nofloor_sample"] = [int(gn.loc[n]["sample"]) if gn.loc[n].rung == "G" else -1 for n in univ]
dby = {n: d_decide(n, DEFAULT) if not it.handed_excluded[n] else None for n in univ}
sup["D_sample"] = [int(dby[n]["sample"]) if dby[n] is not None else -1 for n in univ]
sup["O_available"] = [bool(n in lane_A) for n in univ]
sup.index.name = "id"
sup.to_csv(OUT / "suppliers_by_item.csv")

# Default lane table
dec = byitem["default"]
rows = []
for n in univ:
    d = dec.loc[n]
    row = {"item": n, "group": grp[n], "x_pick": f"{it.x_source[n]} s{it.x_sample[n]}", "x_core_to_anchor": round(it.x_core[n], 3), "anchor": it.anchor[n],
           "anchor_sim": round(it.anchor_sim[n], 3), "anchor_in_gen4_library": bool(it.anchor_in_gen4_library[n]), "anchor_new_public_ref": bool(it.anchor_is_new_public_ref[n]),
           "anchor_stereo_vs_item": it.stereo_item_vs_anchor[n], "anchor_racemate": bool(it.anchor_racemate[n]), "handedness_excluded": bool(it.handed_excluded[n]),
           "in_laneAprime": n in lane_A, "rung_chosen": d.rung, "supplier": d.get("supplier", "keep X"), "reason_code_no_gen4_supplier_default": d.reason_G if d.rung != "G" else "",
           "reason_detail": d.get("reason_G_detail", "") if d.rung != "G" else "", "reason_code_no_gen4_supplier_nofloor": "",
           "gen4_supplies_default": bool(d.get("G_available", False)), "opendde_supplies": bool(d.get("D_available", False)), "ob0_supplies_laneA": bool(d.get("O_available", False)),
           "n_valid_template": int(it.n_valid_template[n]), "n_valid_template_distinct": int(it.n_valid_template_distinct[n]), "n_agree_template_distinct": int(it.n_agree_distinct[n]),
           "n_agree_pose_clusters": int(it.n_agree_pose_clusters[n]), "n_pose_clusters": int(it.n_pose_clusters_1A[n]), "n_agree_donors": int(it.n_agree_donors[n]), "n_donors": int(it.n_donors[n]),
           "support_frac": round(float(it.support_frac_distinct[n]), 3) if it.support_frac_distinct[n] == it.support_frac_distinct[n] else np.nan,
           "n_opendde_valid": int(it.n_odde_valid[n]), "n_opendde_agree_valid": int(it.n_odde_agree_valid[n]), "n_opendde_agree_any": int(it.n_odde_agree_any[n]),
           "gen4_own_pick": f"{it.gen4_pick_arm[n]} {it.gen4_pick_gen[n]} s{it.gen4_pick_sample[n]}", "gen4_own_pick_agrees": bool(it.gen4_pick_agrees[n]),
           "ob0_y_valid_22": bool(it.ob0_valid_table[n]), "ob0_core": round(it.ob0_core[n], 3)}
    rows.append(row)
# The no-floor reason column uses the no_floor variant's G-availability
dec_nf = byitem["no_floor"]
for row in rows:
    n = row["item"]
    row["reason_code_no_gen4_supplier_nofloor"] = "" if bool(dec_nf.loc[n].get("G_available", False)) else str(dec_nf.loc[n].reason_G)
ld = pd.DataFrame(rows).set_index("item")
ld.to_csv(OUT / "ladder_decisions_prelim.csv")
print("\nDEFAULT lane rung counts:", ld.rung_chosen.value_counts().to_dict())
print("reason codes with floor 0.40 (items with no gen4 supplier):", dict(Counter(ld[~ld.gen4_supplies_default].reason_code_no_gen4_supplier_default)))
print("reason codes without floor (items with no gen4 supplier):", dict(Counter(ld[ld.reason_code_no_gen4_supplier_nofloor != ""].reason_code_no_gen4_supplier_nofloor)))
