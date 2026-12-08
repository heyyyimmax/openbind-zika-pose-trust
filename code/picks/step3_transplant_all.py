"""Step 3 (label-free): ligand-only transplant into X's own protein file, PoseBusters in both tiers, format check and (for clash-only failures) one frozen-baseline
repair, for EVERY gen4 template candidate that could be a supplier under any variant (agrees with the anchor, not an exact duplicate, item not handedness-excluded,
donor not inverted), and the same member-level checks for the OpenDDE samples that agree. Decisions are NOT taken here.

Run: .venv/bin/python -I data/forecast/ladder-lane-2026-11-25/code/step3_transplant_all.py > data/forecast/ladder-lane-2026-11-25/step3_stdout.txt
Method: transplant maths = common.transplant; PB22 = project redock gate with the SMILES
reference, RMSD columns ignored; PB18 = config dock, no reference. Repair = scripts/repair/repair.py
(v0 baseline), displacement limit 1.0 A (symmetry-aware heavy-atom RMS from the moved pose); only tried when every failed check is a
protein-clash check. Writes only inside its own output folder.
"""
import importlib.util
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import *  # noqa: E402,F401,F403
from posebusters import PoseBusters  # noqa: E402
from rdkit.Chem import rdMolAlign  # noqa: E402
import zip_assemble as za  # noqa: E402

CLASH_CHECKS = {"minimum_distance_to_protein", "volume_overlap_with_protein"}
MAX_DISP = 1.0

it = pd.read_csv(OUT / "item_table.csv").set_index("id")
ct = pd.read_csv(OUT / "candidate_table_gen4.csv")
co = pd.read_csv(OUT / "candidate_table_opendde.csv")
univ, flagged, swapped, grp, kt, aud = load_groups()
smiles, anchors, dev, new, lib_smiles, excluded = load_anchors(univ)
xsha, XM, xpicks = load_x()
seqs = za.construct()
b22, b18 = PoseBusters(config="redock"), PoseBusters(config="dock")
spec = importlib.util.spec_from_file_location("repair_v0", ROOT / "scripts/repair/repair.py")
rep = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rep)
WORK = OUT / "pb_work"
WORK.mkdir(exist_ok=True)
MEM = OUT / "members_candidates"
MEM.mkdir(exist_ok=True)


def prot_atoms(lines):
    xyz, vdw = [], []
    pt = Chem.GetPeriodicTable()
    for l in lines:
        if l.startswith("ATOM"):
            el = (l[76:78].strip() or l[12:16].strip()[0]).capitalize()
            if el == "H":
                continue
            xyz.append([float(l[30:38]), float(l[38:46]), float(l[46:54])])
            vdw.append(pt.GetRvdw(pt.GetAtomicNumber(el)))
    return np.array(xyz), np.array(vdw)


def member_metrics(n, text, wd, xlig_sdf):
    """PB tiers, format check, core to the anchor, distance to X (same frame) and to the OB0 pose, all from the member text itself."""
    c22, c18, lig, prot = run_pb(text, n, smiles[n], wd, b22, b18)
    lm = Chem.MolFromMolFile(str(lig))
    r, t, nres = an.pocket_transform(anchors[n], text.splitlines(True))
    core = an.core_rmsd(lm, lm.GetConformer().GetPositions() @ r + t, anchors[n])
    try:
        dx = float(rdMolAlign.CalcRMS(lm, Chem.MolFromMolFile(str(xlig_sdf)), maxMatches=10000))
    except Exception:  # noqa: BLE001
        dx = float("nan")
    ob = sample_obj("ob0_blind", n, int(it.ob0_sample[n]))
    d_ob = dist(pf.Sample(lig, prot), ob)
    chk = za.check_pdb(text, smiles[n], False, seqs)
    return {"pb22_n": len(c22), "pb22_pass": all(c22.values()), "pb22_failed": ";".join(c for c, v in c22.items() if not v),
            "pb18_n": len(c18), "pb18_pass": all(c18.values()), "pb18_failed": ";".join(c for c, v in c18.items() if not v),
            "core_member": core, "d_to_X_member": dx, "d_to_OB0_member": d_ob, "c142_ok": bool(chk["ok"]), "c142_issues": "; ".join(chk["issues"])}, lig, prot


def assemble_repaired(text, lig_sdf, new_mol, n):
    """Replace the ligand coordinates of a member by the repaired heavy atoms. The repaired mol is in SMILES-template atom order; map to the PDB ligand order by a substructure match."""
    template = Chem.MolFromSmiles(smiles[n])
    lig = Chem.MolFromMolFile(str(lig_sdf))
    match = lig.GetSubstructMatch(template)
    assert match and len(match) == template.GetNumAtoms()
    new_xyz = new_mol.GetConformer().GetPositions()
    lines = text.splitlines(True)
    idx = [i for i, l in enumerate(lines) if l.startswith("HETATM") and l[17:20] == "LIG"]
    assert len(idx) == template.GetNumAtoms()
    out = list(lines)
    for ti, li in enumerate(match):
        x, y, z = new_xyz[ti]
        l = out[idx[li]]
        out[idx[li]] = f"{l[:30]}{x:8.3f}{y:8.3f}{z:8.3f}{l[54:]}"
    return "".join(out)


# X ligand files (frame reference) for the 57 items
xlig = {}
for n in univ:
    wd = WORK / "X_original" / n
    c22, c18, lig, prot = run_pb(XM[n].decode(), n, smiles[n], wd, b22, b18)
    xlig[n] = lig
print("X original member ligand files prepared for", len(xlig), "items")

# gen4 template candidates
todo = ct[(~ct.is_duplicate) & ct.agrees & (~ct.id.map(it.handed_excluded)) & (ct.stereo_item_vs_donor != "inverted")].copy()
print(f"gen4 template candidates to transplant (agree, not duplicate, item handedness-OK, donor not inverted): {len(todo)} over {todo.id.nunique()} items "
      f"(of {len(ct)} candidates; agreeing {int(ct.agrees.sum())}, duplicates {int(ct.is_duplicate.sum())})")
rows = []
for r in todo.itertuples():
    n = r.id
    tag = f"{r.arm}{r.sample}"
    gl = (ROOT / r.pose).read_text().splitlines(True)
    text, info = transplant(XM[n].decode(), gl)
    xl = lig_lines(XM[n].decode().splitlines(True))
    gl_lig = lig_lines(gl)
    names_eq = [l[12:16] + l[76:78] for l in xl] == [l[12:16] + l[76:78] for l in gl_lig]
    wd = WORK / "gen4" / n / tag
    row = {"id": n, "arm": r.arm, "sample": r.sample, "donor": r.donor, **info, "ligand_names_equal_X": names_eq}
    try:
        met, lig, prot = member_metrics(n, text, wd, xlig[n])
    except Exception as exc:  # noqa: BLE001
        row.update({"error": f"{type(exc).__name__}: {exc}", "pb22_pass": False, "pb18_pass": False, "final_valid": False})
        rows.append(row)
        print(n[-3:], tag, "ERROR", exc, flush=True)
        continue
    row.update(met)
    member = MEM / f"{n}_{tag}_transplant.pdb"
    member.write_text(text)
    row["member_file"] = str(member.relative_to(ROOT))
    row["repair_tried"] = False
    final_text, final_met = text, met
    fails = set(met["pb22_failed"].split(";")) | set(met["pb18_failed"].split(";"))
    fails.discard("")
    if (not (met["pb22_pass"] and met["pb18_pass"])) and fails and fails <= CLASH_CHECKS:
        row["repair_tried"] = True
        pxyz, pvdw = prot_atoms(text.splitlines(True))
        lm = Chem.MolFromMolFile(str(lig))
        try:
            newm = rep.repair(Chem.Mol(lm), pxyz, pvdw, smiles[n])
        except Exception as exc:  # noqa: BLE001
            newm = None
            row["repair_error"] = f"{type(exc).__name__}: {exc}"
        if newm is None:
            row["repair_result"] = "repair returned None"
        else:
            try:
                disp = float(rdMolAlign.CalcRMS(Chem.RemoveHs(newm), Chem.RemoveHs(lm), maxMatches=10000))
            except Exception:  # noqa: BLE001
                disp = float("nan")
            rtext = assemble_repaired(text, lig, newm, n)
            rmet, _, _ = member_metrics(n, rtext, WORK / "gen4_repaired" / n / tag, xlig[n])
            row.update({"repair_disp_A": disp, "repair_pb22_pass": rmet["pb22_pass"], "repair_pb18_pass": rmet["pb18_pass"],
                        "repair_pb22_failed": rmet["pb22_failed"], "repair_pb18_failed": rmet["pb18_failed"], "repair_core": rmet["core_member"],
                        "repair_d_to_X": rmet["d_to_X_member"], "repair_d_to_OB0": rmet["d_to_OB0_member"], "repair_c142_ok": rmet["c142_ok"]})
            ok = rmet["pb22_pass"] and rmet["pb18_pass"] and disp <= MAX_DISP and rmet["c142_ok"]
            row["repair_result"] = "accepted" if ok else "rejected"
            rfile = MEM / f"{n}_{tag}_transplant_repaired.pdb"
            rfile.write_text(rtext)
            row["repaired_member_file"] = str(rfile.relative_to(ROOT))
            if ok:
                final_text, final_met = rtext, rmet
    row["final_is_repaired"] = bool(row.get("repair_result") == "accepted")
    row["final_pb22_pass"], row["final_pb18_pass"] = final_met["pb22_pass"], final_met["pb18_pass"]
    row["final_core"], row["final_d_to_X"], row["final_d_to_OB0"] = final_met["core_member"], final_met["d_to_X_member"], final_met["d_to_OB0_member"]
    row["final_c142_ok"] = final_met["c142_ok"]
    row["final_member_file"] = row.get("repaired_member_file") if row["final_is_repaired"] else row["member_file"]
    row["final_valid"] = bool(final_met["pb22_pass"] and final_met["pb18_pass"] and final_met["c142_ok"])
    rows.append(row)
    print(f"{n[-3:]} {tag:4s} donor {r.donor} fit {info['pocket_CA_fit_A']:.2f} ({info['pocket_res_used']} res) PB22 {'pass' if met['pb22_pass'] else 'FAIL ' + met['pb22_failed']} "
          f"PB18 {'pass' if met['pb18_pass'] else 'FAIL ' + met['pb18_failed']} core {r.core_to_anchor:.2f}->{met['core_member']:.2f} dX {met['d_to_X_member']:.2f} "
          f"{'repair ' + str(row.get('repair_result')) if row['repair_tried'] else ''} final_valid {row['final_valid']}", flush=True)
tp = pd.DataFrame(rows)
tp.to_csv(OUT / "transplant_candidates.csv", index=False)
print(f"\ntransplanted {len(tp)}; PB22 pass as moved {int(tp.pb22_pass.sum())}; PB18 pass as moved {int(tp.pb18_pass.sum())}; both pass as moved {int((tp.pb22_pass & tp.pb18_pass).sum())}; "
      f"repair tried {int(tp.repair_tried.sum())}, accepted {int((tp.repair_result == 'accepted').sum())}; final valid {int(tp.final_valid.sum())}")
print("failed checks as moved (PB22):", dict(Counter(c for s in tp.pb22_failed.fillna("") for c in s.split(";") if c)))
print("failed checks as moved (PB18):", dict(Counter(c for s in tp.pb18_failed.fillna("") for c in s.split(";") if c)))
print("ligand atom names equal X's ligand:", tp.ligand_names_equal_X.value_counts().to_dict(), "; CONECT bond set (by atom position) differs from X's, so rebuilt from the donor-frame file (done for all members):",
      tp.conect_regenerated_vs_X.value_counts().to_dict(), "; CONECT bond length range %.2f to %.2f A" % (tp.conect_bond_len_min_A.min(), tp.conect_bond_len_max_A.max()))
print("pocket C-alpha fit A: median %.2f max %.2f; internal-distance change max %.4f" % (tp.pocket_CA_fit_A.median(), tp.pocket_CA_fit_A.max(), tp.max_internal_distance_change_A.max()))

# OpenDDE samples as zip members (no transplant)
od = co[(co.agrees) & (~co.id.map(it.handed_excluded))].copy()
print(f"\nOpenDDE agreeing samples of handedness-OK items: {len(od)} over {od.id.nunique()} items (table-valid {int(od.pb22_table.sum())})")
orows = []
for r in od.itertuples():
    n = r.id
    text = (ROOT / r.pose).read_text()
    wd = WORK / "opendde" / n / f"s{r.sample}"
    met, lig, prot = member_metrics(n, text, wd, xlig[n])
    # d to X in the OpenDDE file's own frame: the pocket-fit distance computed in step 1 is the meaningful one
    orows.append({"id": n, "sample": r.sample, "pose": r.pose, "ranking_score": r.ranking_score, "pb22_table": r.pb22_table, **met, "d_to_X_pocketfit": r.d_to_X,
                  "core_table": r.core_to_anchor, "valid_as_member": bool(met["pb22_pass"] and met["pb18_pass"] and met["c142_ok"])})
    print(f"{n[-3:]} OpenDDE s{r.sample} table-valid {r.pb22_table} PB22 {'pass' if met['pb22_pass'] else 'FAIL ' + met['pb22_failed']} PB18 {'pass' if met['pb18_pass'] else 'FAIL ' + met['pb18_failed']} "
          f"core {r.core_to_anchor:.2f} (member {met['core_member']:.2f}) c142 {met['c142_ok']}", flush=True)
odf = pd.DataFrame(orows)
odf.to_csv(OUT / "opendde_members_checked.csv", index=False)
print(f"OpenDDE members checked {len(odf)}; valid as member (PB22 and PB18 and the member check) {int(odf.valid_as_member.sum())}; table-valid and member-valid agree: "
      f"{int((odf.pb22_table == odf.pb22_pass).sum())}/{len(odf)}")
