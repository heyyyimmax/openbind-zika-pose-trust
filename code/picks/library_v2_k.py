"""Anchors and swap cells K under three libraries (PREREG-libraryv2-2026-11-19.md v2). Label-free: no outcome, no leaderboard value.

  nice -n 10 .venv/bin/python -I scripts/library_v2_k.py > logs/library_v2_k.txt

Re-implements the anchor routine of scripts/trust_v2_freeze.py:anchors_for for an arbitrary library table (explicit tie key (-Tanimoto, name),
MCS cache with the canceled flag), with core RMSD of a pose to the anchor core as in scripts/analogue.py. Y' validity and d(X,Y') are read from
the archived 18 Nov table (library independent).
v2 (Deviation 1, PREREG-libraryv2-DEVIATION1-2026-11-19.md): the SMILES template of a library ligand has its explicit stereo-defining hydrogen removed
(RDKit: the template must have no explicit hydrogens); `--hfix off` reproduces the first run (v1, scripts/library_v2_k_v1.py) for regression.
Adds the sensitivity library L211-inrange (new references with at most 35 heavy atoms, the largest dev ligand). The L63 reproduction (K18 = 24 with the same ids; K_card = 21) must hold before L140 and L211
are computed; otherwise the script stops and prints the discrepancy.
"""
import csv
import datetime
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem, rdFMCS
from rdkit.Chem.inchi import MolToInchiKey

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import analogue as an  # noqa: E402
from gentest_anchors import FP, MIN_CORE, MIN_FRAC  # noqa: E402

RDLogger.DisableLog("rdApp.*")
HFIX = not ("--hfix" in sys.argv and sys.argv[sys.argv.index("--hfix") + 1] == "off")
PS = Chem.RemoveHsParameters()
PS.removeDefiningBondStereo = True
MAX_DEV_HEAVY = 35
LIB2 = ROOT / "data/library_v2"
ITEMS = ROOT / "docs/fresh-eyes-2026-11-18/items_neutral.csv"
LOG = ROOT / "data/swapcheck/LOOKS.log"
PICKS = ROOT / "data/forecast/freshzip_2026-11-07b/picks_2026-11-07b.csv"
SEL = ROOT / "predictions/ob0_blind/selection_summary.csv"
BLIND = ROOT / "data/raw/openbind-blind-challenge-1-TEST-BLINDED.csv"
RUN = {"boltz2": "interim_potentials_modal", "protenix": "protenix_blind", "ft": "fragblind_ft/ftpilot_fragblind_flat", "ob0": "ob0_blind"}
AGREE, DISAGREE = an.AGREE, an.DISAGREE
MCS_CACHE: dict = {}
MCS_CANCELED = 0


def smiles_mol(smi):
    m = Chem.MolFromSmiles(smi)
    return Chem.RemoveHs(m, PS) if HFIX else m


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def ref_ligand_path(path: Path, smiles: str):
    """As analogue.ref_ligand but for an arbitrary reference file."""
    lines = path.read_text().splitlines(True)
    het = [l for l in lines if l.startswith("HETATM") and l[17:20] == "LIG" and l[76:78].strip() != "H"]
    if not het:
        return None
    first = (het[0][21], het[0][22:27])
    block = "".join(l for l in het if (l[21], l[22:27]) == first and l[16] in " A") + "END\n"
    m = Chem.MolFromPDBBlock(block, removeHs=True, sanitize=False)
    try:
        m = AllChem.AssignBondOrdersFromTemplate(smiles_mol(smiles), m)
    except Exception:  # noqa: BLE001
        return None
    prot = [l for l in lines if l.startswith("ATOM") and l[21] == "B" and l[76:78].strip() != "H" and l[16] in " A"]
    return m, prot


def load_library():
    d = an.dev()
    dev = {n: (d.SMILES[n], ROOT / f"data/devset/ref/{n}.pdb", d.split[n]) for n in d.index}
    new = {}
    if (LIB2 / "library_v2.csv").exists():
        for r in csv.DictReader((LIB2 / "library_v2.csv").open()):
            new[r["name"]] = (r["smiles"], LIB2 / "ref" / f"{r['name']}.pdb", "new", r["cls"], r["release"])
    return dev, new


def build_refs(entries, drops, tag):
    refs = {}
    for name, ent in entries.items():
        v = ref_ligand_path(ent[1], ent[0])
        if v is None:
            drops.append((tag, name, "graph versus SMILES template failed at anchor time"))
            continue
        refs[name] = dict(mol=smiles_mol(ent[0]), fp=FP.GetFingerprint(smiles_mol(ent[0])), lig=v[0], prot=v[1], meta=ent)
    return refs


def mcs(qname, qm, aname, am):
    global MCS_CANCELED
    key = (qname, aname)
    if key not in MCS_CACHE:
        m = rdFMCS.FindMCS([qm, am], timeout=5, ringMatchesRingOnly=True, completeRingsOnly=True)
        MCS_CACHE[key] = (m.numAtoms, m.smartsString, bool(m.canceled))
        if m.canceled:
            MCS_CANCELED += 1
    return MCS_CACHE[key]


def anchor_for(qname, qsmiles, lib_names, refs, excluded):
    qm = Chem.MolFromSmiles(qsmiles)
    fq = FP.GetFingerprint(qm)
    cands = [a for a in lib_names if a in refs and (qname, a) not in excluded]
    tans = {a: DataStructs.TanimotoSimilarity(fq, refs[a]["fp"]) for a in cands}
    for a in sorted(cands, key=lambda a: (-tans[a], a)):
        n, smarts, _ = mcs(qname, qm, a, refs[a]["mol"])
        if n < MIN_CORE or n < MIN_FRAC * qm.GetNumHeavyAtoms():
            continue
        patt = Chem.MolFromSmarts(smarts)
        amol, prot = refs[a]["lig"], refs[a]["prot"]
        a_core = amol.GetSubstructMatch(patt)
        if not a_core or not qm.GetSubstructMatch(patt):
            continue
        return {"anchor": a, "tanimoto": tans[a], "smarts": smarts, "a_core_xyz": amol.GetConformer().GetPositions()[list(a_core)],
                "a_lig_xyz": amol.GetConformer().GetPositions(), "ref_prot": prot}
    return None


POSE_CACHE: dict = {}


def pose_core(anchor, run, name, k):
    key = (anchor["anchor"], run, name, k)
    if key not in POSE_CACHE:
        try:
            pdb = an.sample_pdb(run, name, k)
            r, t, _ = an.pocket_transform(anchor, pdb.read_text().splitlines(True))
            lig = Chem.MolFromMolFile(str(ROOT / "predictions" / run / "_posebusters" / f"{name}_model_{k}_lig.sdf"))
            POSE_CACHE[key] = float("nan") if lig is None else an.core_rmsd(lig, lig.GetConformer().GetPositions() @ r + t, anchor)
        except Exception:  # noqa: BLE001
            POSE_CACHE[key] = float("nan")
    return POSE_CACHE[key]


def band(x):
    if x != x:
        return "none"
    return "agree" if x <= AGREE else ("between" if x <= DISAGREE else "disagree")


def run_library(tag, lib_names, refs, meta, picks, sel, items, excluded):
    rows = []
    for n in sorted(meta.index):
        a = anchor_for(n, meta.SMILES[n], lib_names, refs, excluded)
        row = {"lib": tag, "id": n, "anchor": None, "sim": float("nan"), "x_core": float("nan"), "y_core": float("nan")}
        if a is not None:
            pk = picks.loc[n]
            row["anchor"], row["sim"] = a["anchor"], a["tanimoto"]
            row["x_core"] = pose_core(a, RUN[pk.gen], n, int(pk["sample"]))
            row["y_core"] = pose_core(a, RUN["ob0"], n, int(sel.loc[n, "chosen_sample"]))
        rows.append(row)
    df = pd.DataFrame(rows).merge(items[["id", "y_valid", "d_y_x", "ref_status"]], on="id", how="left")
    df["y_valid"] = df.y_valid.astype(str) == "True"
    df["x_band"], df["y_band"] = [band(v) for v in df.x_core], [band(v) for v in df.y_core]
    far = df.d_y_x > 2.0
    df["k_card"] = (df.x_band == "disagree") & df.y_valid & (df.y_band == "agree") & far
    df["k18"] = (df.x_core > AGREE) & df.y_valid & (df.y_core <= AGREE) & far
    xa, ya = df.x_core <= AGREE, df.y_core <= AGREE
    df["status"] = np.where(df.anchor.isna() | df.x_core.isna() | df.y_core.isna(), "no_anchor",
                            np.where(xa & ya, "both", np.where(xa, "pick_only", np.where(ya, "alt_only", "neither"))))
    return df


def summarize(df, lib_names, new_meta, tag):
    print(f"\n===== {tag}: {len(lib_names)} library entries")
    print(f"items with an anchor {int(df.anchor.notna().sum())}/400; anchor similarity median {df.sim.median():.2f}, >= 0.5: {int((df.sim >= 0.5).sum())}")
    print(f"K_card (card flag: X disagree, Y' valid, Y' agree, d > 2.0) = {int(df.k_card.sum())}")
    print(f"K18 (18 Nov definition: X > 1.5, Y' valid, Y' <= 1.5, d > 2.0) = {int(df.k18.sum())}")
    sub = df[(df.y_valid) & (df.d_y_x > 2.0)]
    print(f"status over the {len(sub)} items with valid Y' and d > 2.0: " + ", ".join(f"{k} {v}" for k, v in sub.status.value_counts().items()))
    if new_meta:
        isnew = df.anchor.isin(list(new_meta))
        cls = df[isnew].anchor.map(lambda a: new_meta[a][3]).value_counts().to_dict()
        print(f"anchors that are new references: {int(isnew.sum())} items; by date class {cls}")


def main():
    t0 = time.time()
    print("PREREG-libraryv2-2026-11-19 v2: label-free; no outcome, no leaderboard value, no holdout label")
    meta = pd.read_csv(BLIND).set_index("Molecule_Name")
    picks = pd.read_csv(PICKS).set_index("Molecule_Name")
    sel = pd.read_csv(SEL).set_index("id")
    items = pd.read_csv(ITEMS)
    dev, new = load_library()
    drops: list = []
    refs = build_refs(dev, drops, "dev")
    refs.update(build_refs(new, drops, "new"))
    # blind-ligand screen (counts and exclusions for new entries only)
    bk = {n: MolToInchiKey(Chem.MolFromSmiles(s))[:14] for n, s in meta.SMILES.items()}
    bfp = {n: FP.GetFingerprint(Chem.MolFromSmiles(s)) for n, s in meta.SMILES.items()}
    excluded = set()
    new_match = dev_match = new_t09 = dev_t09 = 0
    for name, ent in list(new.items()) + [(n, (dev[n][0],)) for n in dev]:
        isnew = name in new
        key = MolToInchiKey(smiles_mol(ent[0]))[:14]
        fp = FP.GetFingerprint(smiles_mol(ent[0]))
        hits = [n for n, k in bk.items() if k == key]
        t09 = any(DataStructs.TanimotoSimilarity(fp, bfp[n]) >= 0.9 for n in bfp)
        if isnew:
            new_match += bool(hits)
            new_t09 += t09
            for n in hits:
                excluded.add((n, name))
        else:
            dev_match += bool(hits)
            dev_t09 += t09
    print(f"\nBLIND-LIGAND SCREEN (counts): new library ligands with a connectivity match to a blind compound {new_match} (excluded from that item's eligible set); "
          f"with Tanimoto >= 0.9 to any blind compound {new_t09}; dev ligands matching {dev_match}, Tanimoto >= 0.9 {dev_t09} (not excluded; frozen V1 library)")
    L63 = [n for n in dev if dev[n][2] == "tune"]
    L140 = list(dev)
    L211 = L140 + list(new)
    LNOHO = L63 + list(new)
    LIN = L140 + [n for n in new if n in refs and refs[n]["mol"].GetNumHeavyAtoms() <= MAX_DEV_HEAVY]
    new_meta = {n: new[n] for n in new}
    # L63 reproduction first
    d63 = run_library("L63", L63, refs, meta, picks, sel, items, excluded)
    summarize(d63, L63, None, "L63")
    ids18 = set(items[(items.ref_status == "alt_only") & (items.y_valid.astype(str) == "True") & (items.d_y_x > 2.0)].id)
    got18 = set(d63[d63.k18].id)
    print(f"\nREPRODUCTION: K18(L63) = {len(got18)} (expected 24); same ids as the 18 Nov table: {got18 == ids18}; K_card(L63) = {int(d63.k_card.sum())} (expected 21)")
    if got18 != ids18 or int(d63.k_card.sum()) != 21:
        print("MISMATCH: only in the new run:", sorted(got18 - ids18), "only in the 18 Nov table:", sorted(ids18 - got18))
        print("STOP: reproduction failed; nothing else is computed")
        return 2
    out = [d63]
    big = {n for n in new if n in refs and refs[n]["mol"].GetNumHeavyAtoms() > MAX_DEV_HEAVY}
    print(f"usable new references {sum(n in refs for n in new)} of {len(new)}; of them with more than {MAX_DEV_HEAVY} heavy atoms: {len(big)}; hfix {'on' if HFIX else 'off'}")
    for tag, names in (("L140", L140), ("L211", L211), ("L211-inrange", LIN), ("L211-noHO", LNOHO)):
        df = run_library(tag, names, refs, meta, picks, sel, items, excluded)
        summarize(df, names, new_meta, tag)
        out.append(df)
    allk = pd.concat(out)
    suffix = "v2" if HFIX else "regress"
    allk.to_csv(LIB2 / f"k_tables_{suffix}.csv", index=False)
    for tag in ("L211", "L211-inrange"):
        s = allk[allk.lib == tag]
        onbig = s.anchor.isin(list(big))
        print(f"{tag}: items anchored on a reference with more than {MAX_DEV_HEAVY} heavy atoms: {int(onbig.sum())}; of them in K_card: {int((onbig & s.k_card).sum())}")
        on7 = s.anchor == "7H1N_U4C"
        print(f"{tag}: items anchored on 7H1N_U4C (racemate entry; descriptive): {int(on7.sum())}; of them in K_card: {int((on7 & s.k_card).sum())}")
    print("\n===== transitions relative to L63 and L140 (K_card)")
    for tag in ("L140", "L211", "L211-inrange", "L211-noHO"):
        cur = set(allk[(allk.lib == tag) & allk.k_card].id)
        for base in ("L63", "L140"):
            b = set(allk[(allk.lib == base) & allk.k_card].id)
            print(f"  {tag} vs {base}: enter {sorted(i[-3:] for i in cur - b)}; leave {sorted(i[-3:] for i in b - cur)}")
    a63, a211 = allk[allk.lib == "L63"].set_index("id").anchor, allk[allk.lib == "L211"].set_index("id").anchor
    print(f"items whose anchor changed L63 -> L211: {int((a63.fillna('') != a211.fillna('')).sum())}")
    print(f"\nanchor-time drops: {len(drops)}")
    for d in drops:
        print("  ", d)
    print(f"MCS pairs {len(MCS_CACHE)}, canceled (timeout) {MCS_CANCELED}; elapsed {time.time() - t0:.0f} s")
    json.dump({f"{k[0]}|{k[1]}": v for k, v in MCS_CACHE.items()}, (LIB2 / f"mcs_cache_{suffix}.json").open("w"))
    now = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    with LOG.open("a") as f:
        f.write(f"LOOK-DESC\tstage=libraryv2-K\tnote=label-free anchors and cells; one run; logged {now}\tscript={sha(Path(__file__))}\t"
                f"hfix={'on' if HFIX else 'off'}\tfiles={json.dumps({str(p.relative_to(ROOT)): sha(p) for p in (ITEMS, PICKS, SEL, BLIND, LIB2 / 'library_v2.csv', LIB2 / f'k_tables_{suffix}.csv')})}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
