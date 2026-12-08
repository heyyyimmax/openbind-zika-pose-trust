"""Library V2 converter (PREREG-libraryv2-2026-11-19.md v2). Reads untrusted public mmCIF files; run only with python -I.

  .venv/bin/python -I scripts/library_v2_build.py scan  --in data/library_v2/batch-01 --out data/library_v2
  .venv/bin/python -I scripts/library_v2_build.py ccd   --out data/library_v2          # fetches chemical-component definitions (generic client)
  .venv/bin/python -I scripts/library_v2_build.py write --in data/library_v2/batch-01 --out data/library_v2
  .venv/bin/python -I scripts/library_v2_build.py validate-dev 7H1H 7H1J ...           # converter vs the existing dev references (no outcome)

All rules are those of the registration (chain choice, renumbering to construct index + 9, guards, ligand rules, drops are final and logged).
No outcome label, no blind compound property and no prediction is read here.
"""
import argparse
import csv
import datetime
import gzip
import json
import math
import re
import sys
import time
import urllib.request
from pathlib import Path

import gemmi
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
ADDITIVES = set("DMS SO4 CL GOL EDO PEG PGE PG4 1PE P6G PE4 15P ACT ACY FMT TRS EPE MES PO4 CIT FLC MPD IPA BME DTT NA K MG CA ZN CD NI CO MN IOD BR NO3 SCN TAM BTB CAC MLI TLA EOH MOH IMD NH4 PGO".split())
POCKET_R, POCKET_CENTROID, MIN_POCKET_RES, MAX_POCKET_RMSD, MIN_NS2B = 10.0, 10.0, 30, 1.5, 30
MIN_ID, MIN_COV_NS3, MIN_NS2B_ID, MIN_HEAVY = 0.9, 0.6, 0.9, 7
UA = "library-fetch/1.0"
CCD_URL = "https://files.rcsb.org/ligands/download/{}.cif"
OFFSET_B = 9


def fasta_seqs():
    txt = (ROOT / "tutorial/inputs/NS2B-NS3_protein_sequence.fasta").read_text().split(">")
    out = {}
    for blk in txt:
        if not blk.strip():
            continue
        lines = blk.splitlines()
        out["B" if "Chain B" in lines[0] else "A"] = "".join(lines[1:]).strip()
    return out["B"], out["A"]


NS3, NS2B = fasta_seqs()


def one(name):
    try:
        c = gemmi.find_tabulated_residue(name)
        return c.one_letter_code.upper() if c and c.is_amino_acid() else "X"
    except Exception:  # noqa: BLE001
        return "X"


def semiglobal(q, t, match=2, mism=-1, gap=-2):
    """Semi-global alignment (free end gaps on both sequences). Returns list of (qi, ti) aligned index pairs (0-based)."""
    n, m = len(q), len(t)
    S = np.zeros((n + 1, m + 1), dtype=np.int32)
    B = np.zeros((n + 1, m + 1), dtype=np.int8)  # 0 diag, 1 up (gap in t), 2 left (gap in q)
    for i in range(1, n + 1):
        B[i, 0] = 1
    for j in range(1, m + 1):
        B[0, j] = 2
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d = S[i - 1, j - 1] + (match if q[i - 1] == t[j - 1] else mism)
            u = S[i - 1, j] + gap
            lf = S[i, j - 1] + gap
            best = max(d, u, lf)
            S[i, j] = best
            B[i, j] = 0 if best == d else (1 if best == u else 2)
    # free end gaps: best cell in last row or last column
    cands = [(S[n, j], n, j) for j in range(m + 1)] + [(S[i, m], i, m) for i in range(n + 1)]
    _, i, j = max(cands, key=lambda x: (x[0], x[1] + x[2]))
    pairs = []
    while i > 0 and j > 0:
        b = B[i, j]
        if b == 0:
            pairs.append((i - 1, j - 1))
            i, j = i - 1, j - 1
        elif b == 1:
            i -= 1
        else:
            j -= 1
    return pairs[::-1]


def align_chain(construct, polymer):
    t = "".join(one(r.name) for r in polymer)
    pairs = semiglobal(construct, t)
    if not pairs:
        return dict(pairs=[], ident=0.0, n=0, cov=0.0)
    matches = sum(construct[qi] == t[ti] for qi, ti in pairs)
    return dict(pairs=pairs, ident=matches / len(pairs), n=len(pairs), cov=len(pairs) / len(construct))


def heavy(res, altloc_rule="best"):
    """Heavy atoms of a residue with one altloc: protein '\\0' or 'A'; ligand the highest summed occupancy altloc."""
    alts = sorted({a.altloc for a in res if a.altloc != "\0"})
    if not alts:
        keep = "\0"
    elif altloc_rule == "A":
        keep = "A" if "A" in alts else alts[0]
    else:
        keep = max(alts, key=lambda alt: sum(a.occ for a in res if a.altloc == alt))
    return [a for a in res if a.element.name != "H" and a.altloc in ("\0", keep)], len(alts)


def release_date(path):
    doc = gemmi.cif.read(str(path))
    b = doc.sole_block()
    v = b.find_values("_pdbx_audit_revision_history.revision_date")
    if len(v):
        return v[0].strip("'\"")
    v = b.find_values("_pdbx_database_status.recvd_initial_deposition_date")
    return v[0].strip("'\"") if len(v) else ""


def date_class(d):
    if not d:
        return "?"
    return "A" if d <= "2025-06-30" else ("B" if d <= "2026-10-19" else "C")


def kabsch_rmsd(P, Q):
    Pc, Qc = P - P.mean(0), Q - Q.mean(0)
    U, _, Vt = np.linalg.svd(Pc.T @ Qc)
    d = np.sign(np.linalg.det(U @ Vt))
    R = U @ np.diag([1, 1, d]) @ Vt
    return float(np.sqrt(((Pc @ R - Qc) ** 2).sum(1).mean()))


def ref_ca():
    st = gemmi.read_structure(str(ROOT / "data/devset/ref/dev_7H1H.pdb"))
    return {r.seqid.num: (r.name, np.array([r.find_atom("CA", "*").pos.tolist()])[0]) for r in st[0]["B"] if r.find_atom("CA", "*")}


REF = None


def analyse(path):
    """Apply the registered rules to one entry. Returns (row dict, payload or None)."""
    global REF
    if REF is None:
        REF = ref_ca()
    entry = Path(path).name.split(".")[0].upper()
    row = dict(entry=entry, release="", cls="?", chain="", ident="", cov="", ns2b="", ser135="", pocket_res="", pocket_rmsd="",
               comps="", comp="", copy="", centroid="", drop="")
    try:
        st = gemmi.read_structure(str(path))
    except Exception as e:  # noqa: BLE001
        row["drop"] = f"unreadable: {str(e)[:60]}"
        return row, None
    st.setup_entities()
    st.remove_hydrogens()
    row["release"] = release_date(path)
    row["cls"] = date_class(row["release"])
    model = st[0]
    # chain choice
    best = None
    ns2b_best = 0
    for ch in model:
        pol = ch.get_polymer()
        if len(pol) < 20:
            continue
        a3 = align_chain(NS3, pol)
        a2 = align_chain(NS2B, pol)
        if a2["ident"] >= MIN_NS2B_ID:
            ns2b_best = max(ns2b_best, a2["n"])
        if a3["ident"] >= MIN_ID and a3["cov"] >= MIN_COV_NS3:
            key = (a3["n"], -ord(ch.name[0]))
            if best is None or key > best[0]:
                best = (key, ch, pol, a3)
    row["ns2b"] = ns2b_best
    if best is None:
        row["drop"] = "no protease chain (identity/coverage)"
        return row, None
    _, ch, pol, a3 = best
    row["chain"], row["ident"], row["cov"] = ch.name, f"{a3['ident']:.3f}", f"{a3['cov']:.3f}"
    if ns2b_best < MIN_NS2B:
        row["drop"] = f"NS2B observed {ns2b_best} < {MIN_NS2B}"
        return row, None
    # renumber
    prot = {}
    for qi, ti in a3["pairs"]:
        r = pol[ti]
        prot[qi + 1 + OFFSET_B] = r
    names = {n: r.name for n, r in prot.items()}
    ser = prot.get(135)
    if not (names.get(51) == "HIS" and names.get(75) == "ASP" and names.get(135) == "SER" and ser is not None and ser.find_atom("OG", "*")):
        row["ser135"] = "fail"
        row["drop"] = "catalytic triad (51 HIS, 75 ASP, 135 SER with OG) not intact"
        return row, None
    row["ser135"] = "ok"
    og = np.array(ser.find_atom("OG", "*").pos.tolist())
    # ligands
    pocket_copies = []
    covalent_comps = set()
    for c2 in model:
        for r in c2:
            if r.entity_type != gemmi.EntityType.NonPolymer or r.name in ADDITIVES or r.name == "HOH":
                continue
            atoms, nalt = heavy(r)
            if len(atoms) < MIN_HEAVY:
                continue
            xyz = np.array([a.pos.tolist() for a in atoms])
            cd = float(np.linalg.norm(xyz.mean(0) - og))
            if cd <= POCKET_CENTROID:
                pocket_copies.append((r, c2.name, cd, atoms, nalt))
    comps = sorted({x[0].name for x in pocket_copies})
    row["comps"] = ";".join(comps)
    if len(comps) == 0:
        row["drop"] = "no qualifying pocket ligand"
        return row, None
    if len(comps) > 1:
        row["drop"] = "more than one qualifying ligand component (as the dev build)"
        return row, None
    comp = comps[0]
    # covalent
    for con in st.connections:
        if con.type != gemmi.ConnectionType.Covale:
            continue
        p1, p2 = con.partner1, con.partner2
        for a, b in ((p1, p2), (p2, p1)):
            if a.res_id.name == comp:
                try:
                    cc = gemmi.find_tabulated_residue(b.res_id.name)
                    if cc and cc.is_amino_acid():
                        covalent_comps.add(comp)
                except Exception:  # noqa: BLE001
                    pass
    if comp in covalent_comps:
        row["drop"] = "covalent ligand-protein link"
        return row, None
    lig_res, lig_chain, cd, atoms, nalt = pocket_copies[0]
    row["comp"], row["copy"], row["centroid"] = comp, f"{lig_chain}:{lig_res.seqid.num}", f"{cd:.2f}"
    lxyz = np.array([a.pos.tolist() for a in atoms])
    # pocket guards
    pocket = []
    for n, r in prot.items():
        pa, _ = heavy(r, "A")
        if not pa:
            continue
        pxyz = np.array([a.pos.tolist() for a in pa])
        if np.sqrt(((pxyz[:, None] - lxyz[None]) ** 2).sum(2)).min() < POCKET_R:
            pocket.append(n)
    row["pocket_res"] = len(pocket)
    if len(pocket) < MIN_POCKET_RES:
        row["drop"] = f"pocket residues {len(pocket)} < {MIN_POCKET_RES}"
        return row, None
    keys = []
    for n in pocket:
        ca = prot[n].find_atom("CA", "*")
        if ca is not None and n in REF and REF[n][0] == prot[n].name:
            keys.append(n)
    if len(keys) < 6:
        row["drop"] = "fewer than 6 matched pocket CA for the frame guard"
        return row, None
    rm = kabsch_rmsd(np.array([prot[n].find_atom("CA", "*").pos.tolist() for n in keys]), np.array([REF[n][1] for n in keys]))
    row["pocket_rmsd"] = f"{rm:.2f}"
    if rm > MAX_POCKET_RMSD:
        row["drop"] = f"pocket-CA RMSD to dev_7H1H {rm:.2f} > {MAX_POCKET_RMSD}"
        return row, None
    row["ligand_min_occ"] = min(a.occ for a in atoms)
    return row, dict(prot=prot, lig=(lig_res, atoms), comp=comp)


def write_ref(entry, payload, out_pdb):
    st2 = gemmi.Structure()
    m = gemmi.Model("1")
    cb = gemmi.Chain("B")
    for n in sorted(payload["prot"]):
        r = payload["prot"][n]
        atoms, _ = heavy(r, "A")
        nr = gemmi.Residue()
        nr.name, nr.seqid, nr.het_flag = r.name, gemmi.SeqId(n, " "), "A"
        for a in atoms:
            na = gemmi.Atom()
            na.name, na.element, na.pos, na.occ, na.b_iso = a.name, a.element, a.pos, a.occ, a.b_iso
            nr.add_atom(na)
        cb.add_residue(nr)
    cc = gemmi.Chain("C")
    lr = gemmi.Residue()
    lr.name, lr.seqid, lr.het_flag = "LIG", gemmi.SeqId(1, " "), "H"
    for a in payload["lig"][1]:
        na = gemmi.Atom()
        na.name, na.element, na.pos, na.occ, na.b_iso = a.name, a.element, a.pos, a.occ, a.b_iso
        lr.add_atom(na)
    cc.add_residue(lr)
    m.add_chain(cb)
    m.add_chain(cc)
    st2.add_model(m)
    st2.write_pdb(str(out_pdb))


def utc():
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def read_ccd_smiles(path):
    doc = gemmi.cif.read(str(path))
    b = doc.sole_block()
    tab = b.find("_pdbx_chem_comp_descriptor.", ["type", "program", "descriptor"])
    rows = [(r[0].strip("'\""), r[1].strip("'\""), r[2].strip("'\"")) for r in tab]
    for typ, prog in (("SMILES_CANONICAL", "OpenEye"), ("SMILES", "OpenEye"), ("SMILES_CANONICAL", "CACTVS"), ("SMILES", "CACTVS")):
        for t, p, d in rows:
            if t == typ and p.startswith(prog) and d:
                return d
    return ""


def cmd_scan(a):
    out = Path(a.out)
    rows = []
    files = sorted(Path(a.inp).glob("*.cif.gz"))
    for f in files:
        row, payload = analyse(f)
        rows.append(row)
        print(f"{row['entry']}: {'KEEP ' + row['comp'] if payload else 'DROP ' + row['drop']}", flush=True)
    cols = ["entry", "release", "cls", "chain", "ident", "cov", "ns2b", "ser135", "pocket_res", "pocket_rmsd", "comps", "comp", "copy", "centroid", "drop"]
    with (out / "scan.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    kept = [r for r in rows if not r["drop"]]
    print(f"scanned {len(rows)}; pass guards {len(kept)}; dropped {len(rows) - len(kept)}")
    with (out / "candidates.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["entry", "comp"])
        for r in kept:
            w.writerow([r["entry"], r["comp"]])


def cmd_ccd(a):
    out = Path(a.out)
    comps = sorted({r["comp"] for r in csv.DictReader((out / "candidates.csv").open())})
    if len(comps) > 150:
        sys.exit("more than 150 components: stop")
    d = out / "ccd"
    d.mkdir()  # must be new
    for c in comps:
        req = urllib.request.Request(CCD_URL.format(c), headers={"User-Agent": UA})
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                body = r.read()
            (d / f"{c}.cif").write_bytes(body)
        except Exception as e:  # noqa: BLE001
            print(f"{c}: FAILED {e}")
        time.sleep(0.4)
    print(f"requested {len(comps)} components; kept {len(list(d.glob('*.cif')))}")


def cmd_write(a):
    out = Path(a.out)
    (out / "ref").mkdir(exist_ok=True)
    table = []
    for f in sorted(Path(a.inp).glob("*.cif.gz")):
        row, payload = analyse(f)
        if payload is None:
            continue
        ccd = out / "ccd" / f"{payload['comp']}.cif"
        smi = read_ccd_smiles(ccd) if ccd.exists() else ""
        if not smi:
            row["drop"] = "no SMILES from the component definition"
            print(f"{row['entry']}: DROP {row['drop']}")
            continue
        name = f"{row['entry']}_{payload['comp']}"
        write_ref(row["entry"], payload, out / "ref" / f"{name}.pdb")
        table.append(dict(name=name, pdb=row["entry"], comp=payload["comp"], smiles=smi, release=row["release"], cls=row["cls"],
                          chain=row["chain"], copy=row["copy"], min_occ=row.get("ligand_min_occ", "")))
        print(f"{row['entry']}: wrote {name}")
    with (out / "library_v2.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, ["name", "pdb", "comp", "smiles", "release", "cls", "chain", "copy", "min_occ"])
        w.writeheader()
        w.writerows(table)
    print(f"library entries written {len(table)}")


def cmd_validate_dev(a):
    """Converter versus the existing dev reference files (coordinates only): same chain-B atoms and same first ligand copy."""
    for pid in a.ids:
        cif = ROOT / f"data/devset/raw/cif/{pid}.cif"
        row, payload = analyse(cif)
        ref = gemmi.read_structure(str(ROOT / f"data/devset/ref/dev_{pid}.pdb"))[0]["B"]
        if payload is None:
            print(f"{pid}: DROP {row['drop']}")
            continue
        diffs, nres = [], 0
        for r in ref:
            if r.seqid.num in payload["prot"]:
                p = payload["prot"][r.seqid.num]
                for at in r:
                    if at.altloc not in ("\0", "A"):
                        continue
                    pa = p.find_atom(at.name, "*")
                    if pa is not None:
                        diffs.append(math.dist(at.pos.tolist(), pa.pos.tolist()))
                nres += 1
        print(f"{pid}: chain {row['chain']} ident {row['ident']} cov {row['cov']} residues matched {nres}/{len(ref)} "
              f"atoms {len(diffs)}, max diff {max(diffs):.3f} A, atoms > 0.5 A {sum(d > 0.5 for d in diffs)}; comp {row['comp']} copy {row['copy']} centroid {row['centroid']} pocket_res {row['pocket_res']} rmsd {row['pocket_rmsd']}")


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    for c in ("scan", "write"):
        p = sp.add_parser(c)
        p.add_argument("--in", dest="inp", required=True)
        p.add_argument("--out", required=True)
    p = sp.add_parser("ccd")
    p.add_argument("--out", required=True)
    p = sp.add_parser("validate-dev")
    p.add_argument("ids", nargs="+")
    a = ap.parse_args()
    {"scan": cmd_scan, "ccd": cmd_ccd, "write": cmd_write, "validate-dev": cmd_validate_dev}[a.cmd](a)


if __name__ == "__main__":
    main()
