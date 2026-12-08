"""The pre-specified gen4 rebuild (PREREG-gen4-holdout-2026-10-26.md, "If the tier is CONFIRMED or SUPPORTED"): label-free TD /
TDf / SA generation and occupancy-prior picks for any query set and crystal library. Reuses the tune-arm code unchanged
(poolwiden.py, poolwiden_dock.py, poolwiden2_sa.py, gen2_oc.py). The command functions are replicated from gen4_holdout.py,
which can't be imported for a new tag (module-level CFG / TUNE), with the library and the query source as parameters.

  tag "hcheck" : instrument check, before the opening. Queries = the 77 holdout compounds, library = tune crystals only, R2 =
                 the frozen holdout runs. Must reproduce data/gen4/holdout/ (anchors, targets, templates, TD/SA poses, occupancy).
  tag "blind"  : the rebuild. Queries = the 400 blind compounds, library = every dev crystal with a usable reference (tune +
                 holdout), R2 = final_pipeline.SETS["blind"], frozen picks final_blind_2026-10-20.csv. Refuses to start unless
                 both holdout runs are scored and OPENBIND_OPEN_HOLDOUT=yes-max-approved (i.e. only after the opening).

  .venv/bin/python -I scripts/gen4_blind.py prep TAG [--only q1,q2,...]   # anchors, TD targets, SA templates (label-free)
  <dockmm-env>/bin/python -I scripts/gen4_blind_dock.py td|tdf|sa TAG
  .venv/bin/python -I scripts/gen4_blind.py assemble TAG                  # complexes -> predictions/gen4_TAG_<arm>/
  .venv/bin/python -I scripts/gen4_blind.py pb TAG                        # frozen PoseBusters gate (SMILES only)
  .venv/bin/python -I scripts/gen4_blind.py score TAG                     # occupancy score of every PB-passing candidate
  .venv/bin/python -I scripts/gen4_blind.py picks TAG                     # picks per pool + SHA-256 manifest
  .venv/bin/python -I scripts/gen4_blind.py hcheck-compare                # hcheck vs the frozen data/gen4/holdout/ files

Differences from gen4_holdout.py, all parameterised by TAG (nothing else changes):
  library crystals  hcheck: tune (as gen4_holdout)        blind: tune + holdout (PREREG rebuild step 1)
  same-cluster rule applied when the query is a dev compound; blind queries have no dev cluster, so nothing is excluded
  query SMILES      devset.csv (hcheck) / the challenge CSV (blind); poolwiden.dev() is extended with the blind rows so
                    poolwiden.write_complex finds the SMILES
  occupancy library gen2_oc.library's loop with the library split as a parameter (same order, same frame, sigma, typing)
  The query list is written by prep (data/gen4/TAG/queries.txt) and read by every later step, so --only subsets are consistent.

GUARD: every open() of a data/devset/ref*/ file is checked against the TAG's library crystals; ref_scoring / scores_ost /
cards.json are refused outright. Every reference read is logged to data/gen4/TAG/ref_reads.txt.
"""
import builtins
import csv
import io
import json
import os
import pickle
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
CMD = sys.argv[1] if len(sys.argv) > 1 else ""
TAG = sys.argv[2] if len(sys.argv) > 2 and not sys.argv[2].startswith("--") else ("hcheck" if CMD == "hcheck-compare" else "")
assert TAG in ("hcheck", "blind"), "TAG must be hcheck or blind"
HOLDOUT_RUNS = ("devset_holdout_potentials_modal", "protenix_holdout")
if TAG == "blind":
    missing = [r for r in HOLDOUT_RUNS if not (ROOT / "predictions" / r / "scores_ost.csv").exists()]
    assert not missing and os.environ.get("OPENBIND_OPEN_HOLDOUT") == "yes-max-approved", \
        "blind mode uses holdout crystals as library: only after the approved opening (holdout scored + OPENBIND_OPEN_HOLDOUT)"
OUTB = ROOT / "data/gen4"
OUT = OUTB / TAG
OUT.mkdir(parents=True, exist_ok=True)

# Guard, installed before any other project import.
SPLIT = {r["Molecule_Name"]: r["split"] for r in csv.DictReader(open(ROOT / "data/devset/devset.csv"))}
LIB_SPLITS = {"hcheck": ("tune",), "blind": ("tune", "holdout")}[TAG]
LIBSET = {n for n, s in SPLIT.items() if s in LIB_SPLITS}
_REFLOG: list[str] = []
_real_open, _real_io_open = builtins.open, io.open


def _check(path) -> None:
    s = str(path)
    if any(k in s for k in ("ref_scoring", "scores_ost", "trustcard/cards.json")):
        raise PermissionError(f"gen4_blind guard: {s} is a label source")
    if "data/devset/ref/" in s:
        stem = Path(s).stem
        if stem not in LIBSET:
            raise PermissionError(f"gen4_blind guard: {s} is not a {'/'.join(LIB_SPLITS)} reference")
        _REFLOG.append(stem)


def _guarded(real):
    def f(file, *a, **k):
        if isinstance(file, (str, Path)):
            _check(file)
        return real(file, *a, **k)
    return f


builtins.open = _guarded(_real_open)
io.open = _guarded(_real_io_open)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from rdkit import Chem, DataStructs, RDLogger  # noqa: E402
from rdkit.Chem import rdFMCS  # noqa: E402

RDLogger.DisableLog("rdApp.*")
import analogue as an  # noqa: E402
import gen2_oc as oc  # noqa: E402
import poolwiden as pw  # noqa: E402
from gentest_anchors import FP, MIN_CORE, MIN_FRAC  # noqa: E402
from select_boltz_samples import ligand_and_protein  # noqa: E402

CFG = {"hcheck": dict(b42="devset_holdout_potentials_modal", px="protenix_holdout", frozen="data/forecast/final_holdout_2026-10-20.csv",
                      csv="data/devset/devset.csv"),
       "blind": dict(b42="interim_potentials_modal", px="protenix_blind", frozen="data/forecast/final_blind_2026-10-20.csv",
                     csv="data/raw/openbind-blind-challenge-1-TEST-BLINDED.csv")}[TAG]
if TAG == "blind":
    import final_pipeline as fp
    assert fp.SETS["blind"] == {"boltz2": CFG["b42"], "protenix": CFG["px"]}, "blind R2 runs differ from final_pipeline.SETS"
pw.BOLTZ_B42 = ROOT / "predictions" / CFG["b42"]  # ligand atom names + complex template from the query's own frozen Boltz-2 s42 run
DEV = pw.dev()
if TAG == "hcheck":
    ALLQ = list(DEV.index[DEV.split == "holdout"])
    QSMI = DEV.SMILES[ALLQ].to_dict()
else:
    bl = pd.read_csv(ROOT / CFG["csv"]).set_index("Molecule_Name")
    ALLQ, QSMI = list(bl.index), bl.SMILES.to_dict()
    assert len(ALLQ) == 400 and not set(ALLQ) & set(DEV.index)
    _all = pd.concat([DEV, bl.assign(split="blind")])
    pw.dev = lambda: _all  # write_complex reads the query SMILES through poolwiden.dev()
QCL = {q: (DEV.cluster[q] if q in DEV.index else None) for q in ALLQ}
LIB = [n for n in DEV.index if n in LIBSET]  # devset order (= gen2_oc.library's iteration order)
qfile = OUT / "queries.txt"
if CMD == "prep":
    only = sys.argv[sys.argv.index("--only") + 1].split(",") if "--only" in sys.argv else None
    QUERIES = [q for q in ALLQ if only is None or q in only]
    assert QUERIES and (only is None or len(QUERIES) == len(only)), "unknown --only query"
elif CMD == "hcheck-compare" or qfile.exists():
    QUERIES = qfile.read_text().split()
else:
    raise SystemExit("run prep first")
LEAD = {q: Chem.MolFromSmiles(QSMI[q]).GetNumHeavyAtoms() > 16 for q in QUERIES}  # from SMILES only


def other_cluster(q: str, a: str) -> bool:
    return QCL[q] is None or DEV.cluster[a] != QCL[q]


def lib_refs() -> dict:
    return {n: an.ref_ligand(n, DEV.SMILES[n]) for n in sorted(LIBSET)}


def anchors_for(queries) -> dict:
    """The frozen analogue.cmd_anchors rule (first eligible other-cluster library reference in descending Tanimoto)."""
    mols = {n: Chem.MolFromSmiles(QSMI[n] if n in QSMI else DEV.SMILES[n]) for n in set(queries) | LIBSET}
    fps = {n: FP.GetFingerprint(m) for n, m in mols.items()}
    refs = lib_refs()
    out = {}
    for q in queries:
        cands = [a for a in sorted(LIBSET) if other_cluster(q, a) and refs[a] is not None and a != q]
        for a in sorted(cands, key=lambda a: -DataStructs.TanimotoSimilarity(fps[q], fps[a])):
            m = rdFMCS.FindMCS([mols[q], mols[a]], timeout=5, ringMatchesRingOnly=True, completeRingsOnly=True)
            if m.numAtoms < MIN_CORE or m.numAtoms < MIN_FRAC * mols[q].GetNumHeavyAtoms():
                continue
            patt = Chem.MolFromSmarts(m.smartsString)
            amol, prot = refs[a]
            a_core, q_core = amol.GetSubstructMatch(patt), mols[q].GetSubstructMatch(patt)
            if not a_core or not q_core:
                continue
            out[q] = {"anchor": a, "tanimoto": DataStructs.TanimotoSimilarity(fps[q], fps[a]), "core_atoms": m.numAtoms,
                      "smarts": m.smartsString, "a_core_xyz": amol.GetConformer().GetPositions()[list(a_core)],
                      "a_lig_xyz": amol.GetConformer().GetPositions()}
            break
    return out


def cmd_prep() -> None:
    qfile.write_text("\n".join(QUERIES) + "\n")
    seq = pw.boltz_seq()
    for sub in ("targets", "sa_targets", "templates"):
        (OUT / sub).mkdir(exist_ok=True)
    anchors = anchors_for(QUERIES)
    (OUT / "anchors.pkl").write_bytes(pickle.dumps(anchors))
    for q, anc in sorted(anchors.items()):
        assert anc["anchor"] in LIBSET and other_cluster(q, anc["anchor"])
        rec = pw.clean_receptor(anc["anchor"], seq)
        qm = Chem.MolFromSmiles(QSMI[q])
        q_core = qm.GetSubstructMatch(Chem.MolFromSmarts(anc["smarts"]))
        assert len(q_core) == len(anc["a_core_xyz"])
        names = pw.boltz_names(q, QSMI[q])
        t = {"query": q, "smiles": QSMI[q], "anchor": anc["anchor"], "tanimoto": anc["tanimoto"],
             "fragment": bool(not LEAD[q]), "receptor": str(rec.relative_to(ROOT)), "core_idx": list(q_core),
             "core_names": [names[i] for i in q_core], "core_xyz": anc["a_core_xyz"].tolist(),
             "anchor_lig_xyz": anc["a_lig_xyz"].tolist(), "lig_names": names}
        (OUT / "targets" / f"{q}.json").write_text(json.dumps(t))
    print(f"{len(anchors)}/{len(QUERIES)} queries anchored; median Tanimoto {np.median([a['tanimoto'] for a in anchors.values()]):.2f}")
    # SA templates: the top-5 other-cluster library crystals with Morgan Tanimoto >= 0.25 (the frozen cmd_sa_prep rule)
    refs = lib_refs()
    fps = {n: FP.GetFingerprint(Chem.MolFromSmiles(QSMI[n] if n in QSMI else DEV.SMILES[n])) for n in set(QUERIES) | LIBSET}
    for n, r in refs.items():
        if r is not None:
            Chem.MolToMolFile(r[0], str(OUT / "templates" / f"{n}.sdf"))
    n_t = []
    for q in QUERIES:
        cands = sorted(((DataStructs.TanimotoSimilarity(fps[q], fps[a]), a) for a in sorted(LIBSET)
                        if other_cluster(q, a) and refs[a] is not None and a != q), reverse=True)
        cands = [(t, a) for t, a in cands if t >= 0.25][:5]
        tpl = [{"name": a, "tanimoto": round(t, 3), "receptor": str(pw.clean_receptor(a, seq).relative_to(ROOT)),
                "lig_sdf": str((OUT / "templates" / f"{a}.sdf").relative_to(ROOT))} for t, a in cands]
        (OUT / "sa_targets" / f"{q}.json").write_text(json.dumps({"query": q, "smiles": QSMI[q], "fragment": bool(not LEAD[q]),
                                                                  "templates": tpl}))
        n_t.append(len(tpl))
    print(f"SA: templates per query min {min(n_t)} median {np.median(n_t):.0f} max {max(n_t)}; queries with none {sum(x == 0 for x in n_t)}")
    # connectivity-identical library ligands must not exist (blind: dev ligands vs the challenge ligands, PREREG rebuild step 1)
    from rdkit.Chem import inchi
    ik = {n: inchi.MolToInchiKey(Chem.MolFromSmiles(QSMI[n] if n in QSMI else DEV.SMILES[n]))[:14] for n in set(QUERIES) | LIBSET}
    assert not any(ik[q] == ik[a] for q in QUERIES for a in LIBSET if a != q and other_cluster(q, a)), "connectivity-identical library ligand"
    mx = [max(DataStructs.TanimotoSimilarity(fps[q], fps[a]) for a in LIBSET if a != q) for q in QUERIES]
    print(f"max Tanimoto of a query to the library: median {np.median(mx):.2f} max {max(mx):.2f}")
    (OUT / "ref_reads.txt").write_text("\n".join(sorted(set(_REFLOG))) + "\n")


def cmd_assemble() -> None:
    for arm in ("td", "tdf", "sa"):
        dst_root = ROOT / f"predictions/gen4_{TAG}_{arm}/boltz_results_{arm}/predictions"
        n = 0
        for f in sorted((OUT / f"{arm}_raw").glob("*.json")):
            r = json.loads(f.read_text())
            q, poses = r["query"], r["poses"]
            if q not in QUERIES or not poses:
                continue
            tgt = OUT / "targets" / f"{q}.json"
            dst = dst_root / q
            dst.mkdir(parents=True, exist_ok=True)
            for k, p in enumerate(poses[:5]):
                rec = ROOT / (p["receptor"] if "receptor" in p else json.loads(tgt.read_text())["receptor"])
                (dst / f"{q}_model_{k}.pdb").write_text(pw.write_complex(q, rec, np.array(p["xyz"])))
                (dst / f"confidence_{q}_model_{k}.json").write_text(json.dumps(
                    {"confidence_score": p.get("score", -p["vina"]), "vina": p["vina"], "core_dev": p.get("core_dev"),
                     "template": p.get("template")}))
            n += 1
        print(f"{arm}: {n} compounds assembled")


def cmd_pb() -> None:
    for arm in ("td", "tdf", "sa"):
        d = ROOT / f"predictions/gen4_{TAG}_{arm}"
        if not d.exists():
            continue
        subprocess.run([sys.executable, "-I", str(HERE / "select_boltz_samples.py"), str(d), str(d / "submission"),
                        str(ROOT / CFG["csv"])], check=True, stdout=open(ROOT / f"logs/gen4_{TAG}_{arm}_pb.txt", "w"))
        print(arm, "PB done")


ARMS = {"R2b": ("b42", "b42"), "R2p": ("px", "px"), "td": (f"gen4_{TAG}_td", "td"), "tdf": (f"gen4_{TAG}_tdf", "tdf"),
        "sa": (f"gen4_{TAG}_sa", "sa")}


def used_crystals(q: str) -> frozenset:
    """Crystals any arm used for q (TD/TDf anchor, SA templates): removed from the library for ALL candidates of q."""
    used = set()
    tgt = OUT / "targets" / f"{q}.json"
    if tgt.exists():
        used.add(json.loads(tgt.read_text())["anchor"])
    used |= {t["name"] for t in json.loads((OUT / "sa_targets" / f"{q}.json").read_text())["templates"]}
    return frozenset(used)


def library(q: str, exclude: frozenset):
    """gen2_oc.library with the library split as a parameter: heavy atoms (common frame) and elements of other-cluster library ligands."""
    out = []
    for a in LIB:
        if not other_cluster(q, a) or a in exclude:
            continue
        ref = an.ref_ligand(a, DEV.SMILES[a])
        if ref is None:
            continue
        lig = ref[0]
        r, t = oc.to_common(oc.ca_chain_b(oc.crystal_lines(a), 0))
        out.append((lig.GetConformer().GetPositions() @ r + t, np.array([x.GetAtomicNum() for x in lig.GetAtoms()])))
    return out


def cmd_score() -> None:
    import tempfile
    work, rows = Path(tempfile.mkdtemp()), []
    for q in QUERIES:
        rho = oc.density_fn(library(q, used_crystals(q)), untyped=False)
        for arm, (run, gen) in ARMS.items():
            run = CFG.get(run, run)
            pbp = ROOT / "predictions" / run / "posebusters_samples.csv"
            if not pbp.exists():
                continue
            pb = pd.read_csv(pbp)
            for r in pb[(pb.Molecule_Name == q) & pb.pb_pass].itertuples():
                hits = list((ROOT / "predictions" / run).glob(f"**/boltz_results_*/predictions/{q}/{q}_model_{r.sample}.pdb"))
                if len(hits) != 1:
                    continue
                try:
                    lp, _ = ligand_and_protein(hits[0], QSMI[q], work)
                    lig = Chem.MolFromMolFile(str(lp))
                    rr, tt = oc.to_common(oc.ca_chain_b(hits[0].read_text().splitlines(), oc.OFFSET_B))
                    xyz = lig.GetConformer().GetPositions() @ rr + tt
                    z = np.array([a.GetAtomicNum() for a in lig.GetAtoms()])
                except Exception:  # noqa: BLE001 - a pose that cannot be parsed back is not a candidate (as in gen4)
                    continue
                rows.append({"query": q, "arm": "R2" if arm.startswith("R2") else arm.upper(), "gen": gen, "sample": int(r.sample),
                             "confidence": float(r.confidence), "occ": oc.occ_score(xyz, z, rho)})
        print(q, flush=True)
    pd.DataFrame(rows).to_csv(OUT / "candidates.csv", index=False)
    (OUT / "ref_reads.txt").write_text("\n".join(sorted(set(_REFLOG))) + "\n")


POOLS = {"P3": {"R2", "TD", "SA"}, "P4": {"R2", "TD", "TDF", "SA"}, "R2only": {"R2"}}


def cmd_picks() -> None:
    import hashlib
    f = pd.read_csv(OUT / "candidates.csv")
    fz = pd.read_csv(ROOT / CFG["frozen"]).set_index("Molecule_Name")
    gmap = {"boltz2": "b42", "protenix": "px"}
    rows = []
    for pool, arms in POOLS.items():
        sub = f[f.arm.isin(arms)]
        for q in QUERIES:
            fg, fs = gmap[fz.gen[q]], int(fz["sample"][q])
            row = {"query": q, "lead_like": LEAD[q], "pool": pool, "frozen_gen": fg, "frozen_sample": fs,
                   "pick_arm": "R2", "pick_gen": fg, "pick_sample": fs, "occ": np.nan, "n_candidates": 0, "switched": False}
            s = sub[sub["query"] == q]
            row["n_candidates"] = len(s)
            if LEAD[q] and not s.empty:  # fragments keep the frozen pick (PREREG); frozen stands when no candidate passes
                b = s.loc[s.occ.idxmax()]
                row |= {"pick_arm": b.arm, "pick_gen": b.gen, "pick_sample": int(b["sample"]), "occ": float(b.occ)}
                row["switched"] = (b.gen, int(b["sample"])) != (fg, fs)
            rows.append(row)
    pk = pd.DataFrame(rows)
    pk.to_csv(OUT / "picks.csv", index=False)
    man = []
    for p in sorted([OUT / "candidates.csv", OUT / "picks.csv", OUT / "anchors.pkl"] + sorted((ROOT / "predictions").glob(f"gen4_{TAG}_*/boltz_results_*/predictions/*/*_model_*.pdb"))):
        man.append(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(ROOT)}")
    (OUT / "manifest.sha256").write_text("\n".join(man) + "\n")
    for pool in POOLS:
        s = pk[(pk.pool == pool) & pk.lead_like]
        print(pool, "lead-like n", len(s), "switched", int(s.switched.sum()), "by arm", s[s.switched].pick_arm.value_counts().to_dict())
    print("manifest files:", len(man), "SHA-256 of manifest:", hashlib.sha256((OUT / "manifest.sha256").read_bytes()).hexdigest())
    for p in ("candidates.csv", "picks.csv"):
        print(f"sha256 {p}", hashlib.sha256((OUT / p).read_bytes()).hexdigest())


def cmd_hcheck_compare() -> None:
    """hcheck vs the frozen gen4 holdout Phase 0 (read only): anchors, targets, SA templates, raw poses, occupancy, picks."""
    assert TAG == "hcheck"
    ref = OUTB / "holdout"
    ok = True
    a_new, a_old = pickle.loads((OUT / "anchors.pkl").read_bytes()), pickle.loads((ref / "anchors.pkl").read_bytes())
    for q in QUERIES:
        n, o = a_new.get(q), a_old.get(q)
        same = (n is None and o is None) or (n is not None and o is not None and n["anchor"] == o["anchor"] and n["smarts"] == o["smarts"]
                                             and np.allclose(n["a_core_xyz"], o["a_core_xyz"]))
        ok &= same
        print("anchor", q, (n or {}).get("anchor"), "same" if same else f"DIFFERENT (frozen {(o or {}).get('anchor')})")
        for sub in ("targets", "sa_targets"):
            fn, fo = OUT / sub / f"{q}.json", ref / sub / f"{q}.json"
            if fn.exists() != fo.exists():
                ok = False
                print(sub, q, "presence differs")
                continue
            if fn.exists():
                jn = json.loads(fn.read_text().replace("data/gen4/hcheck/", "data/gen4/holdout/"))
                same = jn == json.loads(fo.read_text())
                ok &= same
                print(sub, q, "identical" if same else "DIFFERENT")
    for arm in ("td", "tdf", "sa"):
        for q in QUERIES:
            fn, fo = OUT / f"{arm}_raw" / f"{q}.json", ref / f"{arm}_raw" / f"{q}.json"
            if not fn.exists() or not fo.exists():
                print(arm, q, "raw present (new, frozen):", fn.exists(), fo.exists())
                ok &= fn.exists() == fo.exists() or arm == "tdf"
                continue
            n, o = json.loads(fn.read_text()), json.loads(fo.read_text())
            if len(n["poses"]) != len(o["poses"]):
                print(arm, q, "pose count", len(n["poses"]), "vs", len(o["poses"]))
                ok &= arm == "tdf"
                continue
            dmax = max([np.abs(np.array(a["xyz"]) - np.array(b["xyz"])).max() for a, b in zip(n["poses"], o["poses"])] or [0.0])
            print(arm, q, f"{len(n['poses'])} poses, max |dxyz| {dmax:.4f} A")
            if arm != "tdf":  # TDf (multi-threaded Vina.dock) is not bit-reproducible (gen4 Deviation 1)
                ok &= dmax <= 0.01
    new = pd.read_csv(OUT / "candidates.csv")
    old = pd.read_csv(ref / "candidates.csv")
    old = old[old["query"].isin(QUERIES)]
    m = new.merge(old, on=["query", "arm", "gen", "sample"], suffixes=("_n", "_o"), how="outer", indicator=True)
    for arms, label in ((["R2", "TD", "SA"], "R2/TD/SA"), (["TDF"], "TDF (not bit-reproducible)")):
        mm = m[m.arm.isin(arms)]
        both = mm[mm._merge == "both"]
        d = float(np.abs(both.occ_n - both.occ_o).max()) if len(both) else float("nan")
        print(f"occupancy {label}: new {int((mm._merge != 'right_only').sum())}, frozen {int((mm._merge != 'left_only').sum())}, "
              f"matched {len(both)}, only-new {int((mm._merge == 'left_only').sum())}, only-frozen {int((mm._merge == 'right_only').sum())}, "
              f"max |d occ| {d:.2e}")
        if label == "R2/TD/SA":
            ok &= bool((mm._merge == "both").all()) and d <= 1e-9
    if (OUT / "picks.csv").exists():
        pn = pd.read_csv(OUT / "picks.csv")
        po = pd.read_csv(ref / "picks.csv")
        po = po[po["query"].isin(QUERIES)]
        mp = pn.merge(po, on=["query", "pool"], suffixes=("_n", "_o"))
        for pool in ("P3", "R2only"):
            x = mp[mp.pool == pool]
            same = int(((x.pick_gen_n == x.pick_gen_o) & (x.pick_sample_n == x.pick_sample_o)).sum())
            print(f"picks {pool}: {same}/{len(x)} identical")
            ok &= same == len(x)
    print("HCHECK:", "PASSED" if ok else "FAILED", f"({len(QUERIES)} queries)")


if __name__ == "__main__":
    {"prep": cmd_prep, "assemble": cmd_assemble, "pb": cmd_pb, "score": cmd_score, "picks": cmd_picks,
     "hcheck-compare": cmd_hcheck_compare}[CMD]()
