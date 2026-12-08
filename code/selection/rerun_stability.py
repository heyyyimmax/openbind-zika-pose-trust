"""Re-run stability of the frozen pipeline, exactly as PREREG-rerun-2026-10-21.md. Tune now; holdout only at the opening.

  .venv/bin/python -I scripts/rerun_stability.py dry    # loads samples, checks BASE reproduces the frozen tune picks and P; no arm
  .venv/bin/python -I scripts/rerun_stability.py tune > logs/rerun_tune.txt
  .venv/bin/python -I scripts/rerun_stability.py equiv --out DIR   # the holdout code path run on tune (tune data only), see below
  OPENBIND_OPEN_HOLDOUT=yes-max-approved .venv/bin/python -I scripts/rerun_stability.py holdout [--out DIR] \
      > logs/rerun_holdout.txt     # at the opening only; READS HOLDOUT SCORES AND HOLDOUT CRYSTALS (anchors)

Options: --out DIR puts the sample cache (default data/rerun/) and the holdout summary (default data/opening/) in DIR.

Sources: b42 / b43 = Boltz-2 potentials seed 42 / 43 (Modal L40S), bmac = seed 42 on the Mac (MPS, --no_kernels),
p101 / p102 = Protenix seed 101 / 102 (L40S). An arm is one 10-pose pool (5 Boltz-2 + 5 Protenix) run through the frozen
pick rule. Pool features use a pairwise-RMSD matrix computed once per compound over all samples, with the same
formulas as zika_trust_check.pool_features (checked against it on BASE).

Holdout (PREREG "Holdout": the same arms except HW, once, with this code; PSEUDO seed 0). Only the split changes:
- samples of devset_holdout_potentials_modal{,_s43} and protenix_holdout{,_s102} (all four must be scored), core RMSD vs the
  frozen holdout anchor (trust_v2_freeze.anchors_for with the frozen v2 holdout library: all dev references except the
  compound's own cluster; asserted equal to the anchors in trustv2_holdout_2026-10-21.csv). Cache data/rerun/samples_holdout.pkl.
- FROZEN variant (primary) = the deployed pipeline: selection calibrator and v1 / v2 recalibration fitted on the tune BASE and
  applied unchanged. It is the tune code itself: the leave-cluster-out loops run over the holdout clusters, which are disjoint
  from the tune clusters (asserted), so each fit uses all 63 tune compounds, as final_pipeline.py / trust_v2_freeze.py did.
  BASE must reproduce the 77 frozen holdout picks (final_holdout_2026-10-20.csv) with their p_m2, v1 and v2 P and core RMSD
  (trustv2_holdout_2026-10-21.csv), its labels must equal data/opening/labels_holdout.csv, and its pool features must equal
  zika_trust_check.pool_features on final_pipeline.samples (the frozen holdout pipeline's own code).
- Output data/opening/rerun_holdout.json, written once (refused at the start if it exists).
`equiv` runs that external-fit code on tune (fit = the tune pipeline): its readout must print logs/rerun_tune.txt, a fresh
sample load (anchors from anchors_for with the tune library) must equal data/rerun/samples_tune.pkl, and the holdout-style
BASE checks (label table, final_pipeline.samples pool features) must pass on tune. --out is required (outside data/).

Choices where the PREREG is silent (closest to the tune path; fixed 2026-10-30 before the opening):
- REFIT variant (secondary) on the holdout: as on tune, refitted leave-cluster-out on the arm's own samples and picks, i.e. on
  holdout labels of the other holdout clusters (the tune code with only the split changed). Not a deployable pipeline; descriptive;
- a pose whose ligand can't be read (no _posebusters SDF; it can't pass PoseBusters) is left out of the pool, as in
  final_pipeline.py (PREREG-final deviation 1). Known before the opening: protenix_holdout_s102 dev_7IA3 sample 4 (PoseBusters
  "explicit valence" error), so that compound's R-P / R-BP pools have 9 poses and its PSEUDO Protenix draws come from 9;
- exploratory readout 5 (band instability) is not run on the holdout: the PREREG tests it there only "if it is informative",
  and on tune it was not (AUROC 0.43; RESULT-rerun-2026-10-21.md dropped it);
- R1 is printed for the holdout numbers as on tune (reporting only).
GUARD (every mode except the approved opening): reads of non-tune data/devset/ref* files, holdout scores_ost and
data/opening/labels_holdout.csv are refused.
"""
import builtins
import csv
import hashlib
import io
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
ARGS = sys.argv[1:]
MODE = ARGS[0] if ARGS else ""
HOLDOUT_SRC = {"b42": ("boltz2", "devset_holdout_potentials_modal"), "b43": ("boltz2", "devset_holdout_potentials_modal_s43"),
               "p101": ("protenix", "protenix_holdout"), "p102": ("protenix", "protenix_holdout_s102")}
OPENING = False
if MODE == "holdout":
    if os.environ.get("OPENBIND_OPEN_HOLDOUT") != "yes-max-approved":
        sys.exit("rerun holdout reads holdout scores: set OPENBIND_OPEN_HOLDOUT=yes-max-approved only at the approved opening")
    missing = [r for _, r in HOLDOUT_SRC.values() if not (ROOT / "predictions" / r / "scores_ost.csv").exists()]
    assert not missing, f"holdout runs not scored yet ({missing}); the opening needs Max's authorisation"
    OPENING = True
SPLIT = {r["Molecule_Name"]: r["split"] for r in csv.DictReader(open(ROOT / "data/devset/devset.csv"))}
_real_open, _real_io_open = builtins.open, io.open


def _check(path) -> None:
    if OPENING:
        return
    s = str(path)
    if "data/devset/ref" in s:
        splits = {SPLIT.get(p.split(".")[0].split("__")[0]) for p in Path(s).parts} - {None}
        if splits != {"tune"}:
            raise PermissionError(f"rerun guard: {s} is not a tune reference")
    if ("scores_ost" in s and "holdout" in s) or "data/opening/labels_holdout" in s:
        raise PermissionError(f"rerun guard: {s} is a holdout label source")


def _guarded(real):
    def f(file, *a, **k):
        if isinstance(file, (str, Path)):
            _check(file)
        return real(file, *a, **k)
    return f


builtins.open = _guarded(_real_open)
io.open = _guarded(_real_io_open)

import pickle  # noqa: E402
import tempfile  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from posebusters import PoseBusters  # noqa: E402
from rdkit import Chem, RDLogger  # noqa: E402
from scipy.cluster.hierarchy import fcluster, linkage  # noqa: E402
from scipy.spatial.distance import squareform  # noqa: E402
from sklearn.isotonic import IsotonicRegression  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

sys.path.insert(0, str(HERE))
import analogue as an  # noqa: E402
import trust_model as tm  # noqa: E402
import zika_trust_check as zt  # noqa: E402
from final_pipeline import logit  # noqa: E402
from pose_features import Sample, pair_rmsd  # noqa: E402
from select_boltz_samples import ligand_and_protein  # noqa: E402
from trust_common import LDDT_CUT, RMSD_CUT  # noqa: E402
from trust_v2_freeze import C as C_V2, bands_of  # noqa: E402

RDLogger.DisableLog("rdApp.*")
SRC = {"b42": ("boltz2", "devset_tune_potentials_modal"), "b43": ("boltz2", "devset_tune_potentials_modal_s43"),
       "bmac": ("boltz2", "devset_tune_potentials"), "p101": ("protenix", "protenix_tune"), "p102": ("protenix", "protenix_tune_s102")}
ARMS = {"BASE": ("b42", "p101"), "R-B": ("b43", "p101"), "R-P": ("b42", "p102"), "R-BP": ("b43", "p102"), "HW": ("bmac", "p101")}
ARMS_HOLDOUT = {a: v for a, v in ARMS.items() if a != "HW"}  # no Mac holdout run
SOURCES = {"tune": SRC, "holdout": HOLDOUT_SRC}
N_PSEUDO, N_BOOT = 1000, 2000
FC = ROOT / "data/forecast"


def _opt(name: str, default=None):
    return ARGS[ARGS.index(name) + 1] if name in ARGS else default


CACHE = Path(_opt("--out", ROOT / "data/rerun"))
OPEN_OUT = Path(_opt("--out", ROOT / "data/opening"))


def holdout_anchors() -> dict:
    """The frozen holdout anchor rule (trust_v2_freeze.anchors_for, library = all dev references, own cluster excluded); the
    result must name the anchors of trustv2_holdout_2026-10-21.csv. Reads holdout crystals: opening only."""
    from trust_v2_freeze import anchors_for
    d = an.dev()
    v2 = pd.read_csv(FC / "trustv2_holdout_2026-10-21.csv").set_index("Molecule_Name")
    anc = anchors_for({q: d.SMILES[q] for q in v2.index}, list(d.index), d.cluster.to_dict())
    for q in v2.index:
        exp = v2.anchor[q] if isinstance(v2.anchor[q], str) else None
        assert anc.get(q, {}).get("anchor") == exp, (q, anc.get(q, {}).get("anchor"), exp)
        if exp:
            assert abs(anc[q]["tanimoto"] - v2.anchor_tanimoto[q]) < 1e-3, q
    return anc


def load(split: str = "tune", anchors: dict | None = None, cache: Path | None = None):
    """One row per sample of every source, with M2 inputs, PB pass, labels and core RMSD vs the frozen anchor of the split."""
    CACHE.mkdir(exist_ok=True)
    cache = cache or CACHE / f"samples_{split}.pkl"
    if cache.exists():
        return pickle.loads(cache.read_bytes())
    dev = pd.read_csv(ROOT / "data/devset/devset.csv").set_index("Molecule_Name")
    buster = PoseBusters(config="dock")
    if anchors is None:
        anchors = pickle.loads((an.OUT / "anchors_tune.pkl").read_bytes()) if split == "tune" else holdout_anchors()
    work = Path(tempfile.mkdtemp())
    rows, poses = [], {}
    for src, (gen, run) in SOURCES[split].items():
        d = ROOT / "predictions" / run
        pb = pd.read_csv(d / "posebusters_samples.csv").set_index(["Molecule_Name", "sample"])
        sc = pd.read_csv(d / "scores_ost.csv").set_index(["Molecule_Name", "sample"])
        for pdir in sorted(p for p in d.glob("**/boltz_results_*/predictions/*") if p.is_dir()):
            name = pdir.name
            assert dev.split[name] == split, (run, name)  # lockbox: one split only
            for cj in sorted(pdir.glob(f"confidence_{name}_model_*.json")):
                k = int(cj.stem.rsplit("_", 1)[1])
                conf = json.loads(cj.read_text())
                lig, prot = d / "_posebusters" / f"{name}_model_{k}_lig.sdf", d / "_posebusters" / f"{name}_model_{k}_prot.pdb"
                try:
                    poses[(src, name, k)] = Sample(lig, prot)
                except (OSError, ValueError, AttributeError):  # unreadable ligand: left out of the pool (PREREG-final deviation 1)
                    print(f"  left out (unreadable pose, cannot pass PB): {src} {name} sample {k}")
                    continue
                rep = buster.bust([lig], None, prot, full_report=True).iloc[0]
                s = sc.loc[(name, k)]
                row = {"src": src, "gen": gen, "Molecule_Name": name, "k": k, "confidence": conf["confidence_score"],
                       "f_ranking_score": conf["confidence_score"], "pb_pass": bool(pb.loc[(name, k), "pb_pass"])}
                for v, sfx in (("len", "_lenient"), ("off", "")):
                    row[f"y_{v}"] = int((np.nan_to_num(s[f"BiSyRMSD{sfx}"], nan=99) < RMSD_CUT) and (np.nan_to_num(s[f"LDDT-PLI{sfx}"], nan=0) > LDDT_CUT) and row["pb_pass"])
                row |= {f"f_{c}": v for c, v in zt.iptm_feats(conf).items()}
                row |= {f"f_{new}": rep.get(old, np.nan) for old, new in zt.PB_FIELDS.items()}
                anc = anchors.get(name)
                if anc is not None:
                    pdb = an.sample_pdb(run, name, k)
                    rr, tt, _ = an.pocket_transform(anc, pdb.read_text().splitlines(True))
                    lp, _ = ligand_and_protein(pdb, dev.SMILES[name], work)
                    lm = Chem.MolFromMolFile(str(lp))
                    row["core_rmsd"] = an.core_rmsd(lm, lm.GetConformer().GetPositions() @ rr + tt, anc)
                rows.append(row)
    s = pd.DataFrame(rows)
    lig = pd.DataFrame({n: zt.ligand_descriptors(dev.loc[n, "SMILES"]) for n in s.Molecule_Name.unique()}).T
    s = s.join(lig.add_prefix("f_"), on="Molecule_Name")
    s["f_pb_pass"] = s.pb_pass.astype(int)
    s["f_stereo_ok"] = s.pb_pass.astype(int)
    s["f_graph_ok"] = 1
    s["cluster"] = s.Molecule_Name.map(dev.cluster)
    # pairwise ligand RMSD (pocket-aligned) over all samples of a compound, computed once
    mats = {}
    for name, g in s.groupby("Molecule_Name"):
        keys = list(zip(g.src, g.Molecule_Name, g.k))
        m = np.zeros((len(keys), len(keys)))
        for i in range(len(keys)):
            for j in range(i + 1, len(keys)):
                v = pair_rmsd(poses[keys[i]], poses[keys[j]])
                m[i, j] = m[j, i] = 99.0 if np.isnan(v) else v
        mats[name] = (list(g.index), m)
    out = (s, mats)
    assert not cache.exists(), f"{cache} exists; caches are written once"
    cache.write_bytes(pickle.dumps(out))
    return out


def pool(s: pd.DataFrame, mats: dict, rows: dict, isos: dict) -> pd.DataFrame:
    """zika_trust_check.pool_features on a chosen subset of rows per compound, from the cached distance matrix."""
    out = []
    for name, idx in rows.items():
        allidx, M = mats[name]
        pos = [allidx.index(i) for i in idx]
        g = s.loc[idx].copy()
        m = M[np.ix_(pos, pos)]
        n = len(idx)
        gen = g.gen.to_numpy()
        same = gen[:, None] == gen[None, :]
        off = ~np.eye(n, dtype=bool)
        close = m < tm.AGREE
        g["f_agree_within"] = (close & same & off).sum(1) / np.maximum((same & off).sum(1), 1)
        g["f_agree_cross"] = (close & ~same).sum(1) / np.maximum((~same).sum(1), 1)
        g["f_mean_rmsd_cross"] = np.where(~same, np.minimum(m, 20), 0).sum(1) / np.maximum((~same).sum(1), 1)
        cl = fcluster(linkage(squareform(np.minimum(m, 50), checks=False), "single"), t=tm.AGREE, criterion="distance")
        g["f_cluster_frac"] = pd.Series(cl).map(pd.Series(cl).value_counts()).to_numpy() / n
        out.append(g)
    t = pd.concat(out)
    t["f_cal"] = [isos[g].predict([v])[0] + 1e-6 * v for g, v in zip(t.gen, t.f_ranking_score)]
    t["f_cal_rank_gen"] = t.groupby(["Molecule_Name", "gen"]).f_cal.rank(ascending=False)
    t["f_cal_gap_gen"] = t.groupby(["Molecule_Name", "gen"]).f_cal.transform("max") - t.f_cal
    t["f_cal_rank_pool"] = t.groupby("Molecule_Name").f_cal.rank(ascending=False)
    t["f_cal_gap_pool"] = t.groupby("Molecule_Name").f_cal.transform("max") - t.f_cal
    return t


def sel_calibrator(s: pd.DataFrame, fit_rows: pd.Index, fit_frame: pd.DataFrame | None = None) -> pd.Series:
    """Per generator, leave-cluster-out isotonic of lenient success on confidence, fitted on fit_rows (of fit_frame, default s),
    applied to all rows of s. With the tune frame as fit_frame and holdout rows in s, no cluster is shared, so each fit uses
    every fit row (= final_pipeline.py's selection map)."""
    p = pd.Series(np.nan, index=s.index)
    f = (s if fit_frame is None else fit_frame).loc[fit_rows]
    for gen, g in s.groupby("gen"):
        fg = f[f.gen == gen]
        for c in g.cluster.unique():
            tr = fg[fg.cluster != c]
            te = g[g.cluster == c]
            p.loc[te.index] = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(tr.confidence, tr.y_len).predict(te.confidence)
    return p + 1e-6 * s.confidence


def pick(t: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame([(g[g.pb_pass] if g.pb_pass.any() else g).sort_values("p_rec").iloc[-1] for _, g in t.groupby("Molecule_Name")])


def trust(fit: pd.DataFrame, app: pd.DataFrame, y: str = "y_off") -> tuple[np.ndarray, np.ndarray]:
    """v1 and v2 P of app's picks, leave-cluster-out from fit's picks (same compounds, same order; or, for the holdout, the
    tune picks, whose clusters are all different, so every tune pick is used)."""
    p1, p2 = np.zeros(len(app)), np.zeros(len(app))
    ag_f, dg_f = bands_of(fit.core_rmsd)
    ag_a, dg_a = bands_of(app.core_rmsd)
    x1f, x1a = logit(fit.p_m2.to_numpy()), logit(app.p_m2.to_numpy())
    X2f, X2a = np.column_stack([x1f, ag_f, dg_f]), np.column_stack([x1a, ag_a, dg_a])
    yf, clf, cla = fit[y].to_numpy(), fit.cluster.to_numpy(), app.cluster.to_numpy()
    for c in np.unique(cla):
        tr, te = clf != c, cla == c
        mu, sd = x1f[tr].mean(), x1f[tr].std() or 1.0
        p1[te] = LogisticRegression(C=np.inf, max_iter=1000).fit(((x1f[tr] - mu) / sd)[:, None], yf[tr]).predict_proba(((x1a[te] - mu) / sd)[:, None])[:, 1]
        mu2, sd2 = X2f[tr].mean(0), X2f[tr].std(0)
        sd2[sd2 == 0] = 1
        p2[te] = LogisticRegression(C=C_V2, max_iter=2000).fit((X2f[tr] - mu2) / sd2, yf[tr]).predict_proba((X2a[te] - mu2) / sd2)[:, 1]
    gate = app.pb_pass.to_numpy(float)
    return p1 * gate, p2 * gate


def band(p: np.ndarray) -> np.ndarray:
    return np.where(p >= 0.6, "act", np.where(p >= 0.3, "re-sample", "crystal"))


class Pipeline:
    def __init__(self, s, mats, fit: "Pipeline | None" = None):
        """fit=None: the frozen calibrator and recalibration are fitted on this split's BASE (tune, leave-cluster-out).
        fit=a tune Pipeline: they are fitted on its BASE and applied unchanged (the deployed pipeline on the holdout)."""
        self.s, self.mats = s, mats
        models, self.isos = zt.rnp_models()
        self.m2, self.feats = models["M2"]
        base_rows = s.index[s.src.isin(ARMS["BASE"])]
        if fit is None:
            s["p_rec_frozen"] = sel_calibrator(s, base_rows)
        else:
            s["p_rec_frozen"] = sel_calibrator(s, fit.s.index[fit.s.src.isin(ARMS["BASE"])], fit.s)
        self.base = self.run({n: list(g.index) for n, g in s.loc[base_rows].groupby("Molecule_Name")}, refit=False,
                             fit=None if fit is None else fit.base)
        self.frozen_fit = self.base if fit is None else fit.base

    def run(self, rows: dict, refit: bool, fit) -> pd.DataFrame:
        s = self.s
        t = pool(s, self.mats, rows, self.isos)
        t["p_rec"] = sel_calibrator(s, t.index).loc[t.index] if refit else s.p_rec_frozen.loc[t.index]
        t["p_m2"] = self.m2.predict_proba(t[[f"f_{f}" for f in self.feats]])[:, 1]
        pk = pick(t).sort_values("Molecule_Name").set_index("Molecule_Name", drop=False)
        p1, p2 = trust(pk if (refit or fit is None) else fit, pk)
        return pk.assign(p_v1=p1, p_v2=p2, band_v1=band(p1), band_v2=band(p2))

    def arm(self, srcs, refit=False):
        s = self.s
        rows = {n: list(g.index) for n, g in s[s.src.isin(srcs)].groupby("Molecule_Name")}
        return self.run(rows, refit, self.frozen_fit)


def check_base(P: Pipeline) -> None:
    cards = pd.DataFrame(json.loads((ROOT / "data/trustcard/cards.json").read_text())["tune"]).set_index("id")
    b = P.base
    same = (b.gen == cards.generator.reindex(b.index)) & (b.k.astype(int) == cards["sample"].reindex(b.index).astype(int))
    d1 = np.abs(b.p_v1 - cards.p_v1.reindex(b.index)).max()
    d2 = np.abs(b.p_v2 - cards.p_v2.reindex(b.index)).max()
    print(f"  BASE = frozen tune pick for {int(same.sum())}/{len(b)}; max |P - card P|: v1 {d1:.4f}, v2 {d2:.4f}")
    # pool features from the cached matrix match zika_trust_check.pool_features on BASE
    ts, tposes = zt.zika_samples()
    diff = pool_diff(P, ts, tposes)
    print(f"  pool features vs zika_trust_check.pool_features on BASE: max |diff| {diff:.2e}")
    assert same.all() and d1 < 1e-3 and d2 < 1e-3 and diff < 1e-6, "BASE does not reproduce the frozen pipeline"


def pool_diff(P: Pipeline, ts: pd.DataFrame, tposes: dict) -> float:
    ref = zt.pool_features(ts, tposes, P.isos).set_index(["gen", "Molecule_Name", "sample"])
    br = P.s[P.s.src.isin(ARMS["BASE"])]
    mine = pool(P.s, P.mats, {n: list(g.index) for n, g in br.groupby("Molecule_Name")}, P.isos)
    mine = mine.set_index(["gen", "Molecule_Name", "k"])
    assert set(mine.index) == set(ref.index), "BASE samples differ from the reference pipeline's samples"
    cols = ["f_agree_within", "f_agree_cross", "f_mean_rmsd_cross", "f_cluster_frac", "f_cal_gap_pool"]
    return (mine[cols] - ref.reindex(mine.index)[cols]).abs().max().max()


def frozen_holdout_picks() -> pd.DataFrame:
    fz = pd.read_csv(FC / "final_holdout_2026-10-20.csv").set_index("Molecule_Name")
    v2 = pd.read_csv(FC / "trustv2_holdout_2026-10-21.csv").set_index("Molecule_Name").reindex(fz.index)
    assert (v2.gen == fz.gen).all() and (v2["sample"] == fz["sample"]).all(), "trustv2_holdout picks differ from final_holdout"
    return fz.assign(p_official_v2=v2.p_official_v2, core_rmsd=v2.core_rmsd)


def label_check(b: pd.DataFrame, path: Path) -> int:
    """BASE labels must equal the opening label table (opening_labels.py) for the same picks; returns the number checked."""
    lab = pd.read_csv(path).set_index("Molecule_Name").reindex(b.index)
    assert lab.gen.notna().all() and (lab.gen == b.gen).all() and (lab["sample"].astype(int) == b.k.astype(int)).all(), "label table picks differ from BASE"
    assert (lab.y_off.astype(int) == b.y_off.astype(int)).all() and (lab.y_len.astype(int) == b.y_len.astype(int)).all(), "BASE labels differ from the label table"
    return len(lab)


def check_base_holdout(P: Pipeline, runs: dict, smiles: pd.Series, frozen: pd.DataFrame, labels: Path, n_expected: int = 77) -> None:
    """Holdout BASE checks: frozen picks, p_m2, P and core RMSD, label table, pool features vs the frozen pipeline's own code."""
    import final_pipeline as fp
    b = P.base
    f = frozen.reindex(b.index)
    same = (b.gen == f.gen) & (b.k.astype(int) == f["sample"].astype(int))
    dm = np.abs(b.p_m2 - f.p_m2).max()
    d1 = np.abs(b.p_v1 - f.p_official).max()
    d2 = np.abs(b.p_v2 - f.p_official_v2).max()
    dc = np.nanmax(np.abs(b.core_rmsd.astype(float) - f.core_rmsd.astype(float)))
    nan_ok = bool((b.core_rmsd.isna() == f.core_rmsd.isna()).all())
    print(f"  BASE = frozen pick for {int(same.sum())}/{len(b)}; max |frozen - BASE| (4-decimal files): p_m2 {dm:.4f}, "
          f"v1 {d1:.4f}, v2 {d2:.4f}, core RMSD {dc:.4f} (missing pattern equal {nan_ok})")
    assert same.all() and len(b) == n_expected and dm < 1e-3 and d1 < 1e-3 and d2 < 1e-3 and dc < 1e-3 and nan_ok, \
        "BASE does not reproduce the frozen pipeline"
    n = label_check(b, labels)
    print(f"  BASE labels == {labels.name} for {n}/{len(b)}")
    hs, hposes = fp.samples(runs, smiles)
    diff = pool_diff(P, hs, hposes)
    print(f"  pool features vs zika_trust_check.pool_features(final_pipeline.samples) on BASE: max |diff| {diff:.2e}")
    assert diff < 1e-6, "BASE pool features differ from the frozen pipeline's"


def flips(a: pd.DataFrame, b: pd.DataFrame, y: str) -> tuple[int, int]:
    return int(((a[y] == 1) & (b[y] == 0)).sum()), int(((a[y] == 0) & (b[y] == 1)).sum())


def boot_ci(v: np.ndarray, cl: np.ndarray, rng) -> np.ndarray:
    ids, inv = np.unique(cl, return_inverse=True)
    sm = np.bincount(inv, weights=v)
    return np.percentile(sm[rng.integers(0, len(ids), (N_BOOT, len(ids)))].sum(1), [2.5, 97.5])


def readout(P: Pipeline, arms: dict, exploratory: bool) -> dict:
    """Primary and secondary readouts (printed as on tune); returns the numbers."""
    s = P.s
    base, cl = P.base, P.base.cluster.to_numpy()
    n = len(base)
    rng = np.random.default_rng(0)
    out = {"n": n, "base": {"right_official": int(base.y_off.sum()), "right_lenient": int(base.y_len.sum())}, "arms": {}}
    print(f"\n  BASE right: official {int(base.y_off.sum())}, lenient {int(base.y_len.sum())}")
    print("\n  arm    variant  official: right gained lost flips  net [95% CI]   lenient: right flips net   v1 band changed  v2 band changed  mean v1 P")
    res = {}
    for a, srcs in arms.items():
        if a == "BASE":
            continue
        for refit in (False, True):
            ap = P.arm(srcs, refit).reindex(base.index)
            res[(a, refit)] = ap
            g, l = flips(ap, base, "y_off")
            gl, ll = flips(ap, base, "y_len")
            ci = boot_ci((ap.y_off - base.y_off).to_numpy(float), cl, rng)
            tag = "  <- PRIMARY" if (a == "R-BP" and not refit) else ""
            print(f"  {a:5s}  {'refit' if refit else 'frozen':7s}   {int(ap.y_off.sum()):5d} {g:6d} {l:4d} {g + l:5d}  {g - l:+3d} [{ci[0]:+.0f}, {ci[1]:+.0f}]"
                  f"        {int(ap.y_len.sum()):5d} {gl + ll:5d} {gl - ll:+3d}   {int((ap.band_v1 != base.band_v1).sum()):6d}/{n}"
                  f"        {int((ap.band_v2 != base.band_v2).sum()):6d}/{n}    {ap.p_v1.mean():.3f}{tag}")
            out["arms"][f"{a}/{'refit' if refit else 'frozen'}"] = {
                "right_official": int(ap.y_off.sum()), "gained": g, "lost": l, "flips": g + l, "net": g - l, "net_ci95": ci.tolist(),
                "right_lenient": int(ap.y_len.sum()), "flips_lenient": gl + ll, "net_lenient": gl - ll,
                "band_v1_changed": int((ap.band_v1 != base.band_v1).sum()), "band_v2_changed": int((ap.band_v2 != base.band_v2).sum()),
                "mean_p_v1": float(ap.p_v1.mean())}
    fl = res[("R-BP", False)]
    ci_fl = boot_ci((fl.y_off != base.y_off).to_numpy(float), cl, rng)
    print(f"\n  PRIMARY R-BP (frozen): flips {int((fl.y_off != base.y_off).sum())} [cluster bootstrap 95% CI {ci_fl[0]:.0f}, {ci_fl[1]:.0f}]")
    print("  compounds that flip in R-BP (frozen): " + ", ".join(f"{q} {int(base.y_off[q])}->{int(fl.y_off[q])}" for q in base.index[fl.y_off != base.y_off]))
    out["primary"] = {"flips": int((fl.y_off != base.y_off).sum()), "flips_ci95": ci_fl.tolist(),
                      "flipped": {q: [int(base.y_off[q]), int(fl.y_off[q])] for q in base.index[fl.y_off != base.y_off]}}

    # PSEUDO: 5 of 10 per generator per compound, frozen and refit
    pools = {gen: s[s.src.isin([x for x in ("b42", "b43", "p101", "p102") if SRC[x][0] == gen])] for gen in ("boltz2", "protenix")}
    by = {gen: {n: list(g.index) for n, g in p.groupby("Molecule_Name")} for gen, p in pools.items()}
    succ = {False: [], True: []}
    flipm = {False: np.zeros(len(base)), True: np.zeros(len(base))}
    bandm = np.zeros(len(base))
    bchg = {False: [], True: []}
    bchg2 = {False: [], True: []}  # PREREG secondary 3 also asks for the v2 band (added 2026-10-30; no RNG use)
    for r in range(N_PSEUDO):
        rows = {n: list(rng.choice(by["boltz2"][n], 5, replace=False)) + list(rng.choice(by["protenix"][n], 5, replace=False)) for n in base.index}
        for refit in (False, True):
            ap = P.run(rows, refit, P.frozen_fit).reindex(base.index)
            succ[refit].append(int(ap.y_off.sum()))
            flipm[refit] += (ap.y_off != base.y_off).to_numpy()
            bchg[refit].append(int((ap.band_v1 != base.band_v1).sum()))
            bchg2[refit].append(int((ap.band_v2 != base.band_v2).sum()))
            if not refit:
                bandm += (ap.band_v1 != base.band_v1).to_numpy()
    print(f"\n  PSEUDO ({N_PSEUDO} runs, 5 of 10 per generator; a LOWER bound on independent re-run noise, C73):")
    out["pseudo"] = {}
    for refit in (False, True):
        v = np.array(succ[refit])
        lo, hi = np.percentile(v, [2.5, 97.5])
        fp = flipm[refit] / N_PSEUDO
        print(f"    {'refit' if refit else 'frozen':6s}: success mean {v.mean():.1f} SD {v.std():.2f} 95% range [{lo:.0f}, {hi:.0f}] -> half-width {(hi - lo) / 2:.1f};"
              f" mean flips/run {fp.sum():.1f}; compounds ever flipping {int((fp > 0).sum())}; v1 band changes/run {np.mean(bchg[refit]):.1f}; v2 band changes/run {np.mean(bchg2[refit]):.1f}")
        out["pseudo"]["refit" if refit else "frozen"] = {"mean": float(v.mean()), "sd": float(v.std()), "range95": [float(lo), float(hi)],
                                                         "half_width": float((hi - lo) / 2), "mean_flips_per_run": float(fp.sum()),
                                                         "ever_flipping": int((fp > 0).sum()), "v1_band_changes_per_run": float(np.mean(bchg[refit])),
                                                         "v2_band_changes_per_run": float(np.mean(bchg2[refit]))}
    hw = (np.percentile(succ[False], 97.5) - np.percentile(succ[False], 2.5)) / 2
    r1 = int((fl.y_off != base.y_off).sum()) >= 5 or hw >= 3
    print(f"  R1 (flips >= 5 or half-width >= 3): {'MET -> label sub-half-width comparisons as within re-run noise' if r1 else f'not met -> re-run noise small next to n={n} sampling noise'}")
    out["R1_met"] = bool(r1)
    if not exploratory:
        print("\n  exploratory 5 (band instability): not run on the holdout (PREREG: tested there only if informative on tune; tune AUROC 0.43, dropped)")
        return out
    inst = bandm / N_PSEUDO
    fail = 1 - base.y_off.to_numpy()
    print(f"\n  exploratory 5, band instability (share of PSEUDO runs whose v1 band differs from BASE): AUROC for BASE failure {roc_auc_score(fail, inst):.3f};"
          f" v1 P alone {roc_auc_score(fail, -base.p_v1):.3f}; mean instability right {inst[fail == 0].mean():.2f} vs wrong {inst[fail == 1].mean():.2f}")
    return out


def frames_equal(a, b) -> bool:
    (sa, ma), (sb, mb) = a, b
    try:
        pd.testing.assert_frame_equal(sa, sb, check_exact=True)
    except AssertionError as e:
        print(f"  sample frames differ: {str(e)[:300]}")
        return False
    return list(ma) == list(mb) and all(ma[k][0] == mb[k][0] and np.array_equal(ma[k][1], mb[k][1]) for k in ma)


def main() -> None:
    mode = MODE
    assert mode in ("dry", "tune", "equiv", "holdout"), __doc__
    if mode == "holdout":
        return holdout()
    if mode == "equiv":
        return equiv()
    s, mats = load()
    print(f"Re-run stability (PREREG-rerun-2026-10-21.md): tune, {s.Molecule_Name.nunique()} compounds; samples per source "
          f"{s.groupby('src').size().to_dict()}")
    P = Pipeline(s, mats)
    check_base(P)
    if mode == "dry":
        return
    readout(P, ARMS, exploratory=True)


def equiv() -> None:
    """The holdout code path on tune data (no holdout file is read)."""
    import final_pipeline as fp
    from trust_v2_freeze import anchors_for
    assert "--out" in ARGS and not CACHE.resolve().is_relative_to(ROOT / "data") and not CACHE.resolve().is_relative_to(ROOT / "predictions"), \
        "equiv needs --out DIR outside data/ and predictions/"
    frozen = pickle.loads((ROOT / "data/rerun/samples_tune.pkl").read_bytes())
    # 1. a fresh load, with anchors from the holdout path's anchor rule (anchors_for) run with the tune library
    d = an.dev()
    tune = [q for q in d.index if d.split[q] == "tune"]
    anc = anchors_for({q: d.SMILES[q] for q in tune}, tune, d.cluster.to_dict())
    fresh = load("tune", anchors=anc, cache=CACHE / "samples_tune_equiv.pkl")
    ok_load = frames_equal(fresh, frozen)
    print(f"  equiv 1: fresh load (anchors_for, tune library) == data/rerun/samples_tune.pkl: {ok_load}")
    # 2. the external-fit pipeline (holdout path) on tune, fit = the tune pipeline; must print the tune log
    s, mats = frozen
    Pt = Pipeline(s.copy(), mats)
    s2 = s.copy()
    Pe = Pipeline(s2, mats, fit=Pt)
    same_base = Pe.base.equals(Pt.base)
    print(f"Re-run stability (PREREG-rerun-2026-10-21.md): tune, {s.Molecule_Name.nunique()} compounds; samples per source "
          f"{s.groupby('src').size().to_dict()}")
    check_base(Pe)
    # 3. holdout-style BASE checks on tune: frozen-pick comparison (cards.json values rounded to 4 decimals like the frozen
    #    holdout files; tune has no stored p_m2, so that one column is the tune pipeline's own, a circular check), label table,
    #    and pool features via final_pipeline.samples
    #    core RMSD from data/analogue/core_rmsd_tune.csv (full precision; cards.json rounds it to 2 decimals)
    cards = pd.DataFrame(json.loads((ROOT / "data/trustcard/cards.json").read_text())["tune"]).set_index("id")
    core_t = pd.read_csv(an.OUT / "core_rmsd_tune.csv")
    core_t["gen"] = core_t.gen.map({"b42": "boltz2", "px": "protenix"})
    core_t = core_t.set_index(["gen", "Molecule_Name", "sample"]).core_rmsd
    fz = pd.DataFrame({"gen": cards.generator, "sample": cards["sample"].astype(int), "p_m2": Pt.base.p_m2.reindex(cards.index).round(4),
                       "p_official": cards.p_v1.round(4), "p_official_v2": cards.p_v2.round(4),
                       "core_rmsd": [round(core_t.get((g, q, int(k)), np.nan), 4) for q, g, k in zip(cards.index, cards.generator, cards["sample"])]},
                      index=cards.index)
    runs = {"boltz2": SRC["b42"][1], "protenix": SRC["p101"][1]}
    check_base_holdout(Pe, runs, d.SMILES[tune], fz, ROOT / "data/opening/labels_tune.csv", n_expected=63)
    print(f"  equiv 2: external-fit BASE == tune BASE: {same_base}; external-fit frozen calibrator == tune: "
          f"{bool((s2.p_rec_frozen == Pt.s.p_rec_frozen).all())}")
    assert ok_load and same_base, "equiv FAILED"
    readout(Pe, ARMS, exploratory=True)
    print("\n  equiv PASSED (compare the readout above with logs/rerun_tune.txt)")


def holdout() -> None:
    out_json = OPEN_OUT / "rerun_holdout.json"
    assert not out_json.exists(), f"{out_json} exists; the holdout readout is run once"
    labels = ROOT / "data/opening/labels_holdout.csv"
    assert labels.exists(), "data/opening/labels_holdout.csv missing: run scripts/opening_labels.py holdout first (checklist C4)"
    d = an.dev()
    assert not set(d.cluster[d.split == "tune"]) & set(d.cluster[d.split == "holdout"]), "tune and holdout share a cluster"
    st, mt = pickle.loads((ROOT / "data/rerun/samples_tune.pkl").read_bytes())
    Pt = Pipeline(st, mt)
    check_base(Pt)  # the tune pipeline that fixes the frozen fits
    s, mats = load("holdout")
    per = s.groupby(["src", "Molecule_Name"]).size()
    short = per[per < 5]
    print(f"Re-run stability (PREREG-rerun-2026-10-21.md): HOLDOUT, {s.Molecule_Name.nunique()} compounds; samples per source "
          f"{s.groupby('src').size().to_dict()}; pools short of 5 (unreadable poses left out): {short.to_dict()}")
    P = Pipeline(s, mats, fit=Pt)
    hold = [q for q in d.index if d.split[q] == "holdout"]
    check_base_holdout(P, {"boltz2": HOLDOUT_SRC["b42"][1], "protenix": HOLDOUT_SRC["p101"][1]}, d.SMILES[hold], frozen_holdout_picks(), labels)
    res = readout(P, ARMS_HOLDOUT, exploratory=False)
    summary = {"created_utc": pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds"), "prereg": "PREREG-rerun-2026-10-21.md", "set": "holdout",
               "labels_sha256": hashlib.sha256(labels.read_bytes()).hexdigest(), "sources": {k: v[1] for k, v in HOLDOUT_SRC.items()},
               "pools_short": {f"{a}/{b}": int(v) for (a, b), v in short.items()}, "readout": res,
               "comparisons": {"primary": 1, "note": "R-BP frozen flips / net with cluster-bootstrap CI; everything else descriptive"}}
    OPEN_OUT.mkdir(parents=True, exist_ok=True)
    assert not out_json.exists(), f"{out_json} exists; written once"
    out_json.write_text(json.dumps(summary, indent=1) + "\n")
    print(f"\nwrote {out_json} sha256 {hashlib.sha256(out_json.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    main()
