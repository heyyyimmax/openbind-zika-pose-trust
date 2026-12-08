"""Docking half of gen4_holdout.py (conda-forge env with Vina / Meeko / RDKit). Label-free; reuses the tune-arm code unchanged.

  <dockmm-env>/bin/python -I scripts/gen4_dock.py td|tdf|sa TAG
Reads data/gen4/TAG/{targets,sa_targets}, writes data/gen4/TAG/<arm>_raw/<query>.json (existing files are kept).
"""
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import poolwiden_dock as pd_  # noqa: E402
import poolwiden2_sa as sa  # noqa: E402

arm, tag = sys.argv[1], sys.argv[2]
assert arm in ("td", "tdf", "sa") and tag in ("equiv", "holdout")
base = pd_.ROOT / "data/gen4" / tag
dst = base / f"{arm}_raw"
dst.mkdir(exist_ok=True)


def child(q: str, tpl: str | None, out: Path) -> None:
    """Run SA for one query (optionally one template) in this process; used inside a subprocess because a Vina C++ assertion
    (an atom outside the grid) aborts the whole process (PREREG-gen4 Deviation 2)."""
    sa.OUT = base
    if tpl is not None:
        t = json.loads((base / "sa_targets" / f"{q}.json").read_text())
        t["templates"] = [x for x in t["templates"] if x["name"] == tpl]
        d = base / "sa_one" / tpl
        (d / "sa_targets").mkdir(parents=True, exist_ok=True)
        (d / "sa_targets" / f"{q}.json").write_text(json.dumps(t))
        sa.OUT = d
    out.write_text(json.dumps(sa.run(q)))


def run_isolated(q: str, tpl: str | None = None) -> dict | None:
    out = base / "sa_one" / f"{q}__{tpl}.json"
    out.parent.mkdir(exist_ok=True)
    out.unlink(missing_ok=True)
    cmd = [sys.executable, "-I", __file__, "sa", tag, "--one", q, "--out", str(out)] + (["--tpl", tpl] if tpl else [])
    r = subprocess.run(cmd, capture_output=True, text=True)
    return json.loads(out.read_text()) if r.returncode == 0 and out.exists() else None


if "--one" in sys.argv:
    a = sys.argv
    child(a[a.index("--one") + 1], a[a.index("--tpl") + 1] if "--tpl" in a else None, Path(a[a.index("--out") + 1]))
    sys.exit(0)

if arm == "sa":
    for f in sorted((base / "sa_targets").glob("*.json")):
        if (dst / f.name).exists():
            continue
        q = f.stem
        r = run_isolated(q)
        if r is None:  # Vina aborted: redo template by template and drop the templates that abort
            t = json.loads(f.read_text())
            parts, dropped = [], []
            for tm in t["templates"]:
                rr = run_isolated(q, tm["name"])
                (parts.append(rr) if rr is not None else dropped.append(tm["name"]))
            cand = sorted((p for rr in parts for p in rr["poses"]), key=lambda c: -c["score"])[:sa.N_OUT]
            r = {"query": q, "poses": cand, "log": {"templates": len(t["templates"]), "vina_abort_templates_dropped": dropped,
                                                    "kept": len(cand)}}
        (dst / f.name).write_text(json.dumps(r))
        print(q, r["log"], f"best align {r['poses'][0]['score']:.2f}" if r["poses"] else "no pose", flush=True)
else:
    for f in sorted((base / "targets").glob("*.json")):
        if (dst / f.name).exists():
            continue
        t = json.loads(f.read_text())
        r = pd_.run(arm, t)
        (dst / f.name).write_text(json.dumps(r))
        best = r["poses"][0]["vina"] if r["poses"] else float("nan")
        print(t["query"], arm, r["log"], f"poses {len(r['poses'])} best {best:.2f}", flush=True)
print("DONE", arm, tag)
