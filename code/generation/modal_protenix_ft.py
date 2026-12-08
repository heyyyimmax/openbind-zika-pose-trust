"""Protenix fine-tune on Modal (PREREG-finetune-2026-10-30). This file: Phase B, data preparation in a CPU container.

Protenix's own code (the v2.0.0 clone, commit 2475421) runs only here.
- Training root: a separate copy of the inference cache's `common/` in the Volume "openbind-ft", so the inference cache
  (Volume "protenix-cache") stays exactly as the frozen runs used it.
- Tune ligand codes missing from that CCD are added from wwPDB (CC0), and only their RDKit entries are built, with
  Protenix's own builder (scripts/gen_ccd_cache.py).
- The cleaned mmCIFs (scripts/ft_prep_cif.py) go through scripts/prepare_training_data.py.
- Then the Phase B gate checks every pickle, plus MSA query = entity sequence.

Usage (from openbind-zika/):
  OPENBIND_TIMEOUT_MIN=30 .venv/bin/modal run scripts/modal_protenix_ft.py --cif-dir data/finetune/cif_tune \
      --msa-dir predictions/protenix_tune/inputs/msa [--limit 2]                       # Phase B (do NOT re-run: prep rmtree's the data)

Phase C/D additions (PREREG-finetune Deviation 3). Three timeouts, one variable each, read at launch:
  OPENBIND_TRAIN_TIMEOUT_MIN (training containers, default 30; the pilot needs 130 and refuses to start with less)
  OPENBIND_INFER_TIMEOUT_MIN (inference containers, default 45)
  OPENBIND_TIMEOUT_MIN       (data prep and checkpoint diff, default 30)
  env OPENBIND_TRAIN_TIMEOUT_MIN=130 .venv/bin/modal run --detach scripts/modal_protenix_ft.py::pilot --confirm yes
  OPENBIND_INFER_TIMEOUT_MIN=45 .venv/bin/modal run scripts/modal_protenix_ft.py::infer_fan --tasks-json <file from scripts/ft_pilot_tasks.py>
Smoke (5 steps, 3 checkpoints): ...::smoke --steps 5 --recipe L --gpu H100 --ckpt-every 2.
The container does NOT see the launch environment: values the container needs (timeouts) are passed as arguments.
"""
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import tempfile
import threading
import time
from pathlib import Path

import modal

SRC = os.environ.get("PROTENIX_SRC", "external/protenix-v2.0.0")
CACHE, FT = "/cache", "/ft"
TIMEOUT_MIN = int(os.environ.get("OPENBIND_TIMEOUT_MIN", "30"))                # data prep, checkpoint diff
TRAIN_TIMEOUT_MIN = int(os.environ.get("OPENBIND_TRAIN_TIMEOUT_MIN", "30"))    # training containers (hard cap)
INFER_TIMEOUT_MIN = int(os.environ.get("OPENBIND_INFER_TIMEOUT_MIN", "45"))    # inference containers (hard cap)

image = (
    modal.Image.from_registry("nvidia/cuda:12.6.3-devel-ubuntu22.04", add_python="3.11")
    .apt_install("git", "build-essential", "wget", "libxrender1", "libxext6")
    .pip_install("ninja", "protenix==2.0.0")
    .env({"CUDA_HOME": "/usr/local/cuda", "TORCH_CUDA_ARCH_LIST": "8.0;8.9;9.0"})
    .add_local_dir(SRC, "/opt/protenix-src", copy=True, ignore=[".git", "assets", "examples"])
    .add_local_file(str(Path(__file__).parent / "ft_train.py"), "/opt/ft/ft_train.py", copy=True)
)
app = modal.App("openbind-protenix-ft", image=image)
cache_vol = modal.Volume.from_name("protenix-cache")
ft_vol = modal.Volume.from_name("openbind-ft", create_if_missing=True)
out_vol = modal.Volume.from_name("openbind-outputs", create_if_missing=True)
MODEL, OUT = "protenix_base_default_v1.0.0", "/outputs"
DS = "weightedPDB_before2109_wopb_nometalc_0925"


def _train_root() -> Path:
    """The training root: a copy of the inference cache's common/ (plus added CCD entries), and empty stand-ins for
    the template, RNA and release-date files Protenix opens at start-up even when those features are off."""
    root = Path(FT) / "root"
    for rel in ("common/seq_to_pdb_index.json", "common/release_date_cache.json", "common/obsolete_to_successor.json",
                "rna_msa/rna_sequence_to_pdb_chains.json"):
        f = root / rel
        if not f.exists():
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text("{}")
    (root / "rna_msa/msas").mkdir(parents=True, exist_ok=True)
    return root


def file_sha256(path, chunk: int = 1 << 24) -> str:
    """Streamed full-file SHA-256 (checkpoints are about 1.5 GB)."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def package_versions() -> dict:
    """Versions of the packages that decide the numbers (the image is not pinned: transitive versions float if Modal's layer cache expires)."""
    import importlib.metadata as md
    out = {}
    for n in ("torch", "protenix", "numpy", "rdkit", "gemmi", "biotite", "cuequivariance", "cuequivariance-torch", "cuequivariance-ops-torch-cu12"):
        try:
            out[n] = md.version(n)
        except Exception:  # noqa: BLE001
            out[n] = None
    return out


# Silent substitutes in Protenix's trainer: a NaN loss becomes a zero-loss step (runner/train.py:608) and a failing training complex is
# replaced by a random one (protenix/data/pipeline/dataset.py:348, random_sample_if_failed; it also writes <run_dir>/errors/*.json).
BAD_RE = re.compile(r"Skip iteration with NaN loss|\[skip data")
KEEP_RE = re.compile(r"learning rate|Saved merged EMA|FT_RECIPE|Traceback|Error|Finished training|Step \d+, eval|\[launcher\]|\[commit\]|\[WATCHDOG\]|\[SPEED\]|\[STALL\]")
STEP_RE = re.compile(r"Step (\d+) train metrics")
PROGRESS_RE = re.compile(r"^\[step \d+: \d+/\d+\]")
TS_RE = re.compile(r"\d{4}-\d\d-\d\d \d\d:\d\d:\d\d,\d+ ")


def commit_retry(vol, tries: int = 3) -> bool:
    """Volume commit that cannot lose a result: a failing commit (Modal reloads the Volume, which fails with open files) is retried."""
    for i in range(tries):
        try:
            vol.commit()
            return True
        except Exception as e:  # noqa: BLE001
            print(f"[commit] attempt {i + 1}/{tries} failed: {type(e).__name__}: {e}", flush=True)
            time.sleep(5)
    return False


def run_logged(cmd: list[str], cwd: str, env: dict, rdir: Path, vol, total_steps: int, timeout_s: int | None, max_bad: int = 3,
               poll_s: float = 20.0, settle_s: float = 5.0, stall_s: float = 900.0, finish_grace_s: float = 120.0) -> tuple[int, str, dict]:
    """Run `cmd` (the training wrapper) and stream its output. Every line goes to a log in /tmp (flushed), the important ones to the container
    log; the log is copied to <rdir>/train.log on the Volume by the committer thread and at the end (no file stays open on the Volume, so
    a commit's reload cannot fail on it). The child runs in its own process group; every kill below takes the whole group.
    - Watchdog: killed at the `max_bad`-th NaN-skip / skipped-data line (it would otherwise keep running on garbage). A log line may carry
      the tqdm bar in front of the logging record; the record is written from its timestamp on, so no skip line is ever dropped.
    - Stall: killed if no line arrives for `stall_s` (steps log every 5; the slowest startup seen is about 3 min).
    - Post-finish: after "Finished training" (all checkpoints are saved by then) the process gets `finish_grace_s` to exit; if it does not,
      it is killed and counted as a clean finish (returncode 0, post_finish_kill true) instead of billing to the container timeout.
    - Speed guard: from step 49 on, the rate between logged steps 9 and now projects the end of the run; if the projection passes the
      container timeout minus 5 min at two consecutive log lines, the run is killed early instead of being cut off at the end.
    - Checkpoints: vol.commit() as soon as a *_ema_*.pt file has stopped growing, so a later crash or timeout keeps it. A failing commit
      is counted (commit_errors), never fatal.
    Returns (returncode, tail of the log, stats)."""
    stats = {"bad_lines": 0, "killed_by": None, "post_finish_kill": False, "commits": 0, "commit_errors": 0, "s_per_step": None, "last_step": None}
    t0 = time.time()
    local_log = Path(tempfile.mkdtemp()) / "train.log"
    proc = subprocess.Popen(cmd, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                            errors="replace", bufsize=1, start_new_session=True)
    stop = threading.Event()
    st = {"last_line": time.time(), "finished_at": None}
    done: dict[str, int] = {}

    def kill_group(reason: str) -> None:
        if reason == "post_finish":
            stats["post_finish_kill"] = True
        elif stats["killed_by"] is None:
            stats["killed_by"] = reason
        try:
            os.killpg(proc.pid, signal.SIGKILL)  # start_new_session: the group id is the child's pid
        except ProcessLookupError:
            pass

    def sync_log() -> None:
        if local_log.exists():
            shutil.copyfile(local_log, rdir / "train.log")

    def monitor() -> None:
        while not stop.wait(min(poll_s, 5.0)):
            now = time.time()
            if st["finished_at"] is not None and now - st["finished_at"] > finish_grace_s:
                print(f"[WATCHDOG] process still alive {finish_grace_s:.0f} s after 'Finished training': killing it (checkpoints are saved)", flush=True)
                kill_group("post_finish")
                return
            if now - st["last_line"] > stall_s:
                print(f"[STALL] no output for {stall_s / 60:.0f} min: killing the run", flush=True)
                kill_group("stall")
                return

    def committer() -> None:
        while not stop.wait(poll_s):
            try:
                sync_log()
                for p in list(rdir.rglob("*_ema_*.pt")):
                    size = p.stat().st_size
                    if size > 0 and done.get(str(p)) != size:
                        time.sleep(settle_s)
                        if p.stat().st_size == size:  # unchanged for settle_s: torch.save has finished
                            vol.commit()
                            done[str(p)] = size
                            stats["commits"] += 1
                            print(f"[commit] {p.name} {size / 1e9:.2f} GB", flush=True)
            except Exception as e:  # noqa: BLE001
                stats["commit_errors"] += 1
                print(f"[commit] error (not fatal): {type(e).__name__}: {e}", flush=True)

    threads = [threading.Thread(target=monitor, daemon=True), threading.Thread(target=committer, daemon=True)]
    for th in threads:
        th.start()
    tail: list[str] = []
    seen: dict[int, float] = {}
    over = 0
    with open(local_log, "w") as lf:
        for line in proc.stdout:  # type: ignore[union-attr]
            st["last_line"] = time.time()
            if st["finished_at"] is None and "Finished training" in line:
                st["finished_at"] = st["last_line"]
            ts = TS_RE.search(line)
            glued = bool(PROGRESS_RE.match(line))
            if not glued or ts or BAD_RE.search(line) or "Error" in line:
                lf.write(line[ts.start():] if (glued and ts) else line)
                lf.flush()
            tail.append(line[ts.start():] if (glued and ts) else line)
            del tail[:-300]
            if KEEP_RE.search(line):
                print((line[ts.start():] if (glued and ts) else line).rstrip()[:300], flush=True)
            if BAD_RE.search(line):
                stats["bad_lines"] += 1
                if stats["bad_lines"] >= max_bad:
                    print(f"[WATCHDOG] {stats['bad_lines']} NaN-skip / skipped-data lines: killing the run", flush=True)
                    kill_group("watchdog")
                    break
            m = STEP_RE.search(line)
            if m:
                s, now = int(m.group(1)), time.time()
                seen[s] = now
                stats["last_step"] = s
                lm = re.search(r"'train/loss\.avg': (?:np\.float64\()?([-+]?(?:nan|inf|[0-9.eE+-]+))", line)
                print(f"[train] step {s} loss {lm.group(1) if lm else '?'} t={now - t0:.0f}s", flush=True)
                if 9 in seen and s >= 49 and timeout_s:
                    rate = (now - seen[9]) / (s - 9)
                    stats["s_per_step"] = round(rate, 2)
                    projected = (now - t0) + (total_steps - 1 - s) * rate + 120  # + final save, EMA, last-step evaluate
                    over = over + 1 if projected > timeout_s - 300 else 0
                    if over >= 2:
                        print(f"[SPEED] {rate:.1f} s/step projects the end at {projected / 60:.0f} min, past the {timeout_s / 60:.0f} min timeout: "
                              f"killing the run now instead of at the end", flush=True)
                        kill_group("speed_guard")
                        break
    rc = proc.wait()
    stop.set()
    for th in threads:
        th.join(timeout=30)
    if stats["post_finish_kill"] and stats["killed_by"] is None:
        rc = 0
    try:
        sync_log()
    except Exception as e:  # noqa: BLE001
        print(f"[commit] final log copy failed: {e}", flush=True)
    stats["final_commit_ok"] = commit_retry(vol)
    return rc, "".join(tail)[-6000:], stats


TRAIN_KW = dict(volumes={CACHE: cache_vol, FT: ft_vol}, cpu=4, memory=32768, timeout=TRAIN_TIMEOUT_MIN * 60, max_inputs=1)  # one input per container: no idle tail, no reuse


@app.function(gpu="A100-80GB", **TRAIN_KW)
def train(*a, **k) -> dict:
    return _train(*a, **k)


@app.function(gpu="H100", **TRAIN_KW)
def train_h100(*a, **k) -> dict:
    return _train(*a, **k)


def _train(run: str, recipe: str, lr: float, steps: int, ckpt_every: int, train_ids: list[str], test_ids: list[str],
           data_tag: str = "tune", extra: list[str] | None = None, timeout_s: int | None = None) -> dict:
    """timeout_s is passed by the launcher: the container does not see the launch environment, so it cannot read the timeout itself."""
    import pandas as pd

    root = _train_root()
    data, rdir = Path(FT) / "data" / data_tag, Path(FT) / "runs" / run
    assert not rdir.exists(), f"{rdir} exists; runs are never overwritten"
    rdir.mkdir(parents=True)
    idx = pd.read_csv(data / "indices_one.csv", dtype=str)
    want = {i.lower() for i in train_ids}
    tr = idx[idx.pdb_id.isin(want)]
    assert len(tr) == len(want), f"train ids missing from the index: {sorted(want - set(tr.pdb_id))}"
    tr.to_csv(rdir / "train.csv", index=False)
    te = idx[idx.pdb_id.isin({i.lower() for i in test_ids})]
    te.to_csv(rdir / "test.csv", index=False)
    ck = f"{CACHE}/protenix/checkpoint/{MODEL}.pt"
    b = lambda k, v: [f"--data.{DS}.base_info.{k}", str(v)]  # noqa: E731
    t = lambda k, v: [f"--data.posebusters_0925.base_info.{k}", str(v)]  # noqa: E731
    args = ["--model_name", MODEL, "--project", "zika", "--run_name", run, "--base_dir", str(rdir / "out"),
            "--use_wandb", "false", "--dtype", "bf16", "--seed", "42",
            "--load_checkpoint_path", ck, "--load_ema_checkpoint_path", ck, "--ema_decay", "0.99",
            "--lr", str(lr), "--lr_scheduler", "cosine_annealing", "--warmup_steps", "50", "--max_steps", str(steps),
            "--train_crop_size", "384", "--diffusion_batch_size", "48", "--model.N_cycle", "4",
            "--sample_diffusion.N_step", "20", "--log_interval", "5", "--eval_interval", str(10 ** 6),
            "--checkpoint_interval", str(ckpt_every), "--data.num_dl_workers", "4",
            "--data.train_sets", DS, *b("mmcif_dir", data / "cif"), *b("bioassembly_dict_dir", data / "bioassembly"),
            *b("indices_fpath", rdir / "train.csv"), f"--data.{DS}.sampler_configs.sampler_type", "uniform",
            "--data.test_sets", "posebusters_0925", *t("mmcif_dir", data / "cif"),
            *t("bioassembly_dict_dir", data / "bioassembly"), *t("indices_fpath", rdir / "test.csv"),
            "--data.msa.prot_seq_or_filename_to_msadir_jsons", str(data / "seq_to_msa.json"),
            "--data.msa.prot_msadir_raw_paths", str(data / "msa"),
            "--data.msa.enable_rna_msa", "false", "--data.template.enable_prot_template", "false", *(extra or [])]
    env = {**os.environ, "PROTENIX_ROOT_DIR": str(root), "PYTHONPATH": "/opt/protenix-src", "FT_RECIPE": recipe}
    peak = {"mib": 0}
    stop = threading.Event()

    def poll() -> None:
        while not stop.is_set():
            q = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,name", "--format=csv,noheader,nounits"],
                               capture_output=True, text=True).stdout.strip().split(",")
            if q and q[0].strip().isdigit():
                peak["mib"], peak["gpu"] = max(peak["mib"], int(q[0])), q[1].strip()
            stop.wait(5)

    th = threading.Thread(target=poll, daemon=True)
    th.start()
    hashes = {"ft_train_py": file_sha256("/opt/ft/ft_train.py"), "indices_one_csv": file_sha256(data / "indices_one.csv"),
              "train_csv": file_sha256(rdir / "train.csv"), "test_csv": file_sha256(rdir / "test.csv")}
    print(f"[launcher] run={run} recipe={recipe} lr={lr} steps={steps} ckpt_every={ckpt_every} n_train={len(tr)} n_test={len(te)} "
          f"timeout_s={timeout_s} sha256={json.dumps(hashes)}", flush=True)
    start = time.time()
    rc, tail, stats = run_logged(["python", "-u", "/opt/ft/ft_train.py", *args], "/opt/protenix-src", env, rdir, ft_vol, steps, timeout_s)
    stop.set()
    ckpts = sorted(str(p.relative_to(rdir)) for p in rdir.rglob("*.pt"))
    err_files = sorted(str(p.relative_to(rdir)) for p in rdir.glob("out/*/errors/*.json"))  # Protenix save_error_data (dataset.py:331)
    res = {"run": run, "recipe": recipe, "lr": lr, "steps": steps, "returncode": rc, "watchdog": stats,
           "n_error_files": len(err_files), "error_files": err_files[:20],
           "wall_s": round(time.time() - start, 1), "peak_gpu_mib": peak["mib"], "gpu": peak.get("gpu"),
           "checkpoints": ckpts, "ckpt_bytes": {c: (rdir / c).stat().st_size for c in ckpts}, "sha256": hashes, "versions": package_versions(),
           "n_train": len(tr), "n_test": len(te), "args": " ".join(args)}
    (rdir / "result.json").write_text(json.dumps(res, indent=1))
    res["final_commit_ok"] = commit_retry(ft_vol)
    return {**res, "log_tail": tail}


def infer_checks(out: Path, names: list[str], seeds: list[str], n_samples: int) -> dict:
    """Completeness of a Protenix run: every compound x seed x sample has its structure and its confidence file, and Protenix's ERR folder
    is empty. Protenix catches per-sample exceptions, writes ERR/<name>.txt and still exits 0 (runner/inference.py:503-518)."""
    missing = []
    for n in names:
        for sd in seeds:
            d = out / n / f"seed_{sd}" / "predictions"
            for k in range(n_samples):
                if not (d / f"{n}_sample_{k}.cif").exists() or not (d / f"{n}_summary_confidence_sample_{k}.json").exists():
                    missing.append(f"{n}/seed_{sd}/sample_{k}")
    err = sorted(p.name for p in (out / "ERR").glob("*")) if (out / "ERR").exists() else []
    return {"expected": len(names) * len(seeds) * n_samples, "missing": len(missing), "missing_head": missing[:10], "error_files": err[:10]}


@app.function(volumes={CACHE: cache_vol, FT: ft_vol, OUT: out_vol}, gpu="L40S", cpu=4, memory=32768,
              timeout=INFER_TIMEOUT_MIN * 60, max_inputs=1)
def infer(run: str, ckpt: str, jobs: str, msas: dict[str, bytes], flags: list[str]) -> dict:
    """Protenix inference exactly as scripts/modal_protenix.py (same package, flags, GPU type and MSAs), with the
    checkpoint either "base" (the inference cache's file) or a merged fine-tune checkpoint on the openbind-ft Volume."""
    import hashlib
    import subprocess
    import time

    iroot = Path(tempfile.mkdtemp(prefix="iroot_"))  # per call: a container is never reused (max_inputs=1), and a reused one could not collide
    (iroot / "checkpoint").mkdir(parents=True, exist_ok=True)
    os.symlink(f"{CACHE}/protenix/common", iroot / "common")
    src = f"{CACHE}/protenix/checkpoint/{MODEL}.pt" if ckpt == "base" else f"{FT}/{ckpt}"
    assert Path(src).exists(), f"checkpoint {src} not found on the Volume"
    os.symlink(src, iroot / "checkpoint" / f"{MODEL}.pt")
    inp, out = Path(tempfile.mkdtemp(prefix="in_")), Path(OUT) / run
    assert not out.exists(), f"{out} exists; outputs are never overwritten"
    for rel, data in msas.items():
        f = inp / "msa" / rel
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(data)
    jobs = jobs.replace("MSADIR", f"{inp}/msa")
    (inp / "inputs.json").write_text(jobs)
    out.mkdir(parents=True)
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
                         capture_output=True, text=True).stdout.strip()
    manifest = {"run": run, "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "model": MODEL,
                "checkpoint": ckpt, "checkpoint_sha256": file_sha256(src),
                "protenix_version": "2.0.0", "flags": " ".join(flags), "msa": "data/msa (shared, converted to a3m)",
                "n_inputs": len(json.loads(jobs)), "compounds": [j["name"] for j in json.loads(jobs)],
                "hardware": f"modal {gpu}", "inputs_sha256": hashlib.sha256(jobs.encode()).hexdigest(),
                "script": "modal_protenix_ft.py::infer", "versions": package_versions()}
    start = time.time()
    proc = subprocess.run(["protenix", "pred", "-i", str(inp / "inputs.json"), "-o", str(out), "-n", MODEL, *flags],
                          capture_output=True, text=True, env={**os.environ, "PROTENIX_ROOT_DIR": str(iroot)})
    manifest["wall_s"], manifest["returncode"] = round(time.time() - start, 1), proc.returncode
    seeds = flags[flags.index("-s") + 1].split(",") if "-s" in flags else ["101"]
    n_samples = int(flags[flags.index("-e") + 1]) if "-e" in flags else 5
    manifest["checks"] = infer_checks(out, manifest["compounds"], seeds, n_samples)
    manifest["complete"] = bool(proc.returncode == 0 and manifest["checks"]["missing"] == 0 and not manifest["checks"]["error_files"])
    (out / "run_manifest.json").write_text(json.dumps(manifest, indent=1))
    (out / "protenix.log").write_text(proc.stdout + "\n--- stderr ---\n" + proc.stderr)
    out_vol.commit()
    return {**manifest, "log_tail": (proc.stdout + proc.stderr)[-2500:]}


@app.function(volumes={CACHE: cache_vol, FT: ft_vol}, cpu=4, memory=32768, timeout=TIMEOUT_MIN * 60)
def prep(cifs: dict[str, bytes], ligands: dict[str, str], msas: dict[str, bytes], tag: str) -> dict:
    import gzip
    import pickle
    import shutil
    import subprocess
    import sys
    import urllib.request

    root = Path(FT) / "root"
    os.environ["PROTENIX_ROOT_DIR"] = str(root)
    sys.path.insert(0, "/opt/protenix-src")
    common = root / "common"
    if not (common / "components.cif").exists():
        shutil.copytree(Path(CACHE) / "protenix/common", common)
    report = {"tag": tag, "ccd_added": [], "ccd_present": [], "entries": {}}

    # 1. CCD: add missing tune ligand codes (wwPDB CCD, CC0), and build only their RDKit entries
    from scripts.gen_ccd_cache import _get_component_rdkit_mol_processing
    pkl_path = common / "components.cif.rdkit_mol.pkl"
    with open(pkl_path, "rb") as f:
        mols = pickle.load(f)
    added = []
    for code in sorted(set(ligands.values())):
        if code in mols:
            report["ccd_present"].append(code)
            continue
        one = root / "ccd_added" / f"{code}.cif"
        one.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(f"https://files.rcsb.org/ligands/download/{code}.cif", one)
        mol = _get_component_rdkit_mol_processing((code, one))
        assert mol is not None and mol.GetNumAtoms() > 0, f"CCD build failed for {code}"
        with open(common / "components.cif", "a") as f:
            f.write("\n" + one.read_text())
        mols[code] = mol
        added.append({"code": code, "atoms": mol.GetNumAtoms(), "sanitized": bool(mol.sanitized),
                      "conf": mol.ref_conf_type})
    if added:
        with open(pkl_path, "wb") as f:
            pickle.dump(mols, f)
    report["ccd_added"] = added

    # 2. Protenix's own preparation
    data = Path(FT) / "data" / tag
    if data.exists():
        shutil.rmtree(data)
    (data / "cif").mkdir(parents=True)
    for name, b in cifs.items():
        (data / "cif" / name).write_bytes(b)
    proc = subprocess.run([sys.executable, "/opt/protenix-src/scripts/prepare_training_data.py", "-i", str(data / "cif"),
                           "-o", str(data / "indices.csv"), "-b", str(data / "bioassembly"), "-n", "4"],
                          capture_output=True, text=True, cwd="/opt/protenix-src",
                          env={**os.environ, "PYTHONPATH": "/opt/protenix-src"})
    report["prep_returncode"] = proc.returncode
    report["prep_log_tail"] = (proc.stdout + proc.stderr)[-3000:]

    # 3. MSAs: Protenix layout <raw>/<idx>/{pairing,non_pairing}.a3m and a {sequence: idx} JSON
    msa_root = data / "msa"
    queries = {}
    for rel, b in msas.items():
        f = msa_root / rel
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(b)
        if f.name == "non_pairing.a3m":
            lines = b.decode().splitlines()
            queries[lines[1].strip()] = f.parent.name
    (data / "seq_to_msa.json").write_text(json.dumps(queries))

    # 4. Phase B gate, per pickle
    import numpy as np
    for name, code in ligands.items():
        pdb = name.lower()
        p = data / "bioassembly" / f"{pdb}.pkl.gz"
        e = {"pkl": p.exists()}
        if p.exists():
            with gzip.open(p, "rb") as f:
                d = pickle.load(f)
            aa = d["atom_array"]
            lig = aa.res_name == code
            e["lig_atoms"] = int(lig.sum())
            e["lig_resolved"] = int(aa.is_resolved[lig].sum()) if hasattr(aa, "is_resolved") else None
            names = set(aa.atom_name[lig])
            e["atom_names_in_ccd"] = bool(names <= set(mols[code].atom_map)) if code in mols else False
            bonds = aa.bonds.as_array() if aa.bonds is not None else np.zeros((0, 3), int)
            li = set(np.where(lig)[0])
            e["lig_bonds"] = int(sum(1 for i, j, _ in bonds if i in li and j in li))
            e["ccd_heavy_bonds"] = (int(sum(1 for b in mols[code].GetBonds() if b.GetBeginAtom().GetAtomicNum() > 1
                                        and b.GetEndAtom().GetAtomicNum() > 1)) if code in mols else None)
            e["tokens"] = int(len(d["token_array"]))
            e["resolution"] = float(d.get("resolution", -1))
            seqs = d.get("sequences", {})
            e["n_seqs"] = len(seqs)
            e["msa_found"] = [s in queries for s in seqs.values()]
        report["entries"][name] = e
    ft_vol.commit()
    return report


@app.local_entrypoint()
def smoke(steps: int = 5, recipe: str = "L", gpu: str = "A100-80GB", ckpt_every: int = 0) -> None:
    """Plumbing check: a few steps on 3 pilot-training complexes; no held-out compound is involved. With --ckpt-every 2 and
    --steps 5 it writes three checkpoints (files 1_, 3_, 4_ema_0.99.pt), exercising the multi-checkpoint save, the commit thread and the live log."""
    import pandas as pd

    f = pd.read_csv("data/finetune/pilot_folds.csv")
    tr = sorted(f[f.group != 1].pdb)[:3]
    run = f"smoke_{recipe}_{gpu.split('-')[0].lower()}_{steps}s_{int(time.time())}"
    fn = {"A100-80GB": train, "H100": train_h100}[gpu]
    r = fn.remote(run, recipe, 1e-3 if recipe == "L" else 1e-4, steps, ckpt_every or steps, tr, tr[:1], timeout_s=TRAIN_TIMEOUT_MIN * 60)
    Path("logs/finetune").mkdir(parents=True, exist_ok=True)
    Path(f"logs/finetune/{run}.json").write_text(json.dumps(r, indent=1))
    print(json.dumps({k: v for k, v in r.items() if k != "log_tail"}, indent=1))
    print(r["log_tail"][-4000:])


@app.local_entrypoint()
def smoke_pair(steps: int = 5, ckpt_every: int = 2, confirm: str = "") -> None:
    """Rehearsal of the pilot's launch pattern: F and L at once on two H100 containers, 5 steps, 3 checkpoints each (files 1_, 3_, 4_),
    on 3 pilot-training complexes (no held-out compound). Exercises the detached launch, the live log, the checkpoint commits with two writers on one
    Volume, the stall/post-finish handling and the result files. Run:  .venv/bin/modal run --detach scripts/modal_protenix_ft.py::smoke_pair --confirm yes"""
    import pandas as pd

    est = 2 * (205 + 20) * H100_S
    print(f"smoke_pair: 2 x H100, {steps} steps, estimated ${est:.2f} (hard cap {TRAIN_TIMEOUT_MIN} min each)")
    if confirm != "yes":
        raise SystemExit("dry run only. Pass --confirm yes once Max has said yes to this spend.")
    tr = sorted(pd.read_csv("data/finetune/pilot_folds.csv").query("group != 1").pdb)[:3]
    stamp = int(time.time())
    calls = {rec: train_h100.spawn(f"smoke_{rec}_h100_{steps}s_{stamp}", rec, lr, steps, ckpt_every, tr, tr[:1], timeout_s=TRAIN_TIMEOUT_MIN * 60)
             for rec, lr in (("L", 1e-3), ("F", 1e-4))}
    Path("logs/finetune").mkdir(parents=True, exist_ok=True)
    for rec, c in calls.items():
        try:
            r = c.get()
        except Exception as e:  # noqa: BLE001
            print(f"{rec}: FAILED {type(e).__name__}: {e}")
            continue
        Path(f"logs/finetune/{r['run']}.json").write_text(json.dumps(r, indent=1))
        Path(f"logs/finetune/{r['run']}.log").write_text(r["log_tail"])
        print(json.dumps({k: v for k, v in r.items() if k not in ("log_tail", "args", "versions")}, indent=1))


@app.local_entrypoint()
def main(cif_dir: str, msa_dir: str, limit: int = 0, tag: str = "tune", confirm: str = "") -> None:
    """Phase B data preparation. DESTRUCTIVE: it deletes /ft/data/<tag>, including indices_one.csv, which no code in the repo can rebuild.
    The tune data is prepared and checked; do not run this again."""
    import pandas as pd

    if confirm != "i-know-this-deletes-indices_one-csv":
        raise SystemExit("refusing: prep rmtree's /ft/data/<tag> (indices_one.csv is not regenerated). Pass --confirm i-know-this-deletes-indices_one-csv")

    m = pd.read_csv(Path(cif_dir) / "manifest.csv")
    if limit:
        m = m.head(limit)
    cifs = {f"{p.lower()}.cif": (Path(cif_dir) / f"{p.lower()}.cif").read_bytes() for p in m.pdb}
    ligands = dict(zip(m.pdb, m.comp))
    msas = {str(p.relative_to(msa_dir)): p.read_bytes() for p in Path(msa_dir).rglob("*.a3m")}
    print(f"prep {tag}: {len(cifs)} entries, {len(set(ligands.values()))} ligand codes, {len(msas)} MSA files")
    r = prep.remote(cifs, ligands, msas, tag)
    out = Path(cif_dir) / f"modal_prep_{tag}.json"
    out.write_text(json.dumps(r, indent=1))
    print(json.dumps({k: v for k, v in r.items() if k != "entries"}, indent=1)[:4000])
    print(f"entries: {len(r['entries'])}; report saved to {out}")


@app.local_entrypoint()
def infer_check(compound: str, ckpt: str, tag: str) -> None:
    """Pipeline check: one pilot-training compound through `infer`, seed 101 and the frozen flags. With ckpt "base" the
    poses should reproduce the frozen protenix_tune samples; with a fine-tune checkpoint, the merged weights must load."""
    root = Path("predictions/protenix_tune/inputs")
    jobs = [j for j in json.loads((root / "inputs.json").read_text()) if j["name"] == compound]
    assert len(jobs) == 1
    msas = {str(p.relative_to(root / "msa")): p.read_bytes() for p in (root / "msa").rglob("*.a3m")}
    r = infer.remote(f"ftcheck/{tag}", ckpt, json.dumps(jobs), msas, ["-s", "101", "-e", "5", "--use_msa", "true"])
    print(json.dumps({k: v for k, v in r.items() if k not in ("log_tail", "compounds")}, indent=1))
    print(r["log_tail"][-1500:])


@app.function(volumes={CACHE: cache_vol, FT: ft_vol}, cpu=2, memory=16384, timeout=900)
def ckpt_diff(ckpt: str) -> dict:
    """Which tensors a fine-tune changed vs the base checkpoint (freezing check: L must change only LoRA targets and the
    confidence head outside its own pairformer; F changes everything trainable)."""
    import torch

    base = torch.load(f"{CACHE}/protenix/checkpoint/{MODEL}.pt", map_location="cpu", weights_only=False)["model"]
    base = {k[7:] if k.startswith("module.") else k: v for k, v in base.items()}
    ft = torch.load(f"{FT}/{ckpt}", map_location="cpu", weights_only=False)["model"]
    assert set(ft) == set(base), "key sets differ"
    changed = {k: float((ft[k].float() - base[k].float()).abs().max()) for k in base if not torch.equal(ft[k], base[k])}
    top = lambda k: ".".join(k.split(".")[:2])  # noqa: E731
    by = {}
    for k in changed:
        by[top(k)] = by.get(top(k), 0) + 1
    return {"ckpt": ckpt, "tensors": len(base), "changed": len(changed), "changed_by_module": by,
            "changed_outside_expected_L": sorted(k for k in changed if not (
                (k.startswith("pairformer_stack.") and k.endswith(".weight") and "linear_nobias_z" not in k)
                or (k.startswith("confidence_head.") and not k.startswith("confidence_head.pairformer_stack."))))[:20],
            "max_abs_change": max(changed.values()) if changed else 0.0,
            "max_change_outside_expected_L": max([v for k, v in changed.items() if not (
                (k.startswith("pairformer_stack.") and k.endswith(".weight") and "linear_nobias_z" not in k)
                or (k.startswith("confidence_head.") and not k.startswith("confidence_head.pairformer_stack.")))], default=0.0),
            "max_change_expected_L": max([v for k, v in changed.items() if (
                (k.startswith("pairformer_stack.") and k.endswith(".weight") and "linear_nobias_z" not in k)
                or (k.startswith("confidence_head.") and not k.startswith("confidence_head.pairformer_stack.")))], default=0.0)}


@app.local_entrypoint()
def phase_a(confirm: str = "") -> None:
    """PREREG-finetune Phase A (done): 20 steps of F and L on A100-80GB and H100, on 10 pilot-training complexes. Four GPU containers."""
    import pandas as pd

    if confirm != "yes":
        raise SystemExit("refusing: Phase A is done; it would start four GPU containers. Pass --confirm yes only with Max's yes.")

    f = pd.read_csv("data/finetune/pilot_folds.csv")
    tr = sorted(f[f.group != 1].pdb)[:10]
    stamp = int(time.time())
    calls = []
    for gpu, fn in (("a100", train), ("h100", train_h100)):
        for rec, lr in (("F", 1e-4), ("L", 1e-3)):
            calls.append((f"phaseA_{rec}_{gpu}_{stamp}", fn.spawn(f"phaseA_{rec}_{gpu}_{stamp}", rec, lr, 20, 20, tr, tr[:1])))
    out = {}
    for run, c in calls:
        r = c.get()
        out[run] = r
        print(json.dumps({k: v for k, v in r.items() if k not in ("log_tail", "args")}, indent=1))
    for run, r in out.items():
        if r["returncode"] == 0 and r["checkpoints"]:
            out[run]["diff"] = ckpt_diff.remote(f"runs/{run}/{r['checkpoints'][-1]}")
            print(run, json.dumps(out[run]["diff"])[:600])
    Path(f"logs/finetune/phaseA_{stamp}.json").write_text(json.dumps(out, indent=1))


@app.local_entrypoint()
def diff(ckpt: str) -> None:
    print(json.dumps({k: v for k, v in ckpt_diff.remote(ckpt).items() if k != "changed_by_module"}, indent=1))


# Phase C (PREREG-finetune Deviation 3). Nothing here runs without --confirm yes.
FROZEN_INPUTS = {"data/finetune/pilot_folds.csv": "4768b277089de8405070395ba829c29b56cb25152a7bf4d2329f09bbcf7a71c5",
                 "data/finetune/pilot_g1_order.txt": "9f1de2be2d48d9489283a6f97c6074871a972b60cbdd420c3cf80e9c766fab0e",
                 "data/finetune/pilot_m1_subset_v2.csv": "f0d56042d87623379c2879e80eb4f7260e9962b16fe2e7016ced3fcfc2b052ec"}
H100_S, L40S_S = 0.001097 + 0.000123, 0.000542 + 0.000123   # $/s including 4 cores and 32 GiB (modal.com/pricing, read 2026-10-31)


def _launch(kind: str, jobs: list[tuple[str, str, float]], train_ids: list[str], steps: int, ckpt_every: int, again: str) -> None:
    """Spawn the training runs of `jobs` = [(run, recipe, lr)] on H100 and collect them. Guards, in order: a timeout that covers the run, the
    frozen input hashes, no earlier launch of this kind (unless --again yes), then a 'launching' record BEFORE any container starts."""
    here = Path(__file__).resolve()
    need = int((steps * 7.0 + 400) / 60) + 1
    est_lo, est_hi, cap = (steps * 5.5 + 175) * H100_S, (steps * 6.0 + 175) * H100_S, TRAIN_TIMEOUT_MIN * 60 * H100_S
    print(f"{kind}: {len(jobs)} x H100, {steps} steps each. Estimated ${len(jobs) * est_lo:.1f}-{len(jobs) * est_hi:.1f} in total; hard cap ${cap:.1f} per run "
          f"(timeout {TRAIN_TIMEOUT_MIN} min, needed >= {need} min).")
    if TRAIN_TIMEOUT_MIN < need or TRAIN_TIMEOUT_MIN > 140:
        raise SystemExit(f"refusing: OPENBIND_TRAIN_TIMEOUT_MIN={TRAIN_TIMEOUT_MIN} must be between {need} and 140")
    hashes = {}
    for rel, h in FROZEN_INPUTS.items():
        got = hashlib.sha256(Path(rel).read_bytes()).hexdigest()
        if got != h:
            raise SystemExit(f"refusing: {rel} is not the frozen file ({got[:12]} != {h[:12]})")
    hashes = {"modal_protenix_ft.py": hashlib.sha256(here.read_bytes()).hexdigest(),
              "ft_train.py": hashlib.sha256((here.parent / "ft_train.py").read_bytes()).hexdigest(),
              "PREREG-finetune-2026-10-30.md": hashlib.sha256((here.parents[1] / "PREREG-finetune-2026-10-30.md").read_bytes()).hexdigest()}
    logs = Path("logs/finetune")
    logs.mkdir(parents=True, exist_ok=True)
    prior = sorted(logs.glob(f"{kind}_*_calls.json"))
    if prior and again != "yes":
        raise SystemExit(f"refusing: {kind} was launched before ({prior[-1].name}). A second launch costs the full amount again; pass --again yes only deliberately.")
    stamp = int(time.time())
    calls_f = logs / f"{kind}_{stamp}_calls.json"
    meta = {"kind": kind, "stamp": stamp, "runs": [j[0] for j in jobs], "steps": steps, "ckpt_every": ckpt_every, "train_timeout_min": TRAIN_TIMEOUT_MIN,
            "train_ids": train_ids, "frozen_inputs": FROZEN_INPUTS, "script_sha256": hashes}
    calls_f.write_text(json.dumps({**meta, "status": "launching"}, indent=1))  # before any container exists
    # the trainer's last-step evaluate() runs regardless of eval_interval: test set = ONE training complex, so no held-out loss is printed
    calls = {run: train_h100.spawn(run, rec, lr, steps, ckpt_every, train_ids, train_ids[:1], timeout_s=TRAIN_TIMEOUT_MIN * 60) for run, rec, lr in jobs}
    calls_f.write_text(json.dumps({**meta, "status": "spawned", "calls": {k: c.object_id for k, c in calls.items()}}, indent=1))
    print(f"spawned {list(calls)}; call ids in {calls_f}\nTO ABORT: .venv/bin/modal app list   then   .venv/bin/modal app stop <app-id>   (a detached app keeps running if this window closes)")
    for run, c in calls.items():
        try:
            r = c.get()
        except Exception as e:  # noqa: BLE001 - the other run must still be collected
            print(f"{run}: FAILED {type(e).__name__}: {e}  (the run's result.json and train.log are on the Volume: runs/{run}/)")
            continue
        (logs / f"{run}.json").write_text(json.dumps(r, indent=1))
        (logs / f"{run}.log").write_text(r["log_tail"])
        print(json.dumps({k: v for k, v in r.items() if k not in ("log_tail", "args", "ckpt_bytes", "versions")}, indent=1))


@app.local_entrypoint()
def pilot(steps: int = 1000, ckpt_every: int = 250, confirm: str = "", again: str = "") -> None:
    """Phase C training: F (full, LR 1e-4) and L (LoRA, LR 1e-3), 1000 steps, H100, in parallel, on the 42 pilot-training complexes.
    Run detached:
      env OPENBIND_TRAIN_TIMEOUT_MIN=130 .venv/bin/modal run --detach scripts/modal_protenix_ft.py::pilot --confirm yes
    Results are also written to the Volume (runs/<run>/result.json, train.log), so a lost client loses nothing. Refuses a second launch."""
    import pandas as pd

    f = pd.read_csv("data/finetune/pilot_folds.csv")
    tr = sorted(f[f.group != 1].pdb)
    assert len(tr) == 42 and not set(tr) & set(f[f.group == 1].pdb), "training groups must be disjoint from the held-out fold"
    stamp = int(time.time())
    jobs = [(f"pilot_{rec}_{stamp}", rec, lr) for rec, lr in (("F", 1e-4), ("L", 1e-3))]
    if confirm != "yes":
        print("DRY RUN: guards below only; nothing starts without --confirm yes")
        need = int((steps * 7.0 + 400) / 60) + 1
        print(f"timeout {TRAIN_TIMEOUT_MIN} min (needed {need}-140); estimated ${2 * (steps * 5.5 + 175) * H100_S:.1f}-{2 * (steps * 6.0 + 175) * H100_S:.1f}; cap ${TRAIN_TIMEOUT_MIN * 60 * H100_S:.1f} per run")
        for rel, h in FROZEN_INPUTS.items():
            print(f"{rel}: {'OK' if hashlib.sha256(Path(rel).read_bytes()).hexdigest() == h else 'DIFFERENT FROM FROZEN'}")
        if TRAIN_TIMEOUT_MIN < need or TRAIN_TIMEOUT_MIN > 140:
            raise SystemExit(f"refusing: OPENBIND_TRAIN_TIMEOUT_MIN={TRAIN_TIMEOUT_MIN} must be between {need} and 140")
        raise SystemExit("dry run only. Pass --confirm yes once Max has said yes to this spend.")
    _launch("pilot", jobs, tr, steps, ckpt_every, again)


@app.local_entrypoint()
def phase_d_train(readout_json: str = "logs/finetune/pilot_readout.json", steps: int = 1000, ckpt_every: int = 250, confirm: str = "",
                  borderline_ok: str = "", again: str = "") -> None:
    """Phase D training: the recipe the pilot chose, on all 63 tune crystals, max_steps 1000 (Deviation 3 rule 8; the checkpoint at the chosen step
    is used later). Refuses unless the Phase C readout exists and says GO, or BORDERLINE with --borderline-ok yes."""
    import pandas as pd

    r = json.loads(Path(readout_json).read_text())
    final, chosen = r["FINAL"], r["chosen"]
    if final != "GO" and not (final == "BORDERLINE" and borderline_ok == "yes"):
        raise SystemExit(f"refusing: the Phase C readout says {final!r}. Phase D needs GO, or BORDERLINE with --borderline-ok yes from Max.")
    rec = chosen.split("_")[0]
    assert rec in ("F", "L"), chosen
    f = pd.read_csv("data/finetune/pilot_folds.csv")
    tr = sorted(f.pdb)
    assert len(tr) == 63, len(tr)
    stamp = int(time.time())
    print(f"Phase D: recipe {rec} (chosen {chosen}, verdict {final}), all {len(tr)} tune complexes, max_steps {steps}")
    if confirm != "yes":
        raise SystemExit("dry run only. Pass --confirm yes once Max has said yes to this spend.")
    _launch("phaseD", [(f"phaseD_{rec}_{stamp}", rec, 1e-3 if rec == "L" else 1e-4)], tr, steps, ckpt_every, again)


@app.local_entrypoint()
def infer_fan(tasks_json: str, inputs_dir: str = "predictions/protenix_tune/inputs", confirm: str = "") -> None:
    """Inference fan-out: one L40S container per task, from a tasks file written by scripts/ft_pilot_tasks.py. Task = {run, ckpt, names, seeds,
    n_samples}; `names` keep their order (Protenix consumes one RNG stream across a compound list, so the same order gives a paired comparison).
    Every task is checked for completeness (compounds x seeds x samples); the exit status is non-zero if any task is incomplete or failed."""
    tasks = json.loads(Path(tasks_json).read_text())
    root = Path(inputs_dir)
    allj = {j["name"]: j for j in json.loads((root / "inputs.json").read_text())}
    msas = {str(p.relative_to(root / "msa")): p.read_bytes() for p in (root / "msa").rglob("*.a3m")}
    args, est = [], 0.0
    for t in tasks:
        assert t["run"].startswith("ftpilot/") and not t["run"].endswith("/"), t["run"]
        miss = [n for n in t["names"] if n not in allj]
        assert not miss, f"{t['run']}: not in {root}/inputs.json: {miss}"
        flags = ["-s", ",".join(map(str, t["seeds"])), "-e", str(t.get("n_samples", 5)), "--use_msa", "true"]
        args.append((t["run"], t["ckpt"], json.dumps([allj[n] for n in t["names"]]), msas, flags))
        est_s = 200 + 15 * len(t["names"]) * len(t["seeds"])
        assert est_s < 0.8 * INFER_TIMEOUT_MIN * 60, (f"{t['run']}: about {est_s / 60:.0f} min of inference does not fit the {INFER_TIMEOUT_MIN} min timeout "
                                                       f"(set OPENBIND_INFER_TIMEOUT_MIN higher, or split the task into more shards)")
        est += est_s * L40S_S
    print(f"{len(args)} L40S containers: {[t['run'] for t in tasks]}\nestimated ${est:.2f} (hard cap {INFER_TIMEOUT_MIN} min each = ${INFER_TIMEOUT_MIN * 60 * L40S_S:.2f})")
    if confirm != "yes":
        raise SystemExit("dry run only. Pass --confirm yes once Max has said yes to this spend.")
    results = list(infer.starmap(args, return_exceptions=True, wrap_returned_exceptions=False))
    bad, out = 0, []
    for t, r in zip(tasks, results):
        if isinstance(r, Exception):
            print(f"{t['run']}: FAILED {type(r).__name__}: {r}")
            bad += 1
            out.append({"run": t["run"], "error": f"{type(r).__name__}: {r}"})
            continue
        ok = r["complete"]
        bad += not ok
        print(f"{t['run']}: complete={ok} returncode={r['returncode']} wall={r['wall_s']}s checks={r['checks']} ckpt_sha256={r['checkpoint_sha256'][:12]}")
        if not ok:
            print(r["log_tail"][-1500:])
        out.append({k: v for k, v in r.items() if k not in ("log_tail", "compounds") or not ok})
    Path("logs/finetune").mkdir(parents=True, exist_ok=True)
    Path(f"logs/finetune/infer_{Path(tasks_json).stem}_{int(time.time())}.json").write_text(json.dumps(out, indent=1))
    if bad:
        raise SystemExit(f"{bad} of {len(tasks)} tasks incomplete or failed")
