"""Run Protenix (protenix_base_default_v1.0.0, Apache-2.0, training cutoff 2021-09-30) on a Modal GPU.

Inputs come from scripts/gentest_inputs.py (inputs.json plus shared a3m MSAs; the placeholder MSADIR is replaced
by the container path). Weights and Protenix's data files download once into the Modal Volume "protenix-cache".
Outputs land in the Volume "openbind-outputs" under <run>/, with a run_manifest.json that records the hardware,
package version and an inputs hash. Only protenix_base_default_v1.0.0 is used: the 20250630 model's cutoff is after
every dev structure (PREREG-gentest-2026-10-20.md).

Usage (from openbind-zika/):
  OPENBIND_GPU=L40S OPENBIND_TIMEOUT_MIN=60 .venv/bin/modal run scripts/modal_protenix.py \
    --run gentest_A1_protenix --inputs predictions/gentest_A1_protenix/inputs [--limit 1] [--shards 4]
  .venv/bin/modal volume get --force openbind-outputs gentest_A1_protenix <empty scratch dir>/
"""
import hashlib
import json
import os
import time
from pathlib import Path

import modal

PROTENIX_VERSION = "2.0.0"
MODEL = "protenix_base_default_v1.0.0"
CACHE, OUT, INP = "/cache", "/outputs", "/tmp/in"
GPU = os.environ.get("OPENBIND_GPU", "L40S")
TIMEOUT_MIN = int(os.environ.get("OPENBIND_TIMEOUT_MIN", "30"))

# Protenix JIT-compiles a fused LayerNorm CUDA extension on import, so the image needs nvcc (devel image, CUDA 12.6
# to match the torch 2.7.1 wheels). TORCH_CUDA_ARCH_LIST 8.9 = L40S; set 8.0 for A100 or 9.0 for H100.
image = (
    modal.Image.from_registry("nvidia/cuda:12.6.3-devel-ubuntu22.04", add_python="3.11")
    .apt_install("git", "build-essential", "wget")
    .pip_install("ninja", f"protenix=={PROTENIX_VERSION}")
    .env({"PROTENIX_ROOT_DIR": f"{CACHE}/protenix", "CUDA_HOME": "/usr/local/cuda",
          "TORCH_CUDA_ARCH_LIST": os.environ.get("OPENBIND_CUDA_ARCH", "8.9")})
)
app = modal.App("openbind-protenix", image=image)
cache_vol = modal.Volume.from_name("protenix-cache", create_if_missing=True)
out_vol = modal.Volume.from_name("openbind-outputs", create_if_missing=True)


@app.function(volumes={CACHE: cache_vol, OUT: out_vol}, gpu=GPU, cpu=4, memory=32768, timeout=TIMEOUT_MIN * 60)
def predict(run: str, jobs: str, msas: dict[str, bytes], flags: list[str]) -> dict:
    import subprocess

    inp, out = Path(INP), Path(OUT) / run
    for rel, data in msas.items():
        f = inp / "msa" / rel
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(data)
    jobs = jobs.replace("MSADIR", f"{INP}/msa")
    (inp / "inputs.json").write_text(jobs)
    out.mkdir(parents=True, exist_ok=True)
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
                         capture_output=True, text=True).stdout.strip()
    pkg = subprocess.run(["pip", "show", "protenix"], capture_output=True, text=True).stdout
    manifest = {"run": run, "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "model": MODEL,
                "protenix_version": PROTENIX_VERSION, "flags": " ".join(flags),
                "msa": "data/msa (shared, converted to a3m)", "n_inputs": len(json.loads(jobs)),
                "compounds": [j["name"] for j in json.loads(jobs)], "hardware": f"modal {gpu}",
                "inputs_sha256": hashlib.sha256(jobs.encode()).hexdigest(), "pip_show": pkg.splitlines()[:3]}
    start = time.time()
    proc = subprocess.run(["protenix", "pred", "-i", str(inp / "inputs.json"), "-o", str(out), "-n", MODEL, *flags],
                          capture_output=True, text=True)
    manifest["wall_s"] = round(time.time() - start, 1)
    manifest["returncode"] = proc.returncode
    (out / "run_manifest.json").write_text(json.dumps(manifest, indent=1))
    (out / "protenix.log").write_text(proc.stdout + "\n--- stderr ---\n" + proc.stderr)
    cache_vol.commit()
    out_vol.commit()
    return {**manifest, "log_tail": (proc.stdout + proc.stderr)[-2500:]}


@app.local_entrypoint()
def main(run: str, inputs: str, limit: int = 0, seed: int = 101, shards: int = 1) -> None:
    root = Path(inputs)
    jobs = json.loads((root / "inputs.json").read_text())
    if limit:
        jobs = jobs[:limit]
    msas = {str(p.relative_to(root / "msa")): p.read_bytes() for p in (root / "msa").rglob("*.a3m")}
    flags = ["-s", str(seed), "-e", "5", "--use_msa", "true"]
    print(f"{run}: {len(jobs)} jobs, gpu {GPU}, timeout {TIMEOUT_MIN} min, flags {' '.join(flags)}")
    if shards == 1:
        res = predict.remote(run, json.dumps(jobs), msas, flags)
        print(json.dumps({k: v for k, v in res.items() if k not in ("log_tail", "compounds")}, indent=1))
        print(res["log_tail"])
        return
    # one container per shard, in parallel; outputs under <run>/shard_<k>/
    args = [(f"{run}/shard_{k}", json.dumps(jobs[k::shards]), msas, flags) for k in range(shards)]
    for res in predict.starmap(args):
        print(json.dumps({k: v for k, v in res.items() if k not in ("log_tail", "compounds")}, indent=1))
        print(res["log_tail"][-600:])
