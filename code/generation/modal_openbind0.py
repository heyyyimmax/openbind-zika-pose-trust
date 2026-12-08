"""Run OpenBind-0 (OpenFold3 0.5.0, checkpoint openbind-2025-06-30-174k = of3-ob-2025-06-30-174k.pt, Apache-2.0,
trained on public PDB through 2025-06-30, "no OpenBind data" per the OpenBind-0 blog) on Modal GPUs.

Use is restricted by a project rule: blind pool only, never weighted or selected on dev numbers.
Settings follow the organisers' baseline report (5 diffusion samples, 1 model seed, no templates), except that the
MSAs are our shared ones (the same as every other generator), not the ColabFold server:
  main   = main_<chain>/colabfold_main.a3m      (non-pairing rows, from the Protenix a3m conversion)
  paired = paired_<chain>/colabfold_paired.a3m  (pairing rows, aligned across chains)
  OpenFold3 keys MSAs by their parent directory name, so each chain needs its own uniquely named directory
  (identical names made chain B reuse chain A's 46-column MSA and crash).
Image: openfoldconsortium/openfold3:0.5-conda. Weights download once into the Modal Volume "openfold-cache".
Outputs: Volume "openbind-outputs" under <run>/shard_<k>/ (OpenFold3 layout), with run_manifest.json.

Usage (from openbind-zika/):
  OPENBIND_GPU=L40S OPENBIND_TIMEOUT_MIN=40 .venv/bin/modal run scripts/modal_openbind0.py --run ob0_smoke \
    --inputs predictions/protenix_blind/inputs --names ID1,ID2
"""
import hashlib
import json
import os
import time
from pathlib import Path

import modal

CACHE, OUT, INP = "/cache", "/outputs", "/tmp/in"
GPU = os.environ.get("OPENBIND_GPU", "L40S")
TIMEOUT_MIN = int(os.environ.get("OPENBIND_TIMEOUT_MIN", "30"))
CKPT = "openbind-2025-06-30-174k"

image = modal.Image.from_registry("openfoldconsortium/openfold3:0.5-conda").env({"OPENFOLD_CACHE": f"{CACHE}/of3"})
app = modal.App("openbind-ob0", image=image)
cache_vol = modal.Volume.from_name("openfold-cache", create_if_missing=True)
out_vol = modal.Volume.from_name("openbind-outputs", create_if_missing=True)


@app.function(volumes={CACHE: cache_vol, OUT: out_vol}, gpu=GPU, cpu=4, memory=49152, timeout=TIMEOUT_MIN * 60)
def predict(run: str, jobs: list[dict], msas: dict[str, bytes]) -> dict:
    import subprocess

    inp, out = Path(INP), Path(OUT) / run
    for rel, data in msas.items():
        f = inp / "msa" / rel
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(data)
    queries = {}
    for j in jobs:
        chains = [{"molecule_type": "protein", "chain_ids": c, "sequence": j["seq"][c],
                   "main_msa_file_paths": [str(inp / "msa" / f"main_{c}" / "colabfold_main.a3m")],
                   "paired_msa_file_paths": [str(inp / "msa" / f"paired_{c}" / "colabfold_paired.a3m")]} for c in ("A", "B")]
        chains.append({"molecule_type": "ligand", "chain_ids": "C", "smiles": j["smiles"]})
        queries[j["name"]] = {"chains": chains, "use_msas": True, "use_main_msas": True, "use_paired_msas": True}
    qjson = inp / "queries.json"
    qjson.write_text(json.dumps({"queries": queries}, indent=1))
    out.mkdir(parents=True, exist_ok=True)
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
                         capture_output=True, text=True).stdout.strip()
    # setup_openfold downloads the checkpoint (2.3 GB) and Biotite's CCD into the container (~30 s); do it per container
    setup = subprocess.run("setup_openfold --non-interactive", shell=True, capture_output=True, text=True)
    found = subprocess.run("find / -name of3-ob-2025-06-30-174k.pt -not -path '*/proc/*' 2>/dev/null | head -1",
                           shell=True, capture_output=True, text=True).stdout.strip()
    if not found:
        return {"run": run, "returncode": -1, "log_tail": (setup.stdout + setup.stderr)[-2000:], "dropped_msa_lines": []}
    cmd = ["run_openfold", "predict", f"--query-json={qjson}", f"--output-dir={out}", f"--inference-ckpt-path={found}",
           "--num-diffusion-samples=5", "--num-model-seeds=1", "--use-msa-server=False", "--use-templates=False"]
    manifest = {"run": run, "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "model": "OpenBind-0",
                "checkpoint": CKPT, "checkpoint_path": found, "openfold3_image": "openfoldconsortium/openfold3:0.5-conda", "hardware": f"modal {gpu}",
                "cmd": " ".join(cmd), "msa": "data/msa (shared; main + paired a3m)", "n_inputs": len(jobs),
                "compounds": [j["name"] for j in jobs],
                "inputs_sha256": hashlib.sha256(qjson.read_bytes()).hexdigest()}
    t = time.time()
    proc = subprocess.run(cmd, capture_output=True, text=True)
    manifest["wall_s"], manifest["returncode"] = round(time.time() - t, 1), proc.returncode
    (out / "run_manifest.json").write_text(json.dumps(manifest, indent=1))
    (out / "openfold.log").write_text(proc.stdout + "\n--- stderr ---\n" + proc.stderr)
    cache_vol.commit()
    out_vol.commit()
    log = proc.stdout + proc.stderr
    dropped = [l for l in log.splitlines() if "dropped" in l.lower() or "not in aln_order" in l]
    return {**{k: v for k, v in manifest.items() if k != "compounds"}, "dropped_msa_lines": dropped[:5],
            "log_tail": log[-2000:]}


@app.local_entrypoint()
def main(run: str, inputs: str, names: str = "", shards: int = 1) -> None:
    """inputs = a Protenix inputs dir (inputs.json + msa/<chain>/{pairing,non_pairing}.a3m), reused as is."""
    root = Path(inputs)
    pj = json.loads((root / "inputs.json").read_text())
    jobs = [{"name": j["name"], "seq": {"A": j["sequences"][0]["proteinChain"]["sequence"],
                                        "B": j["sequences"][1]["proteinChain"]["sequence"]},
             "smiles": j["sequences"][2]["ligand"]["ligand"]} for j in pj]
    if names:
        want = names.split(",")
        jobs = [j for j in jobs if j["name"] in want]
    msas = {}
    for c in ("A", "B"):
        msas[f"main_{c}/colabfold_main.a3m"] = (root / "msa" / c / "non_pairing.a3m").read_bytes()
        msas[f"paired_{c}/colabfold_paired.a3m"] = (root / "msa" / c / "pairing.a3m").read_bytes()
    print(f"{run}: {len(jobs)} jobs, gpu {GPU}, timeout {TIMEOUT_MIN} min, shards {shards}")
    args = [(f"{run}/shard_{k}", jobs[k::shards], msas) for k in range(shards)]
    for res in predict.starmap(args):
        print(json.dumps({k: v for k, v in res.items() if k != "log_tail"}, indent=1))
        print(res["log_tail"][-1200:])
