"""Run Boltz-2 2.2.1 on a Modal GPU with the same settings as the local runs, so a run can move to Modal unchanged.

Inputs are the YAMLs from scripts/make_boltz_inputs.py. Their absolute local MSA paths are rewritten to the
container's copy of data/msa. Weights download once into the Modal Volume "boltz-cache" on a CPU-only
container, so GPU time isn't spent downloading. Outputs land in the Volume "openbind-outputs" under
<run>/ (or <run>/shard_<k>/ with --shards), each with a run_manifest.json that records the hardware
(different hardware gives different samples), the shard's compound list and an inputs hash.
Boltz seeds once per process, so a compound's samples depend on which compounds share its process; the
manifest records shard membership so a run can be reproduced exactly.

Usage (from openbind-zika/):
  .venv/bin/modal run scripts/modal_boltz.py --run pilot10_potentials_modal --inputs predictions/pilot10_potentials/inputs
  .venv/bin/modal volume get openbind-outputs pilot10_potentials_modal predictions/
GPU and hard timeout come from the environment when the app is launched (defaults L40S, 30 min), e.g.
  OPENBIND_GPU=A100-80GB OPENBIND_TIMEOUT_MIN=300 .venv/bin/modal run scripts/modal_boltz.py ...
--plain drops --use_potentials; --seed N sets the Boltz seed (default 42, the organisers' value). --shards 4 splits the inputs over 4 GPUs in parallel (~1/4 wall time).
--step-scale X passes --step_scale X (only when X != 1.5, the Boltz-2 default, so older commands are unchanged); --no-kernels passes
--no_kernels (the local runs' setting). Both are recorded in run_manifest.json.
"""
import hashlib
import json
import os
import time
from pathlib import Path

import modal

BOLTZ_VERSION = "2.2.1"
CACHE, OUT, INP = "/cache", "/outputs", "/tmp/in"
GPU = os.environ.get("OPENBIND_GPU", "L40S")  # read when the app is launched locally
TIMEOUT_MIN = int(os.environ.get("OPENBIND_TIMEOUT_MIN", "30"))

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(f"boltz[cuda]=={BOLTZ_VERSION}")
    .env({"BOLTZ_CACHE": CACHE})
)
app = modal.App("openbind-boltz", image=image)
cache_vol = modal.Volume.from_name("boltz-cache", create_if_missing=True)
out_vol = modal.Volume.from_name("openbind-outputs", create_if_missing=True)


@app.function(volumes={CACHE: cache_vol}, cpu=2, memory=4096, timeout=1800)
def download_weights() -> list[str]:
    from boltz.main import download_boltz2

    download_boltz2(Path(CACHE))
    cache_vol.commit()
    return sorted(p.name for p in Path(CACHE).iterdir())


@app.function(volumes={CACHE: cache_vol, OUT: out_vol}, gpu=GPU, cpu=4, memory=32768,
              timeout=TIMEOUT_MIN * 60, retries=1)  # one retry covers a preempted container
def predict(run: str, yamls: dict[str, str], msas: dict[str, bytes], flags: list[str]) -> dict:
    import subprocess

    inp, msa_dir, out = Path(INP), Path(INP) / "msa", Path(OUT) / run
    msa_dir.mkdir(parents=True, exist_ok=True)
    for name, data in msas.items():
        (msa_dir / name).write_bytes(data)
    (inp / "yaml").mkdir(exist_ok=True)
    for name, text in yamls.items():
        (inp / "yaml" / name).write_text(text)
    out.mkdir(parents=True, exist_ok=True)

    gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
                         capture_output=True, text=True).stdout.strip()
    manifest = {"run": run, "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "model": "boltz2",
                "boltz_version": BOLTZ_VERSION, "flags": " ".join(flags), "step_scale": float(flags[flags.index("--step_scale") + 1]) if "--step_scale" in flags else 1.5, "conditioning": "none",
                "msa": "data/msa (shared)", "n_inputs": len(yamls), "hardware": f"modal {gpu}", "kernels": "none (--no_kernels)" if "--no_kernels" in flags else "cuequivariance",
                "compounds": sorted(n.removesuffix(".yaml") for n in yamls),
                "inputs_sha256": hashlib.sha256("".join(yamls[n] for n in sorted(yamls)).encode()).hexdigest()}
    start = time.time()
    proc = subprocess.run(["boltz", "predict", str(inp / "yaml"), "--out_dir", str(out), *flags],
                          capture_output=True, text=True)
    manifest["wall_s"] = round(time.time() - start, 1)
    manifest["returncode"] = proc.returncode
    (out / "run_manifest.json").write_text(json.dumps(manifest, indent=1))
    (out / "boltz.log").write_text(proc.stdout + "\n--- stderr ---\n" + proc.stderr)
    out_vol.commit()
    return {**manifest, "log_tail": (proc.stdout + proc.stderr)[-1500:]}


@app.local_entrypoint()
def main(run: str, inputs: str, plain: bool = False, shards: int = 1, seed: int = 42, step_scale: float = 1.5,
         no_kernels: bool = False) -> None:
    root = Path.cwd()
    msa_src = root / "data/msa"
    yamls = {}
    for y in sorted(Path(inputs).glob("*.yaml")):
        text = y.read_text()
        for m in msa_src.glob("*.csv"):
            text = text.replace(str(m.resolve()), f"{INP}/msa/{m.name}")
        assert str(root) not in text, f"unrewritten local path in {y.name}"
        yamls[y.name] = text
    msas = {m.name: m.read_bytes() for m in msa_src.glob("*.csv")}
    flags = ([] if plain else ["--use_potentials"]) + [
        "--accelerator", "gpu", "--diffusion_samples", "5", "--seed", str(seed), "--output_format", "pdb"]
    flags += ([] if step_scale == 1.5 else ["--step_scale", str(step_scale)]) + (["--no_kernels"] if no_kernels else [])
    print(f"{run}: {len(yamls)} inputs, {shards} shard(s), gpu {GPU}, timeout {TIMEOUT_MIN} min, flags {' '.join(flags)}")
    print("weights:", download_weights.remote())
    names = sorted(yamls)
    parts = [{n: yamls[n] for n in names[k::shards]} for k in range(shards)]
    runs = [run] if shards == 1 else [f"{run}/shard_{k}" for k in range(shards)]
    for res in predict.starmap([(r, part, msas, flags) for r, part in zip(runs, parts)]):
        print(json.dumps({k: v for k, v in res.items() if k not in ("log_tail", "compounds")}, indent=1))
        print(res["log_tail"][-600:])
