#!/usr/bin/env python
"""Public RCSB coordinate files of the NEW entries of library V2 (PREREG-libraryv2-2026-11-19.md). Read-only; nothing else is requested.

  nice -n 10 .venv/bin/python -I scripts/library_v2_fetch.py --search <search_zika_id90_nonpoly.json> --out data/library_v2

Requests: GET https://files.rcsb.org/download/<ID>.cif.gz, one per new id (= ids of the saved search minus the 140 dev PDB ids), with the generic
User-Agent `library-fetch/1.0` and no other header. No personal or project detail is sent. Checks before any request: every id is a 4-character PDB id;
the number of files is at most 80 (the run stops otherwise); the output directory (<out>/batch-01) must not exist; the SSD must be mounted when <out>
is a symlink to it. A file is kept only when it is a gzip stream that decompresses; the content is not parsed here (untrusted data; the converter reads
it with python -I). Manifest <out>/manifest.csv (entry, file, bytes, sha256, http status, UTC time) and <out>/fetch.log (one JSON line per file).
"""
import argparse
import csv
import datetime
import gzip
import hashlib
import json
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

UA = "library-fetch/1.0"
URL = "https://files.rcsb.org/download/{}.cif.gz"
ID_RE = re.compile(r"^[0-9][A-Z0-9]{3}$")
MAX_FILES = 80
ROOT = Path(__file__).resolve().parent.parent


def utc_now():
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def fetch_one(entry, dest, timeout=90, tries=3):
    last = None
    for _ in range(tries):
        try:
            req = urllib.request.Request(URL.format(entry), headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                status, body = r.status, r.read()
            if status != 200 or len(body) < 100 or body[:2] != b"\x1f\x8b":
                return dict(ok=False, status=status, bytes=len(body), why="not a gzip body")
            gzip.decompress(body)  # integrity only; nothing is parsed
            dest.write_bytes(body)
            return dict(ok=True, status=status, bytes=len(body), sha256=hashlib.sha256(body).hexdigest())
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            last = dict(ok=False, status=getattr(e, "code", 0), bytes=0, why=str(e)[:120])
            time.sleep(2)
    return last


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--search", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    ids = json.loads(Path(a.search).read_text())["ids"]
    with (ROOT / "data/devset/devset.csv").open() as f:
        dev = {r["pdb"].upper() for r in csv.DictReader(f)}
    new = sorted(set(ids) - dev)
    if not all(ID_RE.match(i) for i in new):
        sys.exit("bad id in list")
    if len(new) > MAX_FILES:
        sys.exit(f"{len(new)} new ids > {MAX_FILES}: stop")
    out = Path(a.out)
    if out.is_symlink() and not out.exists():
        sys.exit("SSD target missing: is the SSD mounted?")
    batch = out / "batch-01"
    if batch.exists():
        sys.exit("batch-01 exists: refusing to overwrite")
    batch.mkdir(parents=True)
    man = out / "manifest.csv"
    new_file = not man.exists()
    n_ok = 0
    with man.open("a", newline="") as mf, (out / "fetch.log").open("a") as lf:
        w = csv.writer(mf)
        if new_file:
            w.writerow(["entry", "file", "bytes", "sha256", "http_status", "utc"])
        for e in new:
            dest = batch / f"{e}.cif.gz"
            r = fetch_one(e, dest)
            t = utc_now()
            lf.write(json.dumps(dict(entry=e, utc=t, **r)) + "\n")
            if r["ok"]:
                n_ok += 1
                w.writerow([e, str(dest.relative_to(out)), r["bytes"], r["sha256"], r["status"], t])
            time.sleep(0.5)
        lf.write(json.dumps(dict(batch="batch-01", requested=len(new), kept=n_ok, utc=utc_now())) + "\n")
    print(f"requested {len(new)} kept {n_ok}")


if __name__ == "__main__":
    main()
