"""Assemble the final submission zip from its 400 member files with the unchanged zip writer.

The zip bytes are fixed by two things only: the names and bytes of the 400 member files, and the writer `write_zip` in
zip_assemble.py (members sorted by name, DEFLATE level 9, fixed 1980-01-01 timestamps, fixed file mode, exclusive create).
This script adds no byte-level logic of its own. It collects the 400 members, checks that the writer file is the pinned one
(SHA-256 below), calls `write_zip` and prints the SHA-256 of the zip it wrote. It never overwrites a zip.

Give the members in one of three ways (exactly one):
  --members-dir DIR      DIR holds exactly 400 files named <ID>.pdb
  --base-zip ZIP         take the members of ZIP (the earlier 400-member zip) and replace some of them from a lane table:
        --lane-spec CSV  columns Molecule_Name, member_path, member_sha256, x_member_sha256; member_path is read relative to
                         --root (default: the current directory); each replacement is checked against both SHA-256 columns
  --control ZIP          rebuild ZIP from its own members and require the identical bytes (checks the writer on this machine)

Examples:
  python assemble_final_zip.py --members-dir members/ --out final.zip --expect-sha256 <64 hex>
  python assemble_final_zip.py --base-zip earlier.zip --lane-spec lane_spec.csv --root . --out final.zip
  python assemble_final_zip.py --control earlier.zip --out control.zip

--writer PATH names the zip_assemble.py to use (default: the file next to this script). Needs numpy and pandas, which
zip_assemble.py imports. Error messages give row numbers, never member names.
"""
import argparse
import csv
import hashlib
import importlib.util
import io
import sys
import zipfile
from pathlib import Path

WRITER_SHA256 = "71a12e2c19c176c6eef1bbaf8914d392125f1c3cf497e2a69b74c456c101db86"
N_MEMBERS = 400


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def load_writer(path: Path):
    data = path.read_bytes()
    if sha(data) != WRITER_SHA256:
        sys.exit(f"{path.name} is not the pinned writer (SHA-256 differs from {WRITER_SHA256[:12]}...); refusing to use it")
    spec = importlib.util.spec_from_file_location("zip_assemble", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.write_zip


def members_from_dir(d: Path) -> dict:
    files = sorted(p for p in d.iterdir() if p.is_file())
    if any(p.suffix != ".pdb" for p in files) or any(p.is_dir() for p in d.iterdir()):
        sys.exit("the members directory must hold only .pdb files")
    return {p.name: p.read_bytes() for p in files}


def members_from_zip(z: Path) -> dict:
    with zipfile.ZipFile(io.BytesIO(z.read_bytes())) as zf:
        return {n: zf.read(n) for n in zf.namelist()}


def apply_lane_spec(members: dict, spec: Path, root: Path) -> int:
    with spec.open(newline="") as f:
        rows = list(csv.DictReader(f))
    for i, r in enumerate(rows, start=1):
        name = r["Molecule_Name"] + ".pdb"
        if name not in members or sha(members[name]) != r["x_member_sha256"]:
            sys.exit(f"lane row {i}: the base zip member is missing or differs from x_member_sha256")
        new = (root / r["member_path"]).read_bytes()
        if sha(new) != r["member_sha256"]:
            sys.exit(f"lane row {i}: the replacement file differs from member_sha256")
        members[name] = new
    return len(rows)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--members-dir", type=Path)
    g.add_argument("--base-zip", type=Path)
    g.add_argument("--control", type=Path)
    ap.add_argument("--lane-spec", type=Path)
    ap.add_argument("--root", type=Path, default=Path("."))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--expect-sha256")
    ap.add_argument("--writer", type=Path, default=Path(__file__).resolve().with_name("zip_assemble.py"))
    a = ap.parse_args()
    if (a.lane_spec is None) != (a.base_zip is None):
        sys.exit("--lane-spec goes with --base-zip, and only with it")
    write_zip = load_writer(a.writer)
    if a.members_dir:
        members = members_from_dir(a.members_dir)
    elif a.base_zip:
        members = members_from_zip(a.base_zip)
        print(f"replaced {apply_lane_spec(members, a.lane_spec, a.root)} members from the lane table")
    else:
        members = members_from_zip(a.control)
    if len(members) != N_MEMBERS or any("/" in n or not n.endswith(".pdb") for n in members):
        sys.exit(f"expected exactly {N_MEMBERS} members named <ID>.pdb, got {len(members)}")
    write_zip(members, a.out)                      # asserts that a.out does not exist: nothing is overwritten
    got = sha(a.out.read_bytes())
    print(f"members: {len(members)}  zip SHA-256: {got}")
    want = sha(a.control.read_bytes()) if a.control else a.expect_sha256
    if want:
        print(f"expected SHA-256: {want}  equal: {got == want}")
        return 0 if got == want else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
