# SPDX-License-Identifier: Apache-2.0
"""Tests of precedent_check.py on synthetic structures (no downloads, no project files). Run: python tests/test_precedent_check.py."""
import math
import sys
import unittest
from pathlib import Path

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import precedent_check as pc  # noqa: E402

QUERY = "Cc1ccc(cc1)C(=O)Nc1ccccn1"          # 16 heavy atoms
RELATED = "Cc1ccc(cc1)C(=O)Nc1ccccc1F"       # shares the toluamide-aryl core
UNRELATED = "OCCOCCOCCO"                     # no ring, no shared core
RESIDUES = ["ALA", "GLY", "SER", "THR", "VAL", "LEU", "ILE", "PHE", "TYR", "ASN", "GLN", "ASP", "GLU", "LYS", "ARG",
            "HIS", "MET", "PRO", "TRP", "CYS", "ALA", "GLY", "SER", "THR"]


def atom_line(record, serial, name, resname, chain, resseq, xyz, element, altloc=" "):
    return (f"{record:<6}{serial:>5} {name:<4}{altloc}{resname:>3} {chain}{resseq:>4}    "
            f"{xyz[0]:8.3f}{xyz[1]:8.3f}{xyz[2]:8.3f}  1.00 20.00          {element:>2}\n")


def ligand_coords(smiles, seed=7):
    m = Chem.AddHs(Chem.MolFromSmiles(smiles))
    AllChem.EmbedMolecule(m, randomSeed=seed)
    m = Chem.RemoveHs(m)
    return m, m.GetConformer().GetPositions()


def protein_lines(chain, first_resseq, center):
    """24 residues with C-alpha atoms on a helix-like spiral around the ligand (5 to 9 A away) plus one CB each."""
    out, serial = [], 1
    for i, name in enumerate(RESIDUES):
        ang = i * 2.4
        ca = center + np.array([7 * math.cos(ang), 7 * math.sin(ang), -6 + 0.5 * i])
        out.append(atom_line("ATOM", serial, "CA", name, chain, first_resseq + i, ca, "C"))
        out.append(atom_line("ATOM", serial + 1, "CB", name, chain, first_resseq + i, ca + np.array([0.5, 0.8, 0.9]), "C"))
        serial += 2
    return out


def ligand_lines(mol, xyz, chain="C", resseq=1, altloc=" "):
    return [atom_line("HETATM", 900 + i, f"{a.GetSymbol()}{i + 1}", "LIG", chain, resseq, xyz[i], a.GetSymbol(), altloc)
            for i, a in enumerate(mol.GetAtoms())]


def complex_text(prot, lig):
    return "".join(prot + lig) + "END\n"


def rotation(deg):
    t = math.radians(deg)
    return np.array([[math.cos(t), -math.sin(t), 0], [math.sin(t), math.cos(t), 0], [0, 0, 1]])


class Readings(unittest.TestCase):
    def test_band_edges(self):
        self.assertEqual(pc.band(1.5), "agree")
        self.assertEqual(pc.band(1.5000001), "between")
        self.assertEqual(pc.band(2.0), "between")
        self.assertEqual(pc.band(2.0000001), "disagree")
        self.assertEqual(pc.band(float("nan")), "none")
        self.assertEqual(pc.band(None), "none")

    def test_tolerance_edges(self):
        self.assertEqual(pc.tolerance_reading(0.75), "inside")
        self.assertEqual(pc.tolerance_reading(0.7501), "borderline")
        self.assertEqual(pc.tolerance_reading(2.05), "borderline")
        self.assertEqual(pc.tolerance_reading(2.0501), "outside")

    def test_independence(self):
        self.assertEqual(pc.independence("2021-09-29", "2021-09-30"), "not independent")
        self.assertEqual(pc.independence("2021-09-30", "2021-09-30"), "independent by date")
        self.assertEqual(pc.independence("2025-04-23", "2021-09-30"), "independent by date")
        self.assertEqual(pc.independence(None, "2021-09-30"), "unknown")
        self.assertEqual(pc.independence("2025-04-23", None), "unknown")


class Geometry(unittest.TestCase):
    def test_kabsch_recovers_motion(self):
        rng = np.random.default_rng(0)
        p = rng.normal(size=(20, 3))
        r0, t0 = rotation(37.0), np.array([1.0, -2.0, 3.0])
        q = (p - t0) @ r0.T                      # so that q @ r0 + t0 == p
        r, t = pc.kabsch(p, q)
        self.assertTrue(np.allclose(q @ r + t, p, atol=1e-9))

    def test_alignment_equals_offset_with_truncated_termini(self):
        ref = {(n, ""): (RESIDUES[i], np.zeros(3)) for i, n in enumerate(range(20, 44))}
        pred = {(n, ""): (RESIDUES[i + 2], np.zeros(3)) for i, n in enumerate(range(1, 21))}   # missing two residues each end
        self.assertEqual(pc.align_residues(ref, pred), pc.offset_residues(ref, pred, 21))

    def test_alignment_with_an_internal_gap(self):
        seq = [RESIDUES[(7 * i + 3) % 20] for i in range(250)]          # a varied 250-residue chain
        pred = {(n + 1, ""): (seq[n], np.zeros(3)) for n in range(250)}
        for start, length in ((50, 3), (50, 5), (120, 8)):
            missing = set(range(start, start + length))
            ref = {(n + 10, ""): (seq[n], np.zeros(3)) for n in range(250) if n not in missing}   # crystal numbering +9
            self.assertEqual(pc.align_residues(ref, pred), pc.offset_residues(ref, pred, 9), (start, length))

    def test_alignment_skips_a_point_mutation(self):
        ref = {(n, ""): (RESIDUES[i], np.zeros(3)) for i, n in enumerate(range(10, 34))}
        pred = {(n, ""): (("TRP" if i == 5 else RESIDUES[i]), np.zeros(3)) for i, n in enumerate(range(1, 25))}
        pairs = pc.align_residues(ref, pred)
        self.assertNotIn((15, ""), pairs)
        self.assertEqual(len(pairs), 23)
        self.assertTrue(all(p[0] == r[0] - 9 for r, p in pairs.items()))

    def test_one_altloc_prefers_a_then_first_label(self):
        lines = [atom_line("HETATM", 1, "CA", "LIG", "C", 1, (0, 0, 0), "C", "C"),
                 atom_line("HETATM", 2, "CA", "LIG", "C", 1, (1, 0, 0), "C", "D"),
                 atom_line("HETATM", 3, "CB", "LIG", "C", 2, (0, 0, 0), "C", "B"),
                 atom_line("HETATM", 4, "CB", "LIG", "C", 2, (1, 0, 0), "C", "A"),
                 atom_line("HETATM", 5, "CG", "LIG", "C", 3, (0, 0, 0), "C", " ")]
        kept = pc._one_altloc(lines)
        self.assertEqual([l[16] for l in kept], ["C", "A", " "])


class EndToEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.qmol, cls.qxyz = ligand_coords(QUERY)
        cls.center = cls.qxyz.mean(0)
        # reference crystal: the related compound embedded with its shared core on the query's core coordinates
        from rdkit.Chem import rdFMCS
        from rdkit.Geometry import Point3D
        mcs = rdFMCS.FindMCS([Chem.MolFromSmiles(QUERY), Chem.MolFromSmiles(RELATED)], timeout=5,
                             ringMatchesRingOnly=True, completeRingsOnly=True)
        patt = Chem.MolFromSmarts(mcs.smartsString)
        rmh = Chem.AddHs(Chem.MolFromSmiles(RELATED))           # hydrogens are appended, heavy-atom indices unchanged
        qm, rm = cls.qmol.GetSubstructMatch(patt), rmh.GetSubstructMatch(patt)
        AllChem.EmbedMolecule(rmh, coordMap={ri: Point3D(*cls.qxyz[qi]) for qi, ri in zip(qm, rm)}, randomSeed=11)
        rmol = Chem.RemoveHs(rmh)
        rxyz = rmol.GetConformer().GetPositions()
        r, t = pc.kabsch(cls.qxyz[list(qm)], rxyz[list(rm)])
        rxyz = rxyz @ r + t
        rxyz[list(rm)] = cls.qxyz[list(qm)]                      # the shared core sits exactly on the query's core
        cls.ref_text = complex_text(protein_lines("B", 30, cls.center), ligand_lines(rmol, rxyz))
        umol, uxyz = ligand_coords(UNRELATED, seed=3)
        cls.ref2_text = complex_text(protein_lines("B", 30, cls.center), ligand_lines(umol, uxyz - uxyz.mean(0) + cls.center))
        cls.library = [pc.Reference(id="REF1", smiles=RELATED, structure=cls.ref_text, release_date="2024-05-08", group="g1"),
                       pc.Reference(id="REF2", smiles=UNRELATED, structure=cls.ref2_text, release_date="2024-05-08", group="g2")]

    def predicted(self, shift=(0.0, 0.0, 0.0), deg=50.0, move=np.array([5.0, -3.0, 2.0])):
        """The query in the reference pocket (own chain numbering 1..24), optionally shifted, then the whole complex moved."""
        rot = rotation(deg)
        prot = [l for l in protein_lines("B", 1, self.center)]
        lig = ligand_lines(self.qmol, self.qxyz + np.array(shift))

        def moved(l):
            xyz = np.array([float(l[30:38]), float(l[38:46]), float(l[46:54])]) @ rot.T + move
            return f"{l[:30]}{xyz[0]:8.3f}{xyz[1]:8.3f}{xyz[2]:8.3f}{l[54:]}"
        return complex_text([moved(l) for l in prot], [moved(l) for l in lig])

    def test_anchor_found_and_pose_agrees(self):
        res = pc.check_pose(self.predicted(), QUERY, self.library, generator="gen-x", training_cutoffs={"gen-x": "2025-01-01"})
        self.assertEqual(res["anchor"], "REF1")
        self.assertEqual(res["pocket_residues"], 24)
        self.assertLess(res["core_rmsd_A"], 0.01)
        self.assertEqual(res["band"], "agree")
        self.assertEqual(res["tolerance"], "inside")
        self.assertEqual(res["independence"], "not independent")

    def test_shifted_pose_disagrees(self):
        res = pc.check_pose(self.predicted(shift=(3.0, 0.0, 0.0)), QUERY, self.library)
        self.assertAlmostEqual(res["core_rmsd_A"], 3.0, delta=0.01)
        self.assertEqual(res["band"], "disagree")
        self.assertEqual(res["independence"], "unknown")

    def test_offset_mode_matches_alignment(self):
        a = pc.check_pose(self.predicted(), QUERY, self.library)
        b = pc.check_pose(self.predicted(), QUERY, self.library, residue_offset=29)
        self.assertAlmostEqual(a["core_rmsd_A"], b["core_rmsd_A"], places=10)

    def test_no_precedent(self):
        res = pc.check_pose(self.predicted(), QUERY, [self.library[1]])
        self.assertIsNone(res["anchor"])
        self.assertEqual(res["band"], "none")
        self.assertIn("no precedent", res["note"])

    def test_exclude_group_and_date(self):
        self.assertIsNone(pc.find_anchor(QUERY, self.library, exclude_group="g1"))
        self.assertIsNone(pc.find_anchor(QUERY, self.library, released_before="2024-05-08"))
        self.assertEqual(pc.find_anchor(QUERY, self.library, released_before="2024-05-09").reference.id, "REF1")

    def test_too_few_pocket_residues(self):
        res = pc.check_pose(self.predicted(), QUERY, self.library, min_pocket_residues=30)
        self.assertIsNone(res["core_rmsd_A"])
        self.assertIn("pocket superposition", res["note"])

    def test_cli_refuses_to_overwrite(self):
        import tempfile
        d = Path(tempfile.mkdtemp())
        (d / "ref.pdb").write_text(self.ref_text)
        (d / "pred.pdb").write_text(self.predicted())
        (d / "lib.csv").write_text(f"id,smiles,structure,release_date,group\nREF1,{RELATED},ref.pdb,2024-05-08,g1\n")
        (d / "poses.csv").write_text("id,smiles,structure,generator,exclude_group,date\n"
                                     f"P1,{QUERY},pred.pdb,gen-x,,\n"
                                     f"P2,{QUERY},pred.pdb,gen-x,g1,\n"           # its only reference is excluded by group
                                     f"P3,{QUERY},pred.pdb,gen-x,,2024-01-01\n")  # ... or released too late
        (d / "cut.csv").write_text("generator,training_cutoff\ngen-x,2023-06-01\n")
        out = d / "out.csv"
        self.assertEqual(pc.main(["--library", str(d / "lib.csv"), "--poses", str(d / "poses.csv"), "--cutoffs", str(d / "cut.csv"),
                                  "--out", str(out)]), 0)
        import csv as _csv
        rows = {r["id"]: r for r in _csv.DictReader(out.open())}
        self.assertEqual(rows["P1"]["anchor"], "REF1")
        self.assertEqual(rows["P1"]["independence"], "independent by date")
        for pid in ("P2", "P3"):
            self.assertEqual(rows[pid]["anchor"], "")
            self.assertEqual(rows[pid]["band"], "none")
            self.assertIn("no usable reference", rows[pid]["note"])
        with self.assertRaises(FileExistsError):
            pc.run(d / "lib.csv", d / "poses.csv", out)

    def test_cli_note_counts_timed_out_searches_without_an_anchor(self):
        import csv as _csv
        import tempfile
        from unittest import mock
        d = Path(tempfile.mkdtemp())
        (d / "ref.pdb").write_text(self.ref_text)
        (d / "lib.csv").write_text(f"id,smiles,structure,release_date,group\nREF1,{RELATED},ref.pdb,2024-05-08,g1\n")
        (d / "poses.csv").write_text(f"id,smiles,structure\nP1,{QUERY},pred.pdb\n")

        def no_anchor(smiles, library, **kw):
            kw["stats"].update(considered=1, filtered=0, unusable=0, mcs_timeouts=2)
            return None

        out = d / "out.csv"
        with mock.patch.object(pc, "find_anchor", no_anchor):
            pc.main(["--library", str(d / "lib.csv"), "--poses", str(d / "poses.csv"), "--out", str(out)])
        row = next(_csv.DictReader(out.open()))
        self.assertEqual(row["note"], "no precedent: no usable reference shares a large enough core; 2 core searches timed out")

    def test_unreadable_reference_is_reported(self):
        bad = pc.Reference(id="BAD", smiles=UNRELATED, structure=self.ref_text)      # SMILES does not match its ligand
        res = pc.check_pose(self.predicted(), QUERY, [bad])
        self.assertIn("no usable reference (1 unreadable", res["note"])
        self.assertEqual(pc.unusable_references([bad]), [("BAD", "ligand graph does not match the SMILES")])

    def test_reference_in_chain_a_found_without_chain(self):
        text_a = "".join(l[:21] + "A" + l[22:] if l.startswith("ATOM") else l for l in self.ref_text.splitlines(True))
        lib = [pc.Reference(id="REFA", smiles=RELATED, structure=text_a)]
        res = pc.check_pose(self.predicted(), QUERY, lib)
        self.assertEqual(res["anchor"], "REFA")
        self.assertLess(res["core_rmsd_A"], 0.01)
        lib_b = [pc.Reference(id="REFA", smiles=RELATED, structure=text_a, chain="B")]        # wrong chain given
        self.assertEqual(pc.unusable_references(lib_b), [("REFA", "no protein atoms in chain B")])

    def test_prediction_chain_found_without_chain(self):
        text = "".join(l[:21] + "Q" + l[22:] if l.startswith("ATOM") else l for l in self.predicted().splitlines(True))
        res = pc.check_pose(text, QUERY, self.library)
        self.assertEqual(res["pocket_chain"], "Q")
        self.assertLess(res["core_rmsd_A"], 0.01)

    def test_selenomethionine_hetatm_kept(self):
        text = "".join("HETATM" + l[6:17] + "MSE" + l[20:] if l.startswith("ATOM") and l[17:20] == "MET" else l
                       for l in self.ref_text.splitlines(True))
        lib = [pc.Reference(id="R", smiles=RELATED, structure=text)]
        res = pc.check_pose(self.predicted(), QUERY, lib)
        self.assertEqual(res["pocket_residues"], 24)

    def test_dates_are_validated(self):
        with self.assertRaises(ValueError):
            pc.independence("2023-6-1", "2023-06-15")
        with self.assertRaises(ValueError):
            pc.find_anchor(QUERY, self.library, released_before="01/07/2023")
        with self.assertRaises(ValueError):
            pc.Reference(id="x", smiles=QUERY, structure="", release_date="2025/04/23")

    def test_cli_writes_error_rows_and_continues(self):
        import csv as _csv
        import tempfile
        d = Path(tempfile.mkdtemp())
        (d / "ref.pdb").write_text(self.ref_text)
        (d / "pred.pdb").write_text(self.predicted())
        lines = self.predicted().splitlines(True)                 # break the ligand: move one atom 3 A
        k = next(i for i, l in enumerate(lines) if l.startswith("HETATM"))
        x = float(lines[k][30:38]) + 3.0
        lines[k] = f"{lines[k][:30]}{x:8.3f}{lines[k][38:]}"
        (d / "broken.pdb").write_text("".join(lines))
        (d / "lib.csv").write_text(f"id,smiles,structure\nREF1,{RELATED},ref.pdb\n")
        (d / "poses.csv").write_text(f"id,smiles,structure\nP1,{QUERY},pred.pdb\nP2,{QUERY},broken.pdb\n"
                                     f"P3,{QUERY},missing.pdb\nP4,{QUERY},pred.pdb\n")
        out = d / "out.csv"
        self.assertEqual(pc.main(["--library", str(d / "lib.csv"), "--poses", str(d / "poses.csv"), "--out", str(out)]), 0)
        rows = {r["id"]: r for r in _csv.DictReader(out.open())}
        self.assertEqual(rows["P1"]["band"], "agree")
        self.assertEqual(rows["P4"]["band"], "agree")
        self.assertTrue(rows["P2"]["note"].startswith("error:"))
        self.assertTrue(rows["P3"]["note"].startswith("error:"))


if __name__ == "__main__":
    unittest.main()
