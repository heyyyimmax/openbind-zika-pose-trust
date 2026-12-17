# SPDX-License-Identifier: Apache-2.0
"""Tests of confidence_thirds.py on synthetic picks (no project files). Run: python tests/test_confidence_thirds.py"""
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import confidence_thirds as ct  # noqa: E402


class Thirds(unittest.TestCase):
    def test_even_split(self):
        t, e = ct.thirds_within([1, 1, 1, 2, 2, 2, 3, 3, 3])
        self.assertEqual(t.tolist(), [1, 1, 1, 2, 2, 2, 3, 3, 3])
        self.assertAlmostEqual(e[0], 5 / 3)
        self.assertAlmostEqual(e[1], 7 / 3)

    def test_value_on_an_edge_goes_lower(self):
        t, e = ct.thirds_within([1, 2, 2, 2, 2, 2, 2, 2, 3])
        self.assertEqual(e, (2.0, 2.0))
        self.assertEqual(t.tolist(), [1, 1, 1, 1, 1, 1, 1, 1, 3])

    def test_linear_quantiles(self):
        t, e = ct.thirds_within([0.0, 1.0, 2.0, 3.0])
        self.assertAlmostEqual(e[0], 1.0)
        self.assertAlmostEqual(e[1], 2.0)
        self.assertEqual(t.tolist(), [1, 1, 2, 3])

    def test_empty(self):
        t, _ = ct.thirds_within([])
        self.assertEqual(t.size, 0)

    def test_thirds_are_within_generator(self):
        a = [{"id": f"a{i}", "generator": "A", "band": "agree", "confidence": 0.90 + 0.01 * i} for i in range(6)]
        b = [{"id": f"b{i}", "generator": "B", "band": "agree", "confidence": 0.10 + 0.01 * i} for i in range(6)]
        banded, edges = ct.assign_thirds(a + b)
        thirds = {p["id"]: p["third"] for p in banded}
        self.assertEqual([thirds[f"a{i}"] for i in range(6)], [thirds[f"b{i}"] for i in range(6)])
        self.assertEqual(sorted(edges), ["A", "B"])


class Interval(unittest.TestCase):
    def test_clopper_pearson_known_values(self):
        lo, hi = ct.exact_interval(0, 10)
        self.assertEqual(lo, 0.0)
        self.assertAlmostEqual(hi, 1 - 0.025 ** (1 / 10), places=10)       # 0.30850
        lo, hi = ct.exact_interval(10, 10)
        self.assertAlmostEqual(lo, 0.025 ** (1 / 10), places=10)           # 0.69150
        self.assertEqual(hi, 1.0)
        lo, hi = ct.exact_interval(5, 10)
        self.assertAlmostEqual(lo, 0.187086, places=5)
        self.assertAlmostEqual(hi, 0.812914, places=5)

    def test_empty_cell(self):
        lo, hi = ct.exact_interval(0, 0)
        self.assertNotEqual(lo, lo)                                          # NaN


class Table(unittest.TestCase):
    def picks(self, labels=True):
        rows = []
        for i in range(9):
            for g, band in (("A", "agree"), ("B", "disagree")):
                right = "" if not labels else ("1" if (band == "agree" and i >= 3) else "0")
                rows.append({"id": f"{g}{i}", "generator": g, "band": band, "confidence": str(i), "right": right})
        rows.append({"id": "frag", "generator": "A", "band": "", "confidence": "9", "right": "1"})        # no band: not counted
        rows.append({"id": "np", "generator": "A", "band": "none", "confidence": "9", "right": "1"})      # no precedent
        return rows

    def test_labelled_counts(self):
        t = ct.build_table(self.picks())
        self.assertTrue(t["labelled"])
        self.assertEqual(t["n_picks"], 18)
        self.assertEqual(t["cells"]["1|agree"], {"n": 3, "by_generator": {"A": {"n": 3, "right": 0}, "B": {"n": 0, "right": 0}},
                                                 "right": 0, "interval": list(ct.exact_interval(0, 3))})
        self.assertEqual(t["cells"]["3|agree"]["right"], 3)
        self.assertEqual(t["cells"]["2|disagree"]["n"], 3)
        self.assertEqual(sum(c["n"] for c in t["cells"].values()), 18)

    def test_contradict_alias(self):
        rows = [{"id": "x", "generator": "A", "band": "CONTRADICT", "confidence": "1", "right": "0"}]
        t = ct.build_table(rows)
        self.assertEqual(t["n_picks"], 1)
        self.assertEqual(sum(c["n"] for k, c in t["cells"].items() if k.endswith("disagree")), 1)

    def test_sizes_only_without_all_labels(self):
        rows = self.picks()
        rows[0]["right"] = ""
        t = ct.build_table(rows)
        self.assertFalse(t["labelled"])
        self.assertNotIn("right", t["cells"]["1|agree"])
        self.assertIn("Cell sizes only", ct.format_table(t))

    def test_bad_label_raises(self):
        with self.assertRaises(ValueError):
            ct.parse_label("maybe")

    def test_cli(self):
        d = Path(tempfile.mkdtemp())
        rows = self.picks()
        (d / "picks.csv").write_text("id,generator,band,confidence,right\n" + "".join(
            f"{r['id']},{r['generator']},{r['band']},{r['confidence']},{r['right']}\n" for r in rows))
        out = d / "table.json"
        self.assertEqual(ct.main(["--picks", str(d / "picks.csv"), "--out", str(out)]), 0)
        self.assertEqual(json.loads(out.read_text())["n_picks"], 18)
        with self.assertRaises(FileExistsError):
            ct.main(["--picks", str(d / "picks.csv"), "--out", str(out)])

    def test_missing_confidence_is_an_error(self):
        for bad in ("nan", "", None, "inf"):
            rows = self.picks()
            rows[4]["confidence"] = bad
            with self.assertRaises(ValueError) as e:
                ct.build_table(rows)
            self.assertIn(rows[4]["id"], str(e.exception))

    def test_unbanded_pick_may_lack_confidence(self):
        rows = self.picks() + [{"id": "nb", "generator": "A", "band": "none", "confidence": "", "right": ""}]
        self.assertEqual(ct.build_table(rows)["n_picks"], 18)

    def test_float_labels(self):
        self.assertEqual(ct.parse_label("1.0"), 1)
        self.assertEqual(ct.parse_label("0.0"), 0)

    def test_empty_cell_is_strict_json(self):
        t = ct.build_table(self.picks())
        self.assertIsNone(t["cells"]["1|between"]["interval"])
        json.dumps(t, allow_nan=False)

    def test_level_must_be_a_fraction(self):
        with self.assertRaises(ValueError):
            ct.build_table(self.picks(), level=95)


if __name__ == "__main__":
    unittest.main()
