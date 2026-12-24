"""Regression cases for standalone paired run auditing and plotting."""
from contextlib import redirect_stdout, redirect_stderr
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET

os.environ["MPLBACKEND"] = "Agg"
sys.dont_write_bytecode = True
skill_taste = Path(__file__).resolve().parents[1] / ".agents/skills/researcher-taste"
sys.path.insert(0, str(skill_taste / "scripts"))
import paired_runs

fixture = Path(__file__).parent / "fixtures/runs.csv"


class AuditTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def audit(self, source=fixture, *options, expected=0, name="report", direction="higher"):
        dest = self.root / name
        cmd = [str(source), "--baseline", "Base", "--method", "Ours", "--metric", "acc",
               "--split", "test", "--step", "100", "--direction", direction,
               "--outdir", str(dest), *options]
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()) as stderr:
            if expected:
                with self.assertRaises(SystemExit) as caught:
                    paired_runs.main(cmd)
                self.assertEqual(caught.exception.code, expected)
                self.assertTrue(stderr.getvalue())
            else:
                paired_runs.main(cmd)
        if dest.exists():
            return json.loads((dest / "summary.json").read_text(encoding="utf-8"))

    def csv(self, rows):
        path = self.root / "input.csv"
        path.write_text("model,seed,step,split,acc,unit,status,dataset\n" + rows, encoding="utf-8")
        return path

    def test_mixed_units_failures_and_plot(self):
        data = self.audit(fixture, "--plot")
        self.assertFalse(data["provisional"])
        self.assertEqual(data["sha256"], hashlib.sha256(fixture.read_bytes()).hexdigest())
        self.assertEqual(data["row_counts"], dict(included=6, duplicate=1, failed=1,
                                                  unpaired=2, filtered=2))
        g, = data["groups"]
        self.assertEqual((g["n"], g["delta_unit"], g["improved"]), (3, "pp", 2))
        self.assertAlmostEqual(g["mean_delta"], 2 / 3)
        self.assertAlmostEqual(g["sample_sd_delta"], (7 / 3) ** .5)
        out = self.root / "report"
        with (out / "pairs.csv").open(encoding="utf-8") as f:
            pairs = list(csv.DictReader(f))
        self.assertEqual([float(p["delta"]) for p in pairs], [2, -1, 1])
        self.assertEqual([p["method_line"] for p in pairs], ["7", "10", "11"])
        with (out / "audit.csv").open(encoding="utf-8") as f:
            audit = list(csv.DictReader(f))
        self.assertEqual([(r["model"], r["seed"], r["step"], r["split"])
                          for r in audit if r["outcome"] == "failed"], [("Ours", "4", "100", "test")])
        for suffix in ("svg", "png", "pdf"):
            self.assertTrue((out / f"paired_01.{suffix}").stat().st_size)
        svg_text = (out / "paired_01.svg").read_text(encoding="utf-8")
        self.assertIn("+0.667 pp", svg_text)
        # Ensure SVG keeps selectable <text> nodes with explicit font sizes (svg.fonttype = none)
        root_el = ET.fromstring(svg_text)
        texts = [el for el in root_el.iter() if el.tag.endswith("}text") or el.tag == "text"]
        self.assertTrue(texts)
        self.assertTrue(any("font-size" in el.attrib or "font-size" in el.attrib.get("style", "") for el in texts))

    def test_conflicts_block_plots_and_overwrite(self):
        path = self.csv("Base,1,100,test,1,%,ok,A\nOurs,1,100,test,2,%,ok,A\n"
                        "Base,2,100,test,4,%,ok,A\nOurs,2,100,test,9,%,ok,A\n"
                        "Ours,2,100,test,1,%,ok,A\n")
        data = self.audit(path, "--plot", expected=2)
        self.assertTrue(data["provisional"])
        self.assertEqual(data["row_counts"], dict(included=2, conflict=2, unpaired=1))
        self.assertFalse(list((self.root / "report").glob("*.svg")))
        self.assertEqual(self.audit(expected=2), data)

    def test_filter_without_pairs(self):
        path = self.csv("Base,1,90,test,1,%,ok,A\n")
        data = self.audit(path, expected=2)
        self.assertEqual(data["groups"], [])
        self.assertTrue(data["provisional"])

    def test_no_pooling_across_datasets(self):
        path = self.csv("Base,1,100,test,29,%,ok,A\nOurs,1,100,test,0.29,fraction,ok,A\n"
                        "Base,1,100,test,4,%,ok,B\nOurs,1,100,test,9,%,ok,B\n")
        self.assertIsNone(self.audit(path, expected=2))
        g1, g2 = self.audit(path, "--group-by", "dataset")["groups"]
        self.assertEqual((g1["tied"], g2["mean_delta"]), (1, 5))

    def test_reject_invalid_units_values_and_keys(self):
        for value in ("NaN,%", "inf,%", "101,%", "1.1,fraction", "5,ms", "4,"):
            with self.subTest(value=value):
                path = self.csv(f"Base,1,100,test,40,%,ok,A\nOurs,1,100,test,{value},ok,A\n")
                self.assertIsNone(self.audit(path, expected=2))
        self.assertIsNone(self.audit(fixture, "--pair-by", "acc", expected=2))

    def test_jsonl_lower_is_better(self):
        path = self.root / "input.jsonl"
        rows = [dict(model=m, seed=8, step=100, split="test", acc=a, status="ok")
                for m, a in [("Ours", 80), ("Base", 95)]]
        path.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
        g, = self.audit(path, "--unit", "ms", direction="lower")["groups"]
        self.assertEqual((g["mean_delta"], g["delta_unit"], g["improved"]), (-15, "ms", 1))
        self.assertIsNone(g["sample_sd_delta"])

    def test_jsonl_repeated_field(self):
        path = self.root / "input.jsonl"
        path.write_text('{"model":"Base","model":"Base","acc":1}\n', encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Line 1: Repeated JSON field"):
            list(paired_runs.records(path))

    def test_reproducible_paired_bootstrap(self):
        def bounds(name):
            data = self.audit(fixture, "--bootstrap", "1000", "--rng-seed", "5", name=name)
            return data["groups"][0]["paired_mean_percentile_95"]
        low, high = bounds("a")
        self.assertEqual([low, high], bounds("b"))
        self.assertTrue(-1 <= low < high <= 2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
