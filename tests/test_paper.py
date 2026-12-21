"""Verify manuscript builds, paired evidence and print layout. All inputs are synthetic."""
from contextlib import redirect_stdout, redirect_stderr
import csv
import io
import os
from pathlib import Path
import re
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET

os.environ["MPLBACKEND"] = "Agg"
sys.dont_write_bytecode = True
scripts = Path(__file__).resolve().parents[1] / ".agents/skills/researcher-taste/scripts"
sys.path.insert(0, str(scripts))

import matplotlib.pyplot as plt
import numpy as np

from check_svg import measure
from paper_canvas import PaperCanvas
import fusion_example
import paper_example as example


class PaperTests(unittest.TestCase):
    def tearDown(self):
        plt.close("all")

    def test_arrow_ports_and_routes(self):
        c = PaperCanvas(234, 80)
        a = c.block(4, 6, 70, 25, "Image")
        b = c.block(136, 19, 88, 42, "Mix")
        self.assertEqual(a.e, (74, 18.5))
        edge = c.arrow(a.e, (102, 18.5), (102, 29.5), b.port("w", .25))
        c.check()
        bounds = edge.get_path().get_extents()  # Ignore the unused CLOSEPOLY vertex.
        self.assertTrue(np.isfinite(bounds.extents).all())
        self.assertGreaterEqual(bounds.x0, a.e[0])
        self.assertLessEqual(bounds.x1, b.west[0])
        with self.assertRaises(ValueError):
            c.arrow(a.e, a.e)
        with self.assertRaises(ValueError):
            c.arrow(a.e, (240, 1))

    def test_clipping_and_collisions(self):
        for fault in ("overlap", "off page", "too long"):
            c = PaperCanvas(234, 96)
            c.label(60, 30, "Reference")
            if fault == "overlap":
                c.label(61, 31, "Conflict")
            elif fault == "off page":
                c.label(1, 24, "Off the page")
            else:
                c.label(140, 50, "Cannot fit", limit=8)
            with self.subTest(fault=fault), self.assertRaises(ValueError):
                c.check()

    def test_matrix_scale_and_orientation(self):
        c = PaperCanvas(234, 100)
        with self.assertRaises(ValueError):
            c.matrix(24, 4, 45, 50, [[1.1]], "Blues", 0, 1)
        c.matrix(24, 4, 45, 50, [[1], [0]], "Blues", 0, 1)
        top, bottom = c.ax.patches
        self.assertLess(top.get_y(), bottom.get_y())
        self.assertLess(top.get_facecolor()[0], bottom.get_facecolor()[0])
        image = c.image(100, 8, 75, 75, np.zeros((10, 20, 3)))
        self.assertEqual(image.w / image.h, 2)

    def test_toy_attention(self):
        attention = fusion_example.attention()
        self.assertEqual(attention.shape, (6, 4))
        np.testing.assert_allclose(attention.sum(axis=1), 1)
        self.assertTrue((attention >= 0).all())

    def test_reported_effect_can_reverse(self):
        rows = example.sweep()
        self.assertEqual(len(rows), 640)
        def effect(k):
            return np.mean([r["centered"] - r["raw"] for r in rows
                            if r["sweep"] == "coverage" and r["changed"] == k])
        self.assertGreater(effect(4), 0)
        self.assertLess(effect(44), 0)
        draw = example.sample()
        np.testing.assert_array_equal(draw["pred"][1], draw["target"])
        np.testing.assert_allclose(draw["scores"][1],
                                   abs(draw["delta"] - np.median(draw["delta"])))
        self.assertEqual(draw["fp"].tolist(), [50, 0])

    def test_plots_follow_input_records(self):
        rows = example.sweep()
        for row in rows:
            if row["changed"] == 44:
                row["centered"] = .375
        c = example.experiments(rows)
        axis = c.fig.axes[2]
        series = dict(axis.lines[1].get_xydata())
        self.assertAlmostEqual(series[44], .375)

    def test_embedded_figures_and_output_sizes(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            out = Path(tmp)
            example.main(["--outdir", tmp])
            fusion_example.build_fusion().save(out / "fusion")
            md = (out / "paper.md").read_text(encoding="utf-8")
            tex = (out / "paper.tex").read_text(encoding="utf-8")
            figures = ["motivation", "model", "experiments"]
            self.assertEqual(re.findall(r"!\[.*?\]\((.+?)\.png\)", md), figures)
            self.assertEqual(re.findall(r"\\ref\{fig:(\w+)\}", tex), figures)
            self.assertEqual(re.findall(r"\\label\{fig:(\w+)\}", tex), figures)
            with (out / "synthetic.csv").open(encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            for k in ("4", "44"):
                subset = [r for r in rows if r["sweep"] == "coverage" and r["changed"] == k]
                for key in ("raw", "centered"):
                    mean = np.mean([float(r[key]) for r in subset])
                    self.assertIn(f"{mean:.3f}", md)
                    self.assertIn(f"{mean:.3f}", tex)
            for name in figures + ["fusion"]:
                svg = out / (name + ".svg")
                size, _ = measure(svg, 6.875)
                self.assertGreaterEqual(min(size)[0], 6.5)
                self.assertAlmostEqual(float(ET.parse(svg).getroot().get("viewBox").split()[2]), 495)
                self.assertTrue(svg.with_suffix(".pdf").read_bytes().startswith(b"%PDF-"))
                self.assertTrue(svg.with_suffix(".png").read_bytes().startswith(b"\x89PNG"))
                if name in figures:
                    self.assertIn("{" + name + ".pdf}", tex)
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                example.main(["--outdir", tmp])
