"""Check diagram topology, illustrated computations and final-size rendering."""
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest

os.environ["MPLBACKEND"] = "Agg"
sys.dont_write_bytecode = True
scripts = Path(__file__).resolve().parents[1] / ".agents/skills/researcher-taste/scripts"
sys.path.insert(0, str(scripts))

import matplotlib.pyplot as plt
import numpy as np

from architecture import Architecture, Box, SKY
from check_svg import measure
import layered_grounding as tower
import temporal_pyramid as pyramid


class ArchitectureTests(unittest.TestCase):
    def tearDown(self):
        plt.close("all")

    def lane(self):
        c = Architecture(234, 90)
        c.layer("a", 8, 35, 41, 20, "Input", SKY)
        c.layer("b", 185, 35, 41, 20, "Output", SKY)
        return c

    def test_overlap_and_identity(self):
        c = self.lane()
        with self.assertRaisesRegex(ValueError, "duplicate"):
            c.register("a", Box(100, 50, 10, 10))
        c.register("intruder", Box(36, 25, 20, 20))
        with self.assertRaisesRegex(ValueError, "Nodes overlap"):
            c.check()

    def test_detect_crossings_for_curves_and_straight_lines(self):
        c = self.lane()
        c.register("middle", Box(106, 34, 30, 22))
        c.link("a", "b", curve=True)
        with self.assertRaisesRegex(ValueError, "crosses middle"):
            c.check()
        c = self.lane()
        c.label(117, 45, "Unrelated caption")
        c.link("a", "b")
        with self.assertRaisesRegex(ValueError, "crosses label"):
            c.check()

    def test_merge_operands_and_shapes(self):
        c = Architecture(234, 100)
        c.register("a", Box(10, 50, 30, 20), shape=("T", 32))
        c.register("b", Box(107, 10, 20, 15), shape=("T", 64))
        c.merge("product", 117, 60, "⊙", shape=("T", 32))
        c.link("a", "product")
        with self.assertRaisesRegex(ValueError, "Missing operands"):
            c.check()
        c.link("b", "product", "sn")
        with self.assertRaisesRegex(ValueError, "Incompatible shapes"):
            c.check()

    def test_feedback_and_required_direction(self):
        c = self.lane()
        c.link("a", "b")
        c.link("b", "a", "ss", kind="feedback", stop_gradient=True,
               via=((205.5, 74), (28.5, 74)))
        c.require(("a", "b"), ("b", "a", "feedback"))
        c.check()
        with self.assertRaisesRegex(ValueError, "Missing required"):
            c.require(("a", "b", "feedback"))
        with self.assertRaisesRegex(ValueError, "face away"):
            c.link("b", "a", curve=True)

    def test_typeset_subscripts_and_actual_width_before_writing(self):
        with tempfile.TemporaryDirectory() as tmp:
            stem = Path(tmp) / "too_small"
            c = self.lane()
            with self.assertRaisesRegex(ValueError, "Typeset text"):
                c.save(stem, placed_width=1.5)
            c.label(117, 45, "$x_1$", 8)
            with self.assertRaisesRegex(ValueError, "subscripts"):
                c.save(stem)
            self.assertFalse(list(Path(tmp).iterdir()))

    def test_actual_config_relative_views_and_registration(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            cfg = dict(tower.DEMO, bands=["A", "B"], images=["a.png", "b.png"],
                       prompt="Literal $ and $ signs")
            path = folder / "model.json"
            path.write_text(json.dumps(cfg), encoding="utf-8")
            for name in cfg["images"]:
                plt.imsave(folder / name, np.zeros((32, 32, 3)))
            c = tower.build(*tower.read_config(path))
            c.check()
            self.assertFalse(c.model["synthetic"])
            self.assertEqual(c.parts["prompt"].label, cfg["prompt"])
            plt.imsave(folder / "b.png", np.zeros((36, 32, 3)))
            with self.assertRaisesRegex(ValueError, "identical dimensions"):
                tower.read_config(path)

    def test_tap_count_changes_layout_and_preserves_injections(self):
        for n in range(2, 6):
            with self.subTest(n=n):
                bands = list("ABCD")[:n-1]
                cfg = dict(tower.DEMO, bands=bands, grid={2: 1, 3: 4, 4: 6, 5: 12}[n],
                           vision_ends=list(range(1, n+1)),
                           language_ends=list(range(2, 2*n+1, 2)), freeze_language=True)
                c = tower.build(cfg, [np.zeros((30, 30, 3))]*len(bands), synthetic=True)
                c.check()
                self.assertEqual(c.parts[f"H{n}"].label, f"H{2*n}")
                self.assertEqual(len(c.model["layer_pairs"]), n)
                for i in range(1, n+1):
                    gate = f"gate{i}"
                    sources = {e["source"] for e in c.links if e["target"] == gate}
                    self.assertEqual(sources, {f"V{i}", f"H{i}"})
                    c.require((gate, "readout" if i == n else f"language{i+1}"))

    def test_reject_bad_model_data(self):
        for override in (dict(vision_ends=[2, 4]), dict(language_ends=[4, 4, 6]),
                         dict(grid=0), dict(freeze_language="false")):
            with self.assertRaises(ValueError):
                tower.validate(dict(tower.DEMO, **override), [None]*3)
        for x in [np.array([1]), np.full((20, 2), np.nan), np.ones((8, 3))]:
            with self.assertRaises(ValueError):
                pyramid.forward(x)

    def test_odd_temporal_length_and_common_gate(self):
        x = pyramid.signal()[:-1]
        d = pyramid.forward(x)
        expected = x + np.fft.irfft(np.fft.rfft(x, axis=0)*d["weight"][:, None],
                                    n=len(x), axis=0)
        np.testing.assert_allclose(d["z"], expected)
        np.testing.assert_allclose(d["branches"][2, 0],
                                   .25*expected[-4]+.5*expected[0]+.25*expected[4])
        e = np.exp(4*np.mean(d["branches"]**2, axis=(1, 2)))
        np.testing.assert_allclose(d["alpha"], e/e.sum())
        np.testing.assert_allclose(d["y"], np.einsum("r,rtc->tc", d["alpha"], d["branches"]))

    def test_complete_print_exports(self):
        figures = [tower.build(tower.DEMO, tower.galaxy(), synthetic=True), pyramid.build()]
        with tempfile.TemporaryDirectory() as tmp:
            for index, c in enumerate(figures):
                paths = c.save(Path(tmp) / f"model{index}")
                self.assertEqual({p.suffix for p in paths}, {".svg", ".pdf", ".png", ".json"})
                svg = Path(tmp) / f"model{index}.svg"
                sizes, missing = measure(svg, 6.875)
                self.assertEqual(missing, 0)
                self.assertGreaterEqual(min(sizes)[0], 6.5)
                graph = json.loads(svg.with_suffix(".json").read_text(encoding="utf-8"))
                self.assertEqual(set(graph["nodes"]), set(c.parts))
                self.assertEqual(len(graph["edges"]), len(c.links))
                self.assertTrue(graph["model"]["synthetic"])

    def test_training_and_feedback_are_independent_in_export(self):
        c = self.lane()
        c.layer("loss", 97, 7, 40, 17, "Loss", SKY)
        c.link("a", "b")
        c.link("b", "loss", "ne", via=((205.5, 15.5),), kind="training")
        c.link("b", "a", "ss", via=((205.5, 74), (28.5, 74)), kind="feedback", stop_gradient=True)
        with tempfile.TemporaryDirectory() as tmp:
            stem = Path(tmp) / "paths"
            c.save(stem)
            graph = json.loads(stem.with_suffix(".json").read_text(encoding="utf-8"))
        self.assertEqual([(e["source"], e["target"], e["kind"], e["stop_gradient"])
                          for e in graph["edges"]],
                         [("a", "b", "forward", False), ("b", "loss", "training", False),
                          ("b", "a", "feedback", True)])
