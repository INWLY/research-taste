"""Verify plotted numbers, annotations and guards with Matplotlib's Agg backend."""
import os
import re
import sys
import unittest
from pathlib import Path

sys.dont_write_bytecode = True
os.environ["MPLBACKEND"] = "Agg"
root = Path(__file__).resolve().parents[1] / ".agents/skills/researcher-taste"
sys.path.insert(0, str(root / "scripts"))
import kaiming_plot_kit as kit
import matplotlib.pyplot as plt
import numpy as np


class FigureChecks(unittest.TestCase):
    def tearDown(self):
        plt.close("all")

    def test_pca_variance_not_supplied(self):
        fig, ax = plt.subplots()
        scores = np.array([[3, 0], [-3, 0], [0, 1], [0, -1]])
        kit.plot_pca_biplot(fig, ax, [dict(name="test", color="blue", points=scores)], [])
        self.assertEqual((ax.get_xlabel(), ax.get_ylabel()), ("PC1", "PC2"))

    def test_pareto_ties(self):
        pts = [(1, 65), (2, 70), (2, 80), (3, 85)]
        for seq in (pts, pts[::-1]):
            _, ax = plt.subplots()
            kit.plot_pareto_frontier(ax, [dict(name="M", x=[x for x, _ in seq], y=[y for _, y in seq])])
            actual = [tuple(map(float, row)) for row in ax.lines[-1].get_xydata()]
            with self.subTest(order=seq):
                self.assertEqual(actual, [(1, 65), (2, 80), (3, 85)])

    def test_logit_error_bar(self):
        _, ax = plt.subplots()
        # Both ends are strictly inside (0,100).
        kit.plot_scaling_speedup(ax, [dict(name="A", color="blue", x=[1],
            y=[99.997], err=[0.001])], logit_y=True, y_ticks_pct=[99.99, 99.999])
        seg = ax.collections[0].get_segments()[0]
        np.testing.assert_allclose(100 / (1 + np.exp(-seg[:, 1])), [99.996, 99.998], rtol=0, atol=1e-8)

    def test_normalized_labels(self):
        _, ax = plt.subplots()
        kit.plot_stacked_decomp(ax, ["One"], [
            dict(name="A", values=[1], color="blue"),
            dict(name="B", values=[3], color="gray")])
        self.assertEqual([t.get_text() for t in ax.texts], ["25.0%", "75.0%"])
        self.assertEqual([bar.get_width() for bar in ax.patches], [25, 75])

    def test_mae_decoder_sequence(self):
        import kaiming_diagram_kit as diagrams
        svg = "".join(diagrams.build_mae_architecture_demo().elements)
        self.assertEqual(re.findall(r">(z|M)</text>", svg), list("zMMMMMzMMzMMMMMz"))

    def test_diagram_resources_match_rendered_content(self):
        import kaiming_diagram_kit as diagrams
        for draw in (diagrams.build_groupnorm_cubes_demo, diagrams.build_mae_architecture_demo):
            with self.subTest(example=draw.__name__):
                svg = draw().to_svg()
                references = set(re.findall(r"url\(#([^)]+)\)", svg))
                definitions = set(re.findall(r'<(?:marker|pattern|linearGradient) id="([^"]+)"', svg))
                if draw is diagrams.build_groupnorm_cubes_demo:
                    self.assertFalse(references)
                else:
                    self.assertTrue({"hatch-mask", "arr-slate"} <= references)
                self.assertEqual(references, definitions)

    def test_negative_std_and_nonfinite_rejected(self):
        _, ax = plt.subplots()
        for std in ([-1, 2], [1, np.nan], [1]):
            with self.subTest(std=std), self.assertRaises(ValueError):
                kit.plot_error_band(ax, [1, 2], [3, 4], std, "blue")

    def test_ablation_cardinality(self):
        _, ax = plt.subplots()
        with self.assertRaises(ValueError, msg="extra delta would disappear"):
            kit.plot_ablation_delta(ax, ["A", "B"], [1, 2, -8])

    def test_hero_bar_cardinality(self):
        _, ax = plt.subplots()
        with self.assertRaises(ValueError, msg="missing value accepted as a labelled category"):
            kit.plot_hero_bars(ax, ["A", "B", "C"], [1, 2])

    def test_scaling_demo_pearson(self):
        fig = kit.plot_exp_scaling_ebr_demo()
        ax = fig.axes[-1]
        points = np.asarray(ax.collections[0].get_offsets())
        computed = np.corrcoef(points.T)[0, 1]
        matches = re.findall(r"\br\s*=\s*([-0-9.]+)", " ".join(t.get_text() for t in ax.texts))
        self.assertEqual(len(matches), 1)
        self.assertAlmostEqual(float(matches[0]), computed, delta=.005)
        for axis, ratio in zip(fig.axes[:2], ("8×", "420×")):
            self.assertTrue(any(t.get_text().startswith(ratio) for t in axis.texts))

    def test_validation_demo_epochs(self):
        fig = kit.plot_exp_streaming_diagnostics_demo()
        ax = fig.axes[-1]
        data = [dict(line.get_xydata()) for line in ax.lines[:2]]
        checked = []
        for text in fig.texts:
            for e, b, o, d in re.findall(
                r"Ep\.\s*(\d+):\s*([\d.]+)%\s*→\s*([\d.]+)%\s*\(([+-]?[\d.]+) pp\)",
                text.get_text()):
                checked.append(int(e))
                with self.subTest(epoch=e):
                    v0, v1 = (m[int(e)] for m in data)
                    np.testing.assert_allclose([float(b), float(o), float(d)],
                        [v0, v1, v1 - v0], atol=.005, err_msg="annotation versus plotted data")

        self.assertEqual(checked, [20, 100])

    def test_bubble_demo_latency(self):
        ax = kit.plot_cvpr_showcase_demo().axes[1]
        p = [c.get_offsets()[0] for c in ax.collections]
        matches = re.findall(r"([\d.]+)× faster, ([+-][\d.]+) pp",
                             " ".join(t.get_text() for t in ax.texts))
        self.assertEqual(len(matches), 1)
        expected = [p[4][0] / p[0][0], p[0][1] - p[4][1]]
        np.testing.assert_allclose(np.array(matches[0], float), expected, atol=.05)

    def test_logit_endpoints(self):
        _, ax = plt.subplots()
        with self.assertRaises(ValueError):
            kit.plot_scaling_speedup(ax, [dict(name="A", color="blue", x=[1],
                y=[99.9], err=[0.1])], logit_y=True)

    def test_demo_points_inside_axes(self):
        ax = kit.plot_exp_theory_geometry_demo().axes[-1]
        lo, hi = ax.get_ylim()
        for line in ax.lines:
            self.assertTrue(all(lo <= v <= hi for v in line.get_ydata()))

    def test_broken_axis_gap(self):
        fig = plt.figure()
        gs = fig.add_gridspec(1, 1)
        for lo, median, hi in [(20, 22, 24), (12, 13, 35)]:
            row = dict(label="A", ours=median, lo=lo, hi=hi, true_shift=10, frozen=37)
            with self.subTest(row=row), self.assertRaises(ValueError):
                kit.plot_dot_whisker_broken(fig, gs[0, 0], [row])

    def test_explicit_pca_metadata(self):
        fig, ax = plt.subplots()
        pts = np.array([[3, 0], [-3, 0], [0, 1], [0, -1]])
        kit.plot_pca_biplot(fig, ax, [dict(name="test", color="blue", points=pts)], [],
                            pc_var=(90, 10))
        self.assertIn("90.0%", ax.get_xlabel())
        self.assertIn("10.0%", ax.get_ylabel())

    def test_error_band_bounds(self):
        _, ax = plt.subplots()
        x = np.arange(3)
        mean, std = np.array([1., 2., 3.]), np.array([.1, .5, .2])
        kit.plot_error_band(ax, x, mean, std, "blue")
        vertices = ax.collections[0].get_paths()[0].vertices
        for i in x:
            ys = vertices[vertices[:, 0] == i, 1]
            np.testing.assert_allclose([ys.min(), ys.max()], [mean[i]-std[i], mean[i]+std[i]])


if __name__ == "__main__":
    unittest.main(verbosity=2)
