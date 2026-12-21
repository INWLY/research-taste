"""Conceptual multimodal model with a worked attention calculation. No fitted weights.

Run python fusion_example.py --outdir PATH. Adapt the topology to the actual forward
pass. All arrays here are synthetic, including the values in the attention inset.
"""
from pathlib import Path
import argparse

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Polygon
import numpy as np

from paper_canvas import PaperCanvas, INK, BLUE, PLUM, TEAL, MUTED, RULE, FILL, RUST
from architecture import frozen
from paper_example import sample, heading


def encoder(c, y, color, name, grid=False):
    """Aligned encoder lanes. Stylized repeated layers indicate a stack, not a count."""
    b = c.box(79, y-24, 93, 48, FILL[color], edge=color, radius=4, lw=.65)
    c.label(120, y-13, name, 8.5, bold=True, color=color)
    frozen(c, 162, y-13, color)
    if grid:
        # Front projection of a patch grid with a visible feature depth.
        c.stack(92, y-3, 25, 20, 3, color=color, offset=2)
        for xx in (99, 106):
            c.arrow((xx, y+1), (xx, y+17), color=color, trim=0, head=False, lw=.42)
        c.arrow((92, y+9), (113, y+9), color=color, trim=0, head=False, lw=.42)
    else:
        for i in range(4):
            c.box(91+i*6.8, y+1, 5, 14, color, radius=1)
    c.arrow((120, y+7), (134, y+7), color=color)
    for i in range(3):
        x = 138 + i*7
        c.ax.add_patch(Polygon([(x, y+1), (x+5, y-3), (x+5, y+13), (x, y+17)],
                               fc="white", ec=color, lw=.75, zorder=4))
    return b


def attention():
    """Six sample queries and four keys. Rows of a single attention head sum to one."""
    q = np.array([[1.2, -.2], [-.3, .7], [.7, 1.4], [1., -1.], [-1., 1.8], [-1.4, -.4]])
    k = np.array([[1.3, .2], [-.2, -1.], [.4, 1.6], [-1.8, 1.]])
    logits = q @ k.T / np.sqrt(k.shape[1])
    exp = np.exp(logits - logits.max(axis=1, keepdims=True))
    return exp / exp.sum(axis=1, keepdims=True)


def attention_detail(c):
    """Zoomed mapping from feature tokens to attention, then to the residual stream."""
    c.box(3, 172, 489, 119, "#F3F9F8", edge="#93C6BE", lw=.65, radius=5)
    heading(c, 12, 185, "b", "Inside cross-attention", color=TEAL)
    c.label(480, 185, "One head  ·  Six example queries  ·  Four word keys",
            7.5, align="right", color=MUTED)
    # The query and key projections meet at the scaled dot product.
    for y, source, op, col in [(210, "Z", "Q", BLUE), (241, "T", "K", PLUM)]:
        c.label(17, y, source, 9.5, bold=True, color=col)
        c.arrow((24, y), (39, y), color=col)
        layer = c.block(39, y-10, 52, 20, f"Project {op}", color=col, fill="white")
        c.arrow(layer.e, (107, y), color=col)
        for i in range(3):
            c.box(108, y-8+i*6, 21, 4.2, col, radius=.9, z=3)
    c.arrow((129, 210), (141, 210), (141, 217), (155, 217), color=BLUE)
    c.arrow((129, 241), (141, 241), (141, 233), (155, 233), color=PLUM)
    soft = c.block(155, 207, 63, 36, "Softmax", "QKᵀ / √d", color=TEAL)
    # A grid of actual softmax weights. All other features are symbolic.
    cmap = LinearSegmentedColormap.from_list("attention", ["#E1F2ED", "#63BFAB", "#00564F"])
    grid = c.matrix(239, 209, 42, 42, attention(), cmap, 0, 1, gap=.65)
    c.label(260, 201, "Weights A", 8, bold=True, color=TEAL)
    c.arrow(soft.e, (grid.x, 225), color=TEAL)
    product = c.junction(322, 225, "×", color=TEAL)
    c.arrow((281, 225), product.west, color=TEAL)
    proj = c.block(39, 260, 52, 20, "Project V", color=PLUM, fill="white")
    c.label(17, 270, "T", 9.5, bold=True, color=PLUM)
    c.arrow((24, 270), proj.west, color=PLUM)
    values = c.tokens(152, 264, 58, 12, [PLUM]*4)
    c.arrow(proj.e, values.west, color=PLUM)
    c.arrow(values.e, (322, 270), product.s, color=PLUM)
    c.label(260, 280, "Values V", 7.5, color=PLUM)
    planes = c.stack(352, 207, 37, 36, 4, color=TEAL, offset=2.3)
    c.arrow(product.e, planes.west, color=TEAL)
    c.label(370, 255, "Update AV", 8, color=TEAL, bold=True)
    c.arrow((404, 199), (404, 279), color=RULE, lw=.65, head=False)
    c.label(447, 208, "Each row", 8, bold=True)
    c.label(447, 221, "sums to one.", 8)
    c.matrix(417, 239, 61, 6, np.linspace(0, 1, 60)[None], cmap, 0, 1, gap=0)
    c.label(417, 253, "0", 7.5, align="left")
    c.label(478, 253, "1", 7.5, align="right")
    c.label(447, 270, "Toy weights", 7.5, color=MUTED)


def build_fusion():
    c = PaperCanvas(495, 295)
    heading(c, 4, 10, "a", "Text-guided patch localization")
    frozen(c, 264, 10)
    c.label(274, 10, "Frozen", 7.5, align="left")
    c.arrow((320, 10), (338, 10), color=RUST, dashed=True)
    c.label(343, 10, "Training only", 7.5, align="left", color=RUST)
    c.label(491, 10, "Concept illustration", 7.5, align="right", color=MUTED)
    scene = sample()
    img = c.image(8, 27, 54, 54, scene["b"])
    # The text branch uses the same four word positions shown in the inset.
    words = c.box(4, 105, 61, 35, "#F9F5FA", edge="#B4A1CD", radius=3)
    c.label(*words.center, "Find the\npale roof", 8.5, color=PLUM, bold=True)
    a = encoder(c, 54, BLUE, "Vision encoder", grid=True)
    b = encoder(c, 122.5, PLUM, "Text encoder")
    c.arrow(img.e, a.west, color=BLUE)
    c.arrow(words.e, b.west, color=PLUM)
    c.label(35, 91, "Image", 7.5, color=MUTED)
    c.label(35, 150, "Prompt", 7.5, color=MUTED)
    # Tokens are symbolic. The image stream has 64 tokens and the text has 4.
    z = c.stack(192, 36, 40, 36, 3, color=BLUE, offset=2)
    for k in range(1, 8):
        c.arrow((192+k*4.5, 40), (192+k*4.5, 72), color=BLUE, lw=.42, head=False, trim=0)
        c.arrow((192, 40+k*4), (228, 40+k*4), color=BLUE, lw=.42, head=False, trim=0)
    c.label(212, 84, "Z   64 × d", 8, bold=True, color=BLUE)
    t = c.tokens(190, 114, 44, 17, [PLUM]*4)
    c.label(212, 143, "T   4 × d", 8, bold=True, color=PLUM)
    c.arrow(a.e, z.west, color=BLUE)
    c.arrow(b.e, t.west, color=PLUM)
    c.arrow(z.e, (259, 54), color=BLUE, head=False, trim=0)
    c.ax.add_patch(plt.Circle((259, 54), 1.7, color=BLUE, zorder=7))
    add = c.junction(349, 54, "+", color=TEAL)
    c.arrow((259, 54), add.west, color=BLUE)
    c.label(301, 43, "Residual Z", 7.5, color=BLUE)
    c.box(267, 72, 81, 69, "none", edge=TEAL, radius=5, ls=(0, (3, 2)))
    c.label(307, 83, "(b)  Fusion", 8, color=TEAL, bold=True)
    cross = c.block(274, 94, 67, 37, "Attention", "A V", color=TEAL)
    # Two distinct ports for the queries and the context.
    c.arrow((259, 54), (259, 103.25), cross.port("w", .25), color=BLUE)
    c.arrow(t.e, (274, 122.5), color=PLUM)
    c.arrow(cross.e, (360, 112.5), (360, 69), (349, 69), add.s, color=TEAL)
    c.label(249, 94, "Z", 8, bold=True, color=BLUE)
    c.label(249, 134, "T", 8, bold=True, color=PLUM)
    head = c.block(378, 38, 58, 32, "Mask head", "d → 1", color=TEAL)
    c.arrow(add.e, head.west, color=TEAL)
    c.label(366, 29, "Z + AV", 8, bold=True, color=TEAL)
    # Blank tiles convey dimensions only. No fabricated prediction heatmap.
    logits = c.matrix(454, 36, 36, 36, np.zeros((8, 8)), "Greys", -1, 3, gap=.6)
    c.arrow(head.e, logits.west, color=TEAL)
    c.label(472, 27, "Logits", 7.5, bold=True)
    c.label(472, 82, "8 × 8", 7.5, color=MUTED)
    loss = c.block(380, 106, 55, 33, "BCE loss", "per patch", color=RUST)
    target = c.matrix(455, 106, 33, 33, scene["target"], "Greys", -.38, 1.5, gap=.65)
    c.label(472, 150, "Target", 7.5, color=MUTED)
    c.arrow(target.west, loss.e, color=RUST, dashed=True)
    c.arrow(logits.port("s", .12), (458.32, 92), (407.5, 92), loss.n, color=RUST, dashed=True)
    for a0, a1 in [((274, 141), (78, 172)), ((341, 141), (482, 172))]:
        c.arrow(a0, a1, color="#77B5A9", lw=.65, dashed=True, head=False)
    attention_detail(c)
    return c


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outdir", type=Path, required=True)
    args = parser.parse_args()
    if any((args.outdir / f"fusion.{ext}").exists() for ext in ("svg", "png", "pdf")):
        parser.error("Choose a destination without existing fusion figures")
    c = build_fusion()
    try:
        c.save(args.outdir / "fusion")
    finally:
        plt.close(c.fig)


if __name__ == "__main__":
    main()
