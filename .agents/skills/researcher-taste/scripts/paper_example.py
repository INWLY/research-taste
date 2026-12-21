"""Worked paper figures. Run with --outdir PATH for a self-contained synthetic study.

Only the drawing patterns are reusable across tasks. Replace this simulation,
method, evaluation and claims with the project's own files and comparisons.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, ListedColormap, to_rgb
import numpy as np

from paper_canvas import PaperCanvas, BLUE, TEAL, INK, RUST, MUTED, RULE, PLUM, FILL

# A visible intervention, an explicit model, and a failure regime in one experiment.
N, TILE, TAU, SHIFT = 8, 32, .12, .16
HEAT = LinearSegmentedColormap.from_list("change", ["#F5F5E9", "#F8D398", "#F28A53",
                                                    "#C43D44", "#631B50"])
BINARY = ListedColormap(["#E5EDF1", TEAL])
LEVEL = LinearSegmentedColormap.from_list("level", ["#E1EDF5", "#7EAECA", "#274A85"])
LIM = .55


def landscape():
    """Return a synthetic RGB landscape and the footprint of a roof that changes brightness."""
    rng = np.random.default_rng(42)
    y, x = np.indices((N*TILE, N*TILE))
    u, v = x + .33*y, y - .33*x
    palette = np.array([to_rgb(c) for c in ("#5B7A58", "#627E54", "#96A466", "#91985F",
                                             "#AE9C68", "#447765", "#77965C", "#74915D")])
    ids = rng.integers(len(palette), size=(14, 14))
    a = palette[ids[(u//51).astype(int), ((v+110)//33).astype(int)]]
    a += (.022*np.sin(u*1.6) + .015*np.sin(v*.9))[..., None]
    a[(u % 51 < 2) | (v % 33 < 2)] *= .76
    river = 54 + 20*np.sin((y-28)/38) - .08*y
    a[np.abs(x-river) < 17] = to_rgb("#364F3C")
    a[np.abs(x-river) < 13] = to_rgb("#427781")
    a[np.abs(x-river) < 10] = to_rgb("#25586D")
    for d in (u-159, v-158, u-282, v-9):
        a[np.abs(d) < 4] = to_rgb("#545449")
        a[np.abs(d) < 2] = to_rgb("#CEA97E")
    for _ in range(120):
        xi, yi = rng.integers(0, N*TILE, 2)
        r = rng.integers(2, 6)
        a[(x-xi)**2 + (y-yi)**2 < r*r] = to_rgb("#315543")
    for j in range(5):
        for k in range(3):
            site = (np.abs(u-184-j*14) < 5) & (np.abs(v-68+k*12) < 4)
            a[site] = to_rgb(("#894F37", "#CE9668", "#D1B68C")[(j+k) % 3])
    a += rng.normal(0, .023, x.shape)[..., None]
    a = np.clip(a * .8, .03, .68)
    roof = np.zeros((N, N), bool)
    roof[3:5, 5:7] = True
    # The roof occupies a fixed two-by-two footprint, with four metal panels.
    yy, xx = np.indices((2*TILE, 2*TILE))
    patch = .46 + .035*np.sin(xx/2) - .12*(yy % TILE < 3) - .08*(xx % TILE < 3)
    a[3*TILE:5*TILE, 5*TILE:7*TILE] = patch[..., None]*[.76, .98, .73]
    return a, roof


def pool(image):
    return image.reshape(N, TILE, N, TILE, 3).mean(axis=(1, 3, 4))


def evaluate(delta, target):
    """The same signed change, threshold, and target for both scoring rules."""
    scores = np.stack([np.abs(delta), np.abs(delta - np.median(delta))])
    pred = scores > TAU
    tp = np.count_nonzero(pred & target, axis=(1, 2))
    fp = np.count_nonzero(pred & ~target, axis=(1, 2))
    fn = np.count_nonzero(~pred & target, axis=(1, 2))
    return dict(scores=scores, pred=pred, tp=tp, fp=fp, fn=fn, f1=2*tp/(2*tp+fp+fn))


def sample():
    a, target = landscape()
    noise = np.random.default_rng(7).normal(0, .035, (N, N))
    change = SHIFT + .24*target + noise
    b = a + np.repeat(np.repeat(change, TILE, axis=0), TILE, axis=1)[..., None]
    assert b.min() >= 0 and b.max() <= 1
    delta = pool(b)-pool(a)
    return dict(a=a, b=b, target=target, delta=delta, **evaluate(delta, target))


def sweep():
    """Paired additive model on tile means. No input photos, fitting or test selection."""
    records = []
    for seed in range(40):
        rng = np.random.default_rng(seed)
        order = rng.permutation(N*N)
        noise = rng.normal(0, .035, (N, N))
        for kind, settings in [("shift", [(k/100, 4) for k in range(0, 25, 4)]),
                               ("coverage", [(SHIFT, k) for k in (4, 12, 20, 28, 32, 36, 44, 52, 60)])]:
            for offset, count in settings:
                target = (order.reshape(N, N) < count)
                result = evaluate(offset + .24*target + noise, target)
                records.append(dict(sweep=kind, seed=seed, offset=offset, changed=count,
                                    raw=float(result["f1"][0]), centered=float(result["f1"][1])))
    return records


def heading(c, x, y, letter, title, *, color=INK):
    c.label(x, y, f"({letter})", 9.5, bold=True, align="left", color=color)
    c.label(x+17, y, title, 9.5, bold=True, align="left", color=color)


def footprint(c, box, target):
    rows, cols = np.where(target)
    h, w = box.h/N, box.w/N
    for lw, col in [(1.9, INK), (1.05, "white")]:
        c.box(box.x+cols.min()*w, box.y+rows.min()*h, (np.ptp(cols)+1)*w,
              (np.ptp(rows)+1)*h, "none", edge=col, lw=lw, z=7)


def motivation(d):
    """Same example, same footprint, same numerical scale, visible consequence."""
    c = PaperCanvas(495, 165)
    heading(c, 4, 9, "a", "A local change under brighter light")
    heading(c, 231, 9, "b", "Raw difference")
    heading(c, 348, 9, "c", "Median centered", color=TEAL)
    c.arrow((219, 4), (219, 141), color=RULE, head=False, lw=.65)
    for x, name, key in [(4, "Before", "a"), (112, "After", "b")]:
        image = c.image(x, 23, 98, 98, d[key])
        footprint(c, image, d["target"])
        c.label(x+49, 132, name, 8.5, bold=True)
    for i, x in enumerate([231, 348]):
        heat = c.matrix(x, 23, 98, 98, d["scores"][i], HEAT, 0, LIM, gap=.65)
        footprint(c, heat, d["target"])
        c.label(x+49, 132, f"{d['fp'][i]} false alarms", 8.5,
                bold=True, color=(RUST, TEAL)[i])
    c.arrow((331, 72), (346, 72), color=TEAL)
    c.matrix(460, 23, 7, 98, np.linspace(LIM, 0, 80)[:, None], HEAT, 0, LIM, gap=0)
    for val in (0, TAU, LIM):
        y = 121-98*val/LIM
        c.arrow((458, y), (469, y), color=INK, head=False, trim=0, lw=.6)
        c.label(472, y, f"{val:g}", 7.5, align="left")
    c.label(4, 154, "Synthetic scene  ·  White outline marks the changed tiles.", 7.5,
            color=MUTED, align="left")
    c.label(491, 154, f"Absolute tile score  ·  Threshold {TAU:g}", 7.5, color=MUTED, align="right")
    return c


def architecture(d):
    """Overview with aligned lanes, an explicit merge and a data-derived detail view."""
    c = PaperCanvas(495, 254)
    heading(c, 4, 9, "a", "Paired change detector")
    c.label(490, 9, "Synthetic inputs  /  8 × 8 tiles per frame", 7.5, align="right", color=MUTED)
    for y, k, title in [(24, "a", "Before"), (86, "b", "After")]:
        src = c.image(4, y, 44, 44, d[k])
        a = c.matrix(83, y+2, 40, 40, pool(d[k]), LEVEL, 0, .95, gap=.48)
        c.label(26, y+51, title, 7.5, bold=True)
        c.label(103, y+51, "A" if k == "a" else "B", 8, bold=True, color=BLUE)
        c.arrow(src.e, a.west, color=BLUE)
        c.label(65, y+13, "Mean", 7.5, color=BLUE)
    merge = c.junction(151, 77, "−", color=BLUE)
    c.arrow((123, 46), (151, 46), merge.n, color=BLUE)
    c.arrow((123, 108), (151, 108), merge.s, color=BLUE)
    c.label(151, 32, "Subtract", 7.5, color=BLUE)
    signed = c.matrix(178, 53, 48, 48, d["delta"], HEAT, 0, LIM, gap=.5)
    c.arrow(merge.e, signed.west)
    c.label(202, 42, "Tile change", 8, bold=True)
    c.label(202, 113, "D = B − A", 8)
    # Highlight the centering operation and show its bypass.
    focus = c.box(246, 30, 120, 94, "#F2FAF8", edge=TEAL, lw=.85, radius=5, ls=(0, (4, 2)))
    c.label(306, 41, "(b)  Remove offset", 8.5, bold=True, color=TEAL)
    median = c.block(275, 52, 50, 20, "Median", color=TEAL, fill="white")
    center = c.junction(342, 92, "−", color=TEAL)
    c.arrow(signed.e, (259, 77), (259, 92), center.west, color=TEAL)
    c.arrow((259, 77), (259, 62), median.west, color=TEAL, trim=0)
    c.ax.add_patch(mpl.patches.Circle((259, 77), 1.65, color=TEAL, zorder=7))
    c.arrow(median.e, (342, 62), center.n, color=TEAL)
    c.label(351, 70, "m", 8, color=TEAL)
    c.label(294, 106, "D", 8, color=TEAL)
    cut = c.block(380, 61, 59, 32, "Threshold", f"|D − m| > {TAU:g}", PLUM)
    c.arrow(center.e, (359, 92), (359, 77), cut.west, color=TEAL)
    out = c.matrix(453, 58, 38, 38, d["pred"][1], BINARY, 0, 1, gap=.5)
    c.arrow(cut.e, out.west, color=PLUM)
    c.label(472, 45, "Mask", 8, bold=True)
    c.label(472, 109, f"{d['pred'][1].sum()} tiles", 7.5, color=TEAL)
    # Dashed leaders are not model edges.
    for left, end in [(focus.port("s", .1), (94, 150)), (focus.port("s", .9), (484, 150))]:
        c.arrow(left, end, color="#77B5A9", lw=.65, dashed=True, head=False)
    c.box(3, 150, 489, 101, "#F2FAF8", edge="#94C6BC", radius=5)
    heading(c, 13, 163, "b", "How centering changes the decision", color=TEAL)
    m = float(np.median(d["delta"]))
    c.label(482, 163, f"Estimated offset m = {m:.3f}", 8, align="right", color=TEAL, bold=True)
    # Aligned strips show every tile with its original index preserved.
    order = np.argsort(d["delta"].ravel())
    for i, y in enumerate((182, 209)):
        name = ["|D|", "|D − m|"][i]
        c.label(38, y+8, name, 8.5, bold=True, color=[RUST, TEAL][i])
        vals = d["scores"][i].ravel()[order]
        c.tokens(68, y, 319, 14, HEAT(vals/LIM), gap=.55)
        for j in np.flatnonzero(vals > TAU):
            c.box(68+j*(319+.55)/64, y+15, (319+.55)/64-.55, 2.3, INK, z=3)
        c.label(400, y+7, f"{(vals > TAU).sum()} / 64 flagged", 8, align="left", bold=True)
    c.label(68, 239, "Tiles ordered by D", 7.5, align="left", color=MUTED)
    c.box(236, 238, 12, 2.3, INK, z=4)
    c.label(254, 239, f"Score above {TAU:g}", 7.5, align="left", color=MUTED)
    c.label(482, 239, "Darker = larger", 7.5, align="right", color=MUTED)
    return c


def plot_sweep(ax, records, kind):
    rows = [r for r in records if r["sweep"] == kind]
    key = "offset" if kind == "shift" else "changed"
    xs = sorted({r[key] for r in rows})
    for name, color, marker in [("raw", RUST, "s"), ("centered", TEAL, "o")]:
        values = np.array([[r[name] for r in rows if r[key] == x] for x in xs])
        avg, sd = values.mean(axis=1), values.std(axis=1, ddof=1)
        ax.fill_between(xs, avg-sd, avg+sd, color=color, alpha=.16, lw=0)
        ax.plot(xs, avg, color=color, marker=marker, ms=3.8, lw=1.3, markeredgewidth=.9,
                markerfacecolor="white" if name == "raw" else color, clip_on=False)
    ax.set_ylim(-.12, 1.12)
    ax.set_yticks([0, .25, .5, .75, 1])
    ax.set_ylabel("Tile F1", size=8, color=INK)
    if kind == "shift":
        ax.set_xticks([0, .06, .12, .18, .24])
        ax.set_xlabel("Brightness offset", size=8, color=INK)
        ax.axvline(TAU, ls=(0, (3, 3)), lw=.75, color=MUTED, zorder=0)
    else:
        ax.set_xticks([4, 16, 32, 48, 60])
        ax.set_xlabel("Changed tiles out of 64", size=8, color=INK)
        ax.axvline(32, ls=(0, (3, 3)), lw=.75, color=MUTED, zorder=0)


def experiments(rows):
    c = PaperCanvas(495, 179)
    heading(c, 4, 9, "a", "Brightness sensitivity")
    heading(c, 172, 9, "b", "When changes dominate")
    heading(c, 346, 9, "c", "One paired draw")
    plot_sweep(c.plot(36, 27, 119, 96), rows, "shift")
    plot_sweep(c.plot(204, 27, 119, 96), rows, "coverage")
    c.arrow((338, 23), (338, 151), color=RULE, head=False, lw=.65)
    for x, name in [(368, "Target"), (410, "Raw"), (452, "Centered")]:
        c.label(x+17, 32, name, 7.5, bold=True)
    for count, y in ((4, 45), (44, 99)):
        rng = np.random.default_rng(0)
        target = rng.permutation(N*N).reshape(N, N) < count
        ev = evaluate(SHIFT + .24*target + rng.normal(0, .035, (N, N)), target)
        c.label(355, y+17, f"{count}/64", 7.5, rotation=90, bold=True)
        for x, mask, col in zip((368, 410, 452), (target, *ev["pred"]), (INK, RUST, TEAL)):
            c.matrix(x, y, 34, 34, mask, ListedColormap(["#E5EDF1", col]), 0, 1, gap=.4)
    for x, name, col, mark in [(15, "Raw", RUST, "s"), (75, "Centered", TEAL, "o")]:
        c.ax.plot([x-9, x, x+9], [168]*3, color=col, marker=mark, ms=4, lw=1.3,
                  markevery=[1], markerfacecolor="white" if mark == "s" else col)
        c.label(x+14, 168, name, 7.5, align="left", bold=True, color=col)
    c.label(152, 168, "Mean ± 1 SD over 40 paired draws", 7.5, align="left", color=MUTED)
    c.label(489, 168, "Synthetic tile shifts  ·  Seed 0 in (c)", 7.5, align="right", color=MUTED)
    return c


def write_manuscript(out, d, rows):
    """A minimal, compilable argument. Prose and charts use the same paired records."""
    def mean_f1(method, count):
        vals = [r[method] for r in rows if r["sweep"] == "coverage" and r["changed"] == count]
        return f"{np.mean(vals):.3f}"

    title = "When does brightness correction hide a real change?"
    lines = [r"\documentclass[10pt]{article}",
             r"\usepackage[letterpaper,textwidth=6.875in,textheight=9.4in]{geometry}",
             r"\usepackage{graphicx,caption}",
             r"\captionsetup{font=small,labelfont=bf,skip=4pt}",
             r"\setlength{\parindent}{0pt}\setlength{\parskip}{4pt}",
             r"\begin{document}",
             r"\scalebox{1.52}{\bfseries " + title + r"}\par",
             r"A synthetic study of patchwise change detection"]
    md = ["# " + title, "*A synthetic study of patchwise change detection*"]

    def section(title, text, key, caption, alt):
        idx = 1 + sum(line.startswith("![") for line in md)
        ref = r"Figure~\ref{fig:" + key + "}"
        lines.extend([r"\par\smallskip\scalebox{1.17}{\bfseries " + title + r"}\par",
                      text.replace("@FIG", ref) + r"\par", r"\begin{minipage}{\linewidth}",
                      r"\includegraphics[width=\linewidth]{" + key + ".pdf}",
                      r"\captionof{figure}{" + caption + r"}\label{fig:" + key + "}",
                      r"\end{minipage}\par"])
        md.extend(["## " + title, text.replace("@FIG", f"Figure {idx}"),
                   f"![{alt}]({key}.png)", f"**Figure {idx}.** {caption}"])

    section("Local change or global light?",
            f"In a brighter view of the same landscape, only four roof tiles undergo a local change. "
            f"At a fixed threshold of {TAU}, the raw difference detects all four but also flags "
            f"{d['fp'][0]} unchanged tiles (@FIG). Can the rest of the scene serve as its own reference?",
            "motivation",
            "The same synthetic pair before and after score correction. The outline marks the roof. "
            "Both heatmaps use the same scale. The count excludes the four true positives.",
            "A bright roof in a paired landscape and two change maps on one scale")
    section("One offset per pair",
            "For registered frames, we average the RGB values in each of 64 tiles. "
            "We subtract the earlier means from the later ones to form D. The raw detector thresholds "
            "the absolute value of D. The centered detector first removes the median m across all tiles, "
            f"then applies the same threshold. In @FIG this reduces the count of flagged tiles from "
            f"{d['pred'][0].sum()} to {d['pred'][1].sum()}.",
            "model",
            "The detector and its decision for every tile in the example. Both strips use the same "
            "ordering. Dark ticks mark decisions above threshold. This rule assumes that most of the "
            "scene provides a stable reference.",
            "Two input lanes merge into a difference map, a median correction and a mask")
    lines.append(r"\newpage")
    section("The majority determines the reference",
            f"We sweep the brightness offset with four changed tiles, then vary the number of changed "
            f"tiles at a fixed offset of {SHIFT}. In the second sweep, centering changes mean tile F1 "
            f"from {mean_f1('raw', 4)} to {mean_f1('centered', 4)} with four changes. With 44 changes, "
            f"it instead drops from {mean_f1('raw', 44)} to {mean_f1('centered', 44)} (@FIG). "
            "Once changed tiles dominate, the median includes the signal we wanted to detect.",
            "experiments",
            "Each marker averages tile F1 across 40 paired draws. Shading shows one sample standard "
            "deviation. Vertical lines mark the decision threshold and the halfway point in coverage. "
            "Panel (c) shows the first draw at two coverage levels.",
            "Offset and coverage sweeps with two sets of target and prediction masks")
    for title, text in [
            ("Simulation protocol",
             "Each tile difference equals the scene offset plus independent Gaussian noise "
             "with standard deviation 0.035 and an additional 0.24 on changed tiles. The first "
             "two figures use a fixed roof footprint and noise seed 7. The sweeps simulate tile "
             "differences directly. For each seed from 0 to 39 we sample one ordering of the 64 "
             "tiles and one noise field, reused across conditions and detectors. The first k tiles "
             "in that order change. Each draw is scored separately using twice the true positives "
             "divided by the sum of predicted and actual positives."),
            ("What this example leaves open",
             "A high raw F1 at broad coverage partly reflects how many tiles are positive. "
             "The masks show the cost of the raw detector on the few unchanged tiles. "
             "This simulation isolates one failure of a global reference. It does not evaluate "
             "misregistration, nonuniform lighting or performance on real satellite imagery.")]:
        lines.extend([r"\par\medskip\scalebox{1.17}{\bfseries " + title + r"}\par", text])
        md.extend(["## " + title, text])
    (out / "paper.tex").write_text("\n".join(lines + [r"\end{document}"]) + "\n", encoding="utf-8")
    (out / "paper.md").write_text("\n\n".join(md) + "\n", encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outdir", type=Path, required=True, help="Empty destination for synthetic examples")
    args = parser.parse_args(argv)
    out = args.outdir
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        parser.error("Choose a new or empty directory for the example")
    out.mkdir(parents=True, exist_ok=True)
    d, rows = sample(), sweep()
    with mpl.rc_context({"font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
                         "mathtext.fontset": "stix", "text.usetex": False}):
        for name, draw, data in [("motivation", motivation, d), ("model", architecture, d),
                                 ("experiments", experiments, rows)]:
            c = draw(data)
            try:
                c.save(out / name)
            finally:
                plt.close(c.fig)
    with (out / "synthetic.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    write_manuscript(out, d, rows)
    print(f"Generated three synthetic illustrations with {len(rows)} paired records in {out}")


if __name__ == "__main__":
    main()
