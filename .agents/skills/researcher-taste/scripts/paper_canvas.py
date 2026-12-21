"""Compose manuscript figures at print size. Coordinates in points from top left.

Example
    c = PaperCanvas(495, 120)  # 6.875 inches wide at 72 pt/in
    a = c.block(10, 30, 80, 36, "Encoder", "shared weights")
    b = c.tokens(120, 40, 100, 14, [BLUE, TEAL, BLUE])
    c.arrow(a.e, b.west)
    c.save("figures/model")

Use plot() to embed an ordinary Matplotlib axes. Text remains editable in SVG.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import math

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.font_manager import fontManager
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, PathPatch, Rectangle
from matplotlib.path import Path as MplPath
import numpy as np


INK = "#182E43"
MUTED = "#496074"
RULE = "#BDC9D1"
BLUE = "#325B9C"
TEAL = "#00796E"
RUST = "#BD502B"
PLUM = "#79559E"
FILL = {BLUE: "#E6EFF9", TEAL: "#DDF3ED", RUST: "#FCECE3",
        PLUM: "#F1EAF8", MUTED: "#EFF3F6", INK: "#E9EEF4"}


@dataclass(frozen=True)
class Box:
    x: float
    y: float
    w: float
    h: float

    def port(self, side, fraction=.5):
        if not 0 <= fraction <= 1:
            raise ValueError("Port fraction outside [0,1]")
        u, v = {"n": (fraction, 0), "s": (fraction, 1),
                "w": (0, fraction), "e": (1, fraction)}[side]
        return self.x + u * self.w, self.y + v * self.h

    n = property(lambda self: self.port("n"))
    s = property(lambda self: self.port("s"))
    west = property(lambda self: self.port("w"))
    e = property(lambda self: self.port("e"))
    center = property(lambda self: (self.x + self.w/2, self.y + self.h/2))


def paper_fonts():
    installed = {f.name for f in fontManager.ttflist}
    # Keep a portable fallback and use installed Chinese glyphs when available.
    fonts = [f for f in ("Arial", "Liberation Sans", "DejaVu Sans") if f in installed]
    for fallback in ("Noto Sans CJK SC", "Microsoft YaHei", "Noto Sans SC", "PingFang SC"):
        if fallback in installed:
            fonts.append(fallback)
            break
    return fonts


class PaperCanvas:
    def __init__(self, width=495, height=236, *, min_pt=6.5, fonts=None):
        if not all(math.isfinite(v) and v > 0 for v in (width, height, min_pt)):
            raise ValueError("Give finite positive dimensions and type size")
        self.width, self.height, self.min_pt = width, height, min_pt
        self.fonts = fonts or paper_fonts()
        self.fig = plt.figure(figsize=(width/72, height/72), dpi=144, facecolor="white",
                              layout="none")
        self.ax = self.fig.add_axes([0, 0, 1, 1])
        self.ax.set(xlim=(0, width), ylim=(height, 0))
        self.ax.axis("off")
        self._labels = []

    def bounds(self, x, y, w, h):
        if not (0 <= x < x+w <= self.width + 1e-6 and 0 <= y < y+h <= self.height + 1e-6):
            raise ValueError(f"Outside the page or empty: {(x, y, w, h)}")
        return Box(x, y, w, h)

    def label(self, x, y, text, size=8, *, color=INK, bold=False, align="center",
              limit=None, **options):
        """Use limit for the available line width. Fail on overflow instead of shrinking."""
        if size < self.min_pt:
            raise ValueError(f"Label below {self.min_pt:g} pt: {text}")
        art = self.ax.text(x, y, text, fontsize=size, family=self.fonts,
                           fontweight="bold" if bold else "normal", color=color,
                           ha=align, va="center", zorder=10, **options)
        self._labels.append((art, limit))
        return art

    def box(self, x, y, w, h, fill="white", *, edge="none", lw=.65, radius=0,
            ls="-", z=1):
        b = self.bounds(x, y, w, h)
        style = dict(facecolor=fill, edgecolor=edge, linewidth=lw, linestyle=ls, zorder=z)
        if radius:
            p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={radius}",
                               **style)
        else:
            p = Rectangle((x, y), w, h, **style)
        self.ax.add_patch(p)
        return b

    def block(self, x, y, w, h, title, detail="", color=BLUE, *, fill=None):
        """An operator with a name and optional equation or shape."""
        b = self.box(x, y, w, h, fill or FILL.get(color, "#F3F6F9"),
                     edge=color, radius=3, z=3)
        cx, cy = b.center
        self.label(cx, cy - (5.5 if detail else 0), title, 8, bold=True, color=color, limit=w-4)
        if detail:
            self.label(cx, cy+5.5, detail, 7.5, limit=w-4)
        return b

    def arrow(self, *points, color=INK, lw=.95, dashed=False, radius=3, head=True,
              trim=1.3, z=5):
        """Route through explicit waypoints. Round turns without overshooting short legs."""
        p = np.asarray(points, float)
        if p.ndim != 2 or p.shape[1] != 2 or len(p) < 2 or not np.isfinite(p).all():
            raise ValueError("Provide two or more finite (x,y) ports")
        if np.any((p < 0) | (p > [self.width, self.height])):
            raise ValueError("Route outside the page")
        delta = np.diff(p, axis=0)
        lengths = np.linalg.norm(delta, axis=1)
        if (lengths == 0).any() or radius < 0 or trim < 0:
            raise ValueError("Use distinct ports and nonnegative trim and radius")
        unit = delta / lengths[:, None]
        vertices = [p[0] + unit[0] * min(trim, lengths[0]/4)]
        codes = [MplPath.MOVETO]
        for i in range(1, len(p)-1):
            r = min(radius, lengths[i-1]/3, lengths[i]/3)
            vertices.extend([p[i]-r*unit[i-1], p[i], p[i]+r*unit[i]])
            codes.extend([MplPath.LINETO, MplPath.CURVE3, MplPath.CURVE3])
        vertices.append(p[-1] - unit[-1] * min(trim, lengths[-1]/4))
        path = MplPath(vertices, codes + [MplPath.LINETO])
        style = dict(color=color, linewidth=lw, linestyle=(0, (3, 2)) if dashed else "-",
                     capstyle="round", joinstyle="round", zorder=z)
        if head:
            art = FancyArrowPatch(path=path, arrowstyle="-|>", mutation_scale=7.6, **style)
        else:
            art = PathPatch(path, fill=False, **style)
        self.ax.add_patch(art)
        return art

    def junction(self, x, y, symbol, r=8, color=INK):
        b = self.bounds(x-r, y-r, 2*r, 2*r)
        self.ax.add_patch(Circle((x, y), r, facecolor="white", edgecolor=color, lw=1, zorder=6))
        self.label(x, y, symbol, 10, bold=True, color=color)
        return b

    def tokens(self, x, y, w, h, colors, gap=1.4):
        """One ordered mark per token. Map values to colors before calling."""
        if not len(colors) or gap < 0 or w <= gap*(len(colors)-1):
            raise ValueError("Token strip is empty or too narrow")
        tw = (w + gap)/len(colors)-gap
        b = self.bounds(x, y, w, h)
        for i, color in enumerate(colors):
            self.box(x+i*(tw+gap), y, tw, h, color, radius=min(1.6, tw/4, h/4), z=3)
        return b

    def matrix(self, x, y, w, h, values, cmap, lo, hi, *, gap=.35, clip=False):
        """Vector heatmap. Share explicit limits across panels. Row zero is at the top."""
        a = np.asarray(values, float)
        if a.ndim != 2 or not a.size or not np.isfinite(a).all() or not lo < hi:
            raise ValueError("Matrix needs finite 2D data and ordered limits")
        if not clip and (a.min() < lo or a.max() > hi):
            raise ValueError("Matrix values outside display range. Set shared limits or disclose clipping.")
        b = self.bounds(x, y, w, h)
        dx, dy = w/a.shape[1], h/a.shape[0]
        if not 0 <= gap < min(dx, dy):
            raise ValueError("Choose smaller gaps or use image() for dense arrays")
        rgba = mpl.colormaps.get_cmap(cmap)(mpl.colors.Normalize(lo, hi, clip=True)(a))
        for i, j in np.ndindex(a.shape):
            self.box(x+j*dx+gap/2, y+i*dy+gap/2, dx-gap, dy-gap, rgba[i, j], z=4)
        return b

    def stack(self, x, y, w, h, n, *, color=BLUE, offset=2):
        """Draw schematic feature planes and return the full footprint."""
        if n < 1 or offset < 0:
            raise ValueError("Check stack depth and spacing")
        depth = (n-1)*offset
        b = self.bounds(x, y, w, h)
        for i in reversed(range(n)):
            self.box(x+i*offset, y+depth-i*offset, w-depth, h-depth,
                     FILL.get(color, "white"), edge=color, lw=.6, z=3)
        return b

    def image(self, x, y, w, h, rgb):
        """Place an actual RGB(A) sample at its original aspect ratio. No automatic crops."""
        a = np.asarray(rgb)
        if a.ndim != 3 or not a.size or a.shape[2] not in (3, 4) or not np.isfinite(a).all():
            raise ValueError("Provide a finite RGB or RGBA image")
        top = 255 if np.issubdtype(a.dtype, np.integer) else 1
        if a.min() < 0 or a.max() > top:
            raise ValueError("Use floats in [0,1] or integers in [0,255]")
        scale = min(w/a.shape[1], h/a.shape[0])
        ww, hh = scale*a.shape[1], scale*a.shape[0]
        x, y = x+(w-ww)/2, y+(h-hh)/2
        b = self.bounds(x, y, ww, hh)
        self.ax.imshow(a, extent=(x, x+ww, y+hh, y), aspect="auto", origin="upper", zorder=2)
        return b

    def plot(self, x, y, w, h):
        """Embed an axes in points. Allocate space outside this box for titles and ticks."""
        self.bounds(x, y, w, h)
        ax = self.fig.add_axes([x/self.width, 1-(y+h)/self.height, w/self.width, h/self.height])
        ax.spines[["top", "right"]].set_visible(False)
        for s in ax.spines.values():
            s.set(color=MUTED, linewidth=.65)
        ax.tick_params(labelsize=7.5, length=2.8, width=.6, colors=INK, pad=2)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#E0E7EC", lw=.5)
        return ax

    def check(self):
        """Check typeset canvas labels, not arbitrary line intersections or plot semantics."""
        canvas = FigureCanvasAgg(self.fig)
        canvas.draw()
        renderer = canvas.get_renderer()
        page = self.fig.bbox
        seen = []
        for art, limit in self._labels:
            rect = art.get_window_extent(renderer)
            name = art.get_text()
            if limit is not None and rect.width * 72/self.fig.dpi > limit:
                raise ValueError(f"Make room for {name!r} or shorten the label")
            if not (page.contains(rect.x0, rect.y0) and page.contains(rect.x1, rect.y1)):
                raise ValueError(f"Label outside page: {name!r}")
            if art.get_visible():
                for previous, other in seen:
                    if rect.overlaps(other):
                        raise ValueError(f"Labels overlap: {previous!r} and {name!r}")
                seen.append((name, rect))
        for ax in self.fig.axes[1:]:
            b = ax.get_tightbbox(renderer)
            if b and not (page.contains(b.x0, b.y0) and page.contains(b.x1, b.y1)):
                raise ValueError("Plot or tick labels extend outside the page")

    def save(self, stem):
        """Preflight, then export without tight-cropping the intended print dimensions."""
        self.check()
        stem = Path(stem)
        stem.parent.mkdir(parents=True, exist_ok=True)
        paths = []
        with mpl.rc_context({"savefig.bbox": None, "pdf.fonttype": 42, "svg.fonttype": "none",
                             "savefig.transparent": False, "savefig.facecolor": "white"}):
            for suffix in (".pdf", ".svg", ".png"):
                path = stem.with_suffix(suffix)
                self.fig.savefig(path, dpi=300)
                paths.append(path)
        return paths
