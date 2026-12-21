"""Named model components, depth cues, semantic ports and routing for PaperCanvas.

All sizes are points. Put content in nodes, enclose related nodes in a region,
connect named ports and save. Only registered nodes and links enter the audit.
See layered_grounding.py and temporal_pyramid.py for two complete compositions.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from io import BytesIO
import json
import math
import warnings
from pathlib import Path

import matplotlib as mpl
from matplotlib.colors import to_rgb
from matplotlib.patches import Circle, FancyArrowPatch, Polygon
from matplotlib.path import Path as Curve
import numpy as np

from check_svg import measure
from paper_canvas import PaperCanvas, Box, paper_fonts, BLUE

INK = "#24273A"
GRAY = "#505569"
SKY = "#4573A1"
MOSS = "#507C48"
IRIS = "#735696"
PINK = "#AC516D"
OCHRE = "#A96C1E"
JADE = "#1A7978"
PEACH = "#B45236"


def frozen(c, x, y, color=BLUE):
    """Vector snowflake for frozen weights, independent of emoji font support."""
    for angle in np.linspace(0, 2*np.pi, 6, endpoint=False):
        axis = np.array([np.cos(angle), np.sin(angle)])
        ortho = np.array([-axis[1], axis[0]])
        p = np.array([x, y])
        c.arrow(p, p+5*axis, trim=0, head=False, color=color, lw=.85)
        for side in (-1, 1):
            c.arrow(p+3*axis, p+4.4*axis+1.3*side*ortho, trim=0, head=False, color=color, lw=.7)


def flame(c, x, y):
    p = np.array([[-3, 3], [-4, .4], [-2, 1], [-1, -2], [-2, -5], [1, -3],
                  [2.4, 0], [3.7, -1.5], [4, 2], [2, 4], [-1, 4.5]])
    c.ax.add_patch(Polygon(p+[x, y], fc="#DE5B38", ec="none", zorder=5))
    c.ax.add_patch(Polygon([[x-1.6, y+3], [x, y-.7], [x+2, y+3.1], [x, y+4.5]],
                           fc="#FFDC78", ec="none", zorder=6))


def state_badge(c, x, y, frozen_state):
    if frozen_state:
        frozen(c, x, y, SKY)
    else:
        flame(c, x, y)


def blend(color, strength, base="white"):
    """Mix a role color into a light or dark ground."""
    return tuple(strength*np.array(to_rgb(color)) + (1-strength)*np.array(to_rgb(base)))


@dataclass
class Part:
    box: Box
    role: str
    label: str
    shape: tuple


def _overlap(a, b, tol=.02):
    return (min(a.x+a.w, b.x+b.w)-max(a.x, b.x) > tol and
            min(a.y+a.h, b.y+b.h)-max(a.y, b.y) > tol)


def _hits(vertices, box, inset=.25):
    """Segment vs. rectangle interiors, including very short or oblique crossings."""
    p = np.asarray(vertices, float)
    a, d = p[:-1], np.diff(p, axis=0)
    low = np.array([box.x, box.y])+inset
    high = np.array([box.x+box.w, box.y+box.h])-inset
    if np.any(high <= low):
        return False
    parallel = np.abs(d) < 1e-10
    valid = ~np.any(parallel & ((a < low) | (a > high)), axis=1)
    t0, t1 = (low-a)/np.where(parallel, 1, d), (high-a)/np.where(parallel, 1, d)
    enter = np.max(np.where(parallel, -np.inf, np.minimum(t0, t1)), axis=1)
    leave = np.min(np.where(parallel, np.inf, np.maximum(t0, t1)), axis=1)
    return bool(np.any(valid & (np.maximum(enter, 0) <= np.minimum(leave, 1))))


class Architecture(PaperCanvas):
    """Use a named graph for the flow and ordinary canvas marks inside a node."""
    def __init__(self, width=495, height=320, *, serif=True):
        fonts = paper_fonts()
        if serif:
            installed = {f.name for f in mpl.font_manager.fontManager.ttflist}
            fonts = [f for f in ("Times New Roman", "STIXGeneral", "DejaVu Serif")
                     if f in installed] + fonts
        super().__init__(width, height, fonts=fonts)
        self.parts = {}
        self.links = []
        self.model = {}
        self._paths = []

    def label(self, *args, **kwargs):
        if kwargs.pop("italic", False):
            kwargs["style"] = "italic"
        kwargs.setdefault("color", INK)
        kwargs.setdefault("math_fontfamily", "stix")
        return super().label(*args, **kwargs)

    def region(self, x, y, w, h, color, *, dashed=False, radius=6, tint=.10):
        return self.box(x, y, w, h, blend(color, tint), edge=blend(color, .76) if dashed else "none",
                        radius=radius, lw=.73, ls=(0, (3, 2.4)) if dashed else "-", z=.2)

    def _tile(self, x, y, w, h, color, *, depth=True, radius=2.4, tint=.25, lw=.55):
        """Vector surfaces stay editable, including the low-contrast lower bevel."""
        if depth:
            self.box(x+.65, y+1.15, w, h, blend(color, .17), radius=radius, z=1.5)
            self.box(x, y+.7, w, h, blend(color, .49), radius=radius, z=1.6)
        return self.box(x, y, w, h, blend(color, tint), edge=blend(color, .79),
                        radius=radius, lw=lw, z=2)

    def register(self, key, box, role="state", label="", shape=()):
        """Register a composite exactly once. Use symbolic dimensions when unknown."""
        if not isinstance(key, str) or not key or key in self.parts:
            raise ValueError(f"Missing or duplicate node: {key!r}")
        self.bounds(box.x, box.y, box.w, box.h)
        self.parts[key] = Part(box, role, label, tuple(shape))
        return box

    def layer(self, key, x, y, w, h, text, color, *, shape=(), size=8.5, depth=True,
              tint=.23, italic=False, radius=2.4, bold=True):
        b = self._tile(x, y, w, h, color, depth=depth, tint=tint, radius=radius)
        self.label(*b.center, text, size, bold=bold, style="italic" if italic else "normal",
                   limit=w-2.5)
        return self.register(key, b, "operator", text, shape)

    def merge(self, key, x, y, op="+", r=6, color=INK, *, shape=()):
        """An explicit mathematical junction, with matching shapes for + and ⊙."""
        b = self.junction(x, y, op, r=r, color=color)
        return self.register(key, b, "merge", op, shape)

    def dot(self, key, x, y, color=INK, *, shape=()):
        self.ax.add_patch(Circle((x, y), 1.45, facecolor=color, edgecolor="none", zorder=6))
        return self.register(key, Box(x-1, y-1, 2, 2), "branch", "", shape)

    def chips(self, x, y, width, height, colors, *, gap=1.5, depth=True):
        """An ordered strip with colored rims. Reuse hues for token provenance."""
        b = self.bounds(x, y, width, height)
        if not len(colors) or gap < 0:
            raise ValueError("Check token count or gaps")
        w = (width+gap)/len(colors)-gap
        if w <= 0:
            raise ValueError("Not enough space for tokens")
        for i, col in enumerate(colors):
            self._tile(x+i*(w+gap), y, w, height, col, radius=min(1.7, w/5, height/5),
                       depth=depth, tint=.38, lw=.45)
        return b

    def planes(self, x, y, w, h, colors, *, grid=(0, 0), slant=4, step=3):
        """Oblique feature planes with a grid on the front plane. Bounding box includes depth."""
        b = self.bounds(x, y, w, h)
        depth = step*(len(colors)-1)
        fw, fh = w-depth, h-slant
        if not len(colors) or min(fw, fh) <= 0 or min(slant, step) < 0:
            raise ValueError("Invalid feature stack")
        for i in reversed(range(len(colors))):
            left = x + step*i
            corners = [(left, y+slant), (left+fw, y), (left+fw, y+fh), (left, y+h)]
            self.ax.add_patch(Polygon(corners, facecolor=blend(colors[i], .29+.08*(i%2)),
                                      edgecolor=blend(colors[i], .8), lw=.5, zorder=3))
        rows, cols = grid
        for j in range(1, rows):
            v = y + fh*j/rows
            self.arrow((x, v+slant), (x+fw, v), head=False, lw=.38, color="white", trim=0)
        for j in range(1, cols):
            u, v = x + fw*j/cols, y+slant*(1-j/cols)
            self.arrow((u, v), (u, v+fh), head=False, lw=.38, color="white", trim=0)
        return b

    def spark(self, x, y, w, h, values, color, limits, *, fill=True, lw=.8):
        """A trace with explicit limits. Reuse limits for all comparable traces."""
        b = self.bounds(x, y, w, h)
        v = np.asarray(values, float)
        lo, hi = limits
        if (v.ndim != 1 or len(v) < 2 or not np.isfinite(v).all() or
                not np.isfinite(limits).all() or not lo < hi or v.min() < lo or v.max() > hi):
            raise ValueError("Trace needs a finite vector within the stated range")
        xx = np.linspace(x, x+w, len(v))
        yy = y + h*(hi-v)/(hi-lo)
        if fill:
            self.ax.fill_between(xx, yy, y+h, color=blend(color, .16), lw=0, zorder=3)
        self.ax.plot(xx, yy, lw=lw, color=color, zorder=4, solid_capstyle="round")
        return b

    def link(self, source, target, sides="ew", *, at=(.5, .5), via=(), curve=False,
             color=INK, kind="forward", head=True, lw=.82, stop_gradient=False, stop_at=.5):
        """Two port letters refer to source and destination. Use via for reserved lanes."""
        if kind not in {"forward", "feedback", "training", "detached"}:
            raise ValueError(f"Unknown link kind {kind!r}")
        if len(sides) != 2 or any(s not in "nsew" for s in sides) or len(at) != 2:
            raise ValueError("Specify two ports and two port fractions")
        a, b = self.parts[source], self.parts[target]
        start, end = a.box.port(sides[0], at[0]), b.box.port(sides[1], at[1])
        stop_gradient = stop_gradient or kind == "detached"
        dashed = kind == "training"
        if curve:
            if via:
                raise ValueError("Use either a smooth link or explicit waypoints")
            v = {"e": (1, 0), "w": (-1, 0), "s": (0, 1), "n": (0, -1)}
            p, q = np.array(start), np.array(end)
            u1, u2 = np.array(v[sides[0]]), np.array(v[sides[1]])
            if np.dot(q-p, u1) <= 0 or np.dot(p-q, u2) <= 0:
                raise ValueError(f"Ports face away from curve: {source} -> {target}")
            d = .51 * min(np.dot(q-p, u1), np.dot(p-q, u2))
            cp = np.array([p, p+d*u1, q+d*u2, q])
            path = Curve(cp, [Curve.MOVETO]+[Curve.CURVE4]*3)
            art = FancyArrowPatch(path=path, arrowstyle="-|>" if head else "-", color=color,
                                  lw=lw, mutation_scale=7, linestyle="--" if dashed else "-", zorder=5)
            self.ax.add_patch(art)
            t = np.linspace(0, 1, 41)[:, None]
            trace = (1-t)**3*p + 3*t*(1-t)**2*cp[1] + 3*t*t*(1-t)*cp[2] + t**3*q
        else:
            trace = [start, *via, end]
            self.arrow(*trace, color=color, head=head, lw=lw, dashed=dashed, trim=.6)
        trace = np.asarray(trace, dtype=float)
        if stop_gradient:
            # A double bar is independent of forward/feedback/training style.
            if not 0 < stop_at < 1:
                raise ValueError("Place the gradient stop inside the edge")
            segments = np.diff(trace, axis=0)
            lengths = np.linalg.norm(segments, axis=1)
            cumulative = np.cumsum(lengths)
            pos = stop_at*cumulative[-1]
            j = min(int(np.searchsorted(cumulative, pos)), len(lengths)-1)
            if min(pos, cumulative[-1]-pos) < 7 or (not curve and
                    min(abs(cumulative-pos)) < 5):
                raise ValueError("Move stop_at away from a bend or arrowhead")
            u = segments[j]/lengths[j]
            p = trace[j+1] + u*(pos-cumulative[j])
            normal = 4*np.array([-u[1], u[0]])
            for mid in [p-1.6*u, p+1.6*u]:
                self.arrow(mid-normal, mid+normal, head=False, trim=0, color=color, lw=1.3, z=8)
        self._paths.append(trace)
        self.links.append(dict(source=source, target=target, sides=sides, fractions=at,
                               kind=kind, via=via, curve=curve, head=head, color=color,
                               stop_gradient=stop_gradient, stop_at=stop_at if stop_gradient else None))

    def require(self, *edges):
        """Check indispensable directed edges, optionally including the edge kind."""
        for edge in edges:
            if len(edge) not in (2, 3):
                raise ValueError("Give (source, target) or (source, target, kind)")
            if not any((e["source"], e["target"], e["kind"])[:len(edge)] == tuple(edge)
                       for e in self.links):
                raise ValueError(f"Missing required path segment: {edge}")

    def check(self):
        super().check()
        for key, part in self.parts.items():
            for other, p in self.parts.items():
                if key < other and _overlap(part.box, p.box):
                    raise ValueError(f"Nodes overlap: {key}, {other}")
            if part.role == "merge":
                inputs = [self.parts[e["source"]] for e in self.links if e["target"] == key]
                if len(inputs) < 2:
                    raise ValueError(f"Missing operands for {key}")
                shapes = {p.shape for p in [part, *inputs] if p.shape}
                if part.label in ("+", "⊙") and len(shapes) > 1:
                    raise ValueError(f"Incompatible shapes at {key}: {shapes}. Show projection or broadcast.")
        renderer = self.fig.canvas.get_renderer()
        labels = []
        for artist, _ in self._labels:
            b = artist.get_window_extent(renderer).transformed(self.ax.transData.inverted())
            # The canvas y axis is inverted, so the transformed bbox has negative height.
            labels.append((artist.get_text(), Box(b.xmin, b.ymin, b.xmax-b.xmin, b.ymax-b.ymin)))
        for edge, trace in zip(self.links, self._paths):
            a, b = edge["source"], edge["target"]
            left, top = np.min(trace, axis=0)
            w, h = np.ptp(trace, axis=0)
            bound = Box(left-.05, top-.05, w+.1, h+.1)
            for key, p in self.parts.items():
                if key not in (a, b) and _overlap(bound, p.box) and _hits(trace, p.box):
                    raise ValueError(f"Route {a} -> {b} crosses {key}")
            for name, rect in labels:
                if _overlap(bound, rect) and _hits(trace, rect):
                    raise ValueError(f"Route {a} -> {b} crosses label {name!r}")

    def save(self, stem, *, placed_width=None):
        """Inspect typeset math too. Override the print width in inches when resizing."""
        width = self.width/72 if placed_width is None else placed_width
        if not math.isfinite(width) or width <= 0:
            raise ValueError("Invalid placement width")
        with mpl.rc_context({"savefig.bbox": None, "svg.fonttype": "none"}):
            preview = BytesIO()
            self.fig.savefig(preview, format="svg", dpi=300)
            preview.seek(0)
            sizes, skipped = measure(preview, width)
        if skipped:
            warnings.warn(f"Inspect {skipped} unmeasured SVG text runs manually")
        if sizes and min(sizes)[0] < self.min_pt-1e-6:
            size, sample = min(sizes)
            raise ValueError(f"Typeset text {sample!r} is {size:.2f} pt at {width:g} inches. "
                             f"Reflow to keep subscripts and labels at least {self.min_pt:g} pt.")
        path = Path(stem).with_suffix(".json")
        graph = dict(width_pt=self.width, height_pt=self.height, placed_width_in=width,
                     model=self.model, nodes={k: asdict(p) for k, p in self.parts.items()},
                     edges=self.links)
        record = json.dumps(graph, indent=2, ensure_ascii=False, allow_nan=False)
        paths = super().save(stem)
        path.write_text(record+"\n", encoding="utf-8")
        return paths+[path]
