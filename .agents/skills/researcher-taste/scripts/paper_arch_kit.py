#!/usr/bin/env python3
"""
paper_arch_kit.py — LaTeX-grade Serif + STIX Math architecture & mechanism diagram engine.

Distilled directly from published NeurIPS / ICML / CVPR Oral visual grammar:
  - True Times/STIX serif typography and native LaTeX mathtext inside every box & arrow.
  - Hairline print rules (0.65–1.0 pt), borderless or hairline soft pastel blocks.
  - Stacked translucent feature slabs (H, Z), evolving matrix grids, gradient latent bars.
  - Dual paper-standard stop-gradient glyphs: dashed cross-sg ('--×-- sg') & circle-slash ('⊘').
  - Seamless embedding of live Matplotlib mathematical phase diagrams / micro-plots.

CLI Usage:
    uv run --with matplotlib --with numpy paper_arch_kit.py --demo --outdir ./demo_figs
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch, Polygon, Rectangle
import numpy as np

__all__ = [
    "PAPER_PALETTE",
    "PAPER_BOX_STYLES",
    "apply_paper_serif_style",
    "ArchNode",
    "ArchCanvas",
    "build_sadl_mechanism_demo",
    "build_looped_flow_demo",
    "build_wavelet_pipeline_demo",
    "build_sadl_overview_demo",
]

PAPER_PALETTE: Dict[str, str] = {
    "ice_blue": "#BCE3FA",
    "ice_blue_deep": "#3E86C6",
    "ice_blue_text": "#163A5F",
    "rose_pink": "#FAD4DC",
    "rose_deep": "#CF4B65",
    "rose_text": "#6E1E32",
    "sage_tint": "#E1F2E6",
    "sage_deep": "#3B8754",
    "sage_text": "#1E5631",
    "cream": "#F7F1D5",
    "cream_edge": "#B89F5D",
    "slate_soft": "#EBEEF2",
    "slate_edge": "#4A5568",
    "ink": "#1F2937",
    "muted": "#64748B",
    "grid": "#DCE2EA",
    "navy": "#1B4F72",
}

PAPER_BOX_STYLES: Dict[str, Dict[str, object]] = {
    "ice_blue":   {"fill": "#B9E3FB", "edge": "#79BCE6", "text": "#163A5F", "sub": "#2C5E8A"},
    "ice_soft":   {"fill": "#D8EFFD", "edge": "#97CAF0", "text": "#163A5F", "sub": "#3B6E99"},
    "rose_pink":  {"fill": "#FCD3DD", "edge": "#EFA6B8", "text": "#6E1E32", "sub": "#9C334D"},
    "rose_soft":  {"fill": "#FDE6EC", "edge": "#F2BAC8", "text": "#6E1E32", "sub": "#A1485F"},
    "sage_tint":  {"fill": "#DFF2E4", "edge": "#9AD0AA", "text": "#1E5631", "sub": "#35754A"},
    "cream":      {"fill": "#F7F1D5", "edge": "#C2A968", "text": "#4A3B12", "sub": "#6E5A23"},
    "slate_soft": {"fill": "#EAECEF", "edge": "#4B5563", "text": "#1F2937", "sub": "#4B5563"},
    "white":      {"fill": "#FFFFFF", "edge": "#CBD5E1", "text": "#1F2937", "sub": "#64748B"},
}


def apply_paper_serif_style(base_font_size: float = 8.6) -> None:
    """Configure Matplotlib to match authentic LaTeX / NeurIPS / ICML serif + STIX typography."""
    mpl.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": base_font_size,
        "axes.titlesize": base_font_size + 0.4,
        "axes.labelsize": base_font_size,
        "axes.edgecolor": PAPER_PALETTE["ink"],
        "axes.linewidth": 0.65,
        "axes.labelcolor": PAPER_PALETTE["ink"],
        "xtick.labelsize": base_font_size - 1.1,
        "ytick.labelsize": base_font_size - 1.1,
        "xtick.color": PAPER_PALETTE["ink"],
        "ytick.color": PAPER_PALETTE["ink"],
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.4,
        "ytick.major.size": 2.4,
        "grid.color": PAPER_PALETTE["grid"],
        "grid.linewidth": 0.5,
        "grid.linestyle": "-",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.dpi": 300,
        "savefig.facecolor": "white",
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.05,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    })


@dataclass(frozen=True)
class ArchNode:
    x: float
    y: float
    w: float
    h: float

    @property
    def cx(self) -> float:
        return self.x + 0.5 * self.w

    @property
    def cy(self) -> float:
        return self.y + 0.5 * self.h

    @property
    def n(self) -> Tuple[float, float]:
        return (self.cx, self.y + self.h)

    @property
    def s(self) -> Tuple[float, float]:
        return (self.cx, self.y)

    @property
    def w_pt(self) -> Tuple[float, float]:
        return (self.x, self.cy)

    @property
    def e(self) -> Tuple[float, float]:
        return (self.x + self.w, self.cy)

    def port(self, side: str, frac: float = 0.5) -> Tuple[float, float]:
        side = side.lower()
        if side == "n":
            return (self.x + frac * self.w, self.y + self.h)
        if side == "s":
            return (self.x + frac * self.w, self.y)
        if side == "w":
            return (self.x, self.y + frac * self.h)
        if side == "e":
            return (self.x + self.w, self.y + frac * self.h)
        raise ValueError(f"Unknown side: {side}")


class ArchCanvas:
    """Coordinate-exact vector diagram canvas inside a Matplotlib Axes with full STIX math."""

    def __init__(self, ax: plt.Axes, width: float, height: float) -> None:
        self.ax = ax
        self.width = width
        self.height = height
        ax.set_xlim(0, width)
        ax.set_ylim(0, height)
        ax.set_aspect("equal")
        ax.axis("off")

    def add_math_box(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        title: str = "",
        eq: str = "",
        ref: str = "",
        style: str = "ice_blue",
        border: bool = False,
        lw: float = 0.85,
        rx: float = 0.14,
        title_size: float = 8.4,
        eq_size: float = 8.5,
        ref_size: float = 6.9,
        zorder: int = 3,
    ) -> ArchNode:
        """Crisp borderless or hairline-bordered rounded block with bold title + STIX math + Eq ref."""
        st = PAPER_BOX_STYLES[style]
        ec = str(st["edge"]) if border else "none"
        patch = FancyBboxPatch(
            (x, y), w, h,
            boxstyle=f"round,pad=0,rounding_size={rx}",
            facecolor=str(st["fill"]),
            edgecolor=ec,
            linewidth=lw if border else 0.0,
            zorder=zorder,
        )
        self.ax.add_patch(patch)

        cx = x + 0.5 * w
        lines = sum([bool(title), bool(eq), bool(ref)])
        if lines == 3:
            self.ax.text(cx, y + h * 0.76, title, ha="center", va="center", fontsize=title_size, fontweight="bold", color=str(st["text"]), zorder=zorder + 1)
            self.ax.text(cx, y + h * 0.45, eq, ha="center", va="center", fontsize=eq_size, color=str(st["text"]), zorder=zorder + 1)
            self.ax.text(cx, y + h * 0.16, ref, ha="center", va="center", fontsize=ref_size, color=str(st["sub"]), zorder=zorder + 1)
        elif lines == 2:
            if eq:
                self.ax.text(cx, y + h * 0.67, title, ha="center", va="center", fontsize=title_size, fontweight="bold", color=str(st["text"]), zorder=zorder + 1)
                self.ax.text(cx, y + h * 0.30, eq, ha="center", va="center", fontsize=eq_size, color=str(st["text"]), zorder=zorder + 1)
            else:
                self.ax.text(cx, y + h * 0.64, title, ha="center", va="center", fontsize=title_size, fontweight="bold", color=str(st["text"]), zorder=zorder + 1)
                self.ax.text(cx, y + h * 0.28, ref, ha="center", va="center", fontsize=ref_size, color=str(st["sub"]), zorder=zorder + 1)
        elif title:
            self.ax.text(cx, y + 0.5 * h, title, ha="center", va="center", fontsize=title_size, fontweight="bold", color=str(st["text"]), zorder=zorder + 1)
        elif eq:
            self.ax.text(cx, y + 0.5 * h, eq, ha="center", va="center", fontsize=eq_size, color=str(st["text"]), zorder=zorder + 1)

        return ArchNode(x, y, w, h)

    def add_tensor_slabs(
        self,
        x: float,
        y: float,
        w: float = 0.28,
        h: float = 0.85,
        count: int = 5,
        dx: float = 0.085,
        dy: float = 0.085,
        face: str = "#9ED4F5",
        edge: str = "#3E86C6",
        label: str = "",
        label_dx: float = -0.34,
        label_size: float = 11.5,
    ) -> ArchNode:
        """Stacked translucent feature slabs (SADL H/Z style)."""
        for i in range(count - 1, -1, -1):
            alpha = 0.55 + 0.40 * ((count - i) / count)
            self.ax.add_patch(Rectangle(
                (x + i * dx, y + i * dy), w, h,
                facecolor=face, edgecolor=edge, linewidth=0.55, alpha=alpha, zorder=2 + (count - i) * 0.1,
            ))
        tot_w = w + (count - 1) * dx
        tot_h = h + (count - 1) * dy
        if label:
            self.ax.text(
                x + label_dx, y + 0.5 * tot_h, label,
                ha="right", va="center", fontsize=label_size, color=PAPER_PALETTE["ink"], zorder=5,
            )
        return ArchNode(x, y, tot_w, tot_h)

    def add_gradient_state_bar(
        self,
        x: float,
        y: float,
        w: float = 0.14,
        h: float = 0.82,
        cmap: str = "Purples",
        vmin: float = 0.18,
        vmax: float = 0.72,
        edge: str = "#374151",
    ) -> ArchNode:
        """Vertical gradient-filled recurrent latent state bar z (Looped Flows style)."""
        grad = np.linspace(vmax, vmin, 64).reshape(-1, 1)
        self.ax.imshow(
            grad, extent=[x, x + w, y, y + h], origin="lower",
            cmap=cmap, vmin=0.0, vmax=1.0, aspect="auto", zorder=3, interpolation="bilinear",
        )
        self.ax.add_patch(Rectangle((x, y), w, h, facecolor="none", edgecolor=edge, linewidth=0.75, zorder=4))
        return ArchNode(x, y, w, h)

    def add_matrix_grid(
        self,
        x: float,
        y: float,
        size: float,
        mat: np.ndarray,
        cmap: str = "Purples",
        edge: str = "#4B5563",
        lw: float = 0.65,
        bg_card: bool = False,
        bg_label: str = "",
        vmin: float = 0.0,
        vmax: float = 1.0,
    ) -> ArchNode:
        """Draw a crisp evolving N×N matrix heatmap directly inside the architecture diagram."""
        if bg_card:
            off = size * 0.14
            self.ax.add_patch(Rectangle(
                (x + off, y - off * 0.8), size, size,
                facecolor="#F3F4F6", edgecolor="#9CA3AF", linewidth=0.55, zorder=1.5,
            ))
            if bg_label:
                self.ax.text(
                    x + size + off + 0.06, y - off * 0.55, bg_label,
                    ha="left", va="bottom", fontsize=7.6, fontweight="bold", color="#9CA3AF", zorder=2,
                )
        self.ax.imshow(
            mat, extent=[x, x + size, y, y + size], origin="upper",
            cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto", interpolation="nearest", zorder=3,
        )
        # Hairline cell borders
        nr, nc = mat.shape
        dx, dy = size / nc, size / nr
        for r in range(1, nr):
            self.ax.plot([x, x + size], [y + r * dy, y + r * dy], color="#FFFFFF", lw=0.35, alpha=0.65, zorder=3.5)
        for c in range(1, nc):
            self.ax.plot([x + c * dx, x + c * dx], [y, y + size], color="#FFFFFF", lw=0.35, alpha=0.65, zorder=3.5)
        self.ax.add_patch(Rectangle((x, y), size, size, facecolor="none", edgecolor=edge, linewidth=lw, zorder=4))
        return ArchNode(x, y, size, size)

    def add_stop_grad_circle(self, cx: float, cy: float, r: float = 0.10, color: str = "#1F2937") -> None:
        """Crisp circle-slash stop-gradient glyph (⊘, Looped Flows Fig. 2 style)."""
        self.ax.add_patch(Circle((cx, cy), r, facecolor="white", edgecolor=color, linewidth=0.85, zorder=6))
        d = r * 0.68
        self.ax.plot([cx - d, cx + d], [cy - d, cy + d], color=color, linewidth=0.85, zorder=7)

    def add_arrow(
        self,
        p1: Tuple[float, float],
        p2: Tuple[float, float],
        route: str = "straight",
        mid_ratio: float = 0.5,
        color: str = "#3E86C6",
        lw: float = 0.9,
        ls: str = "-",
        stop_grad: Optional[str] = None,  # None | "cross" | "circle"
        sg_pos: Optional[Tuple[float, float]] = None,
        sg_text: str = "sg",
        sg_offset: Tuple[float, float] = (0.0, -0.17),
        label: str = "",
        label_offset: Tuple[float, float] = (0.0, 0.14),
        label_size: float = 8.4,
        head_scale: float = 8.0,
        arrow: bool = True,
        zorder: int = 2.5,
    ) -> None:
        """Draw hairline orthogonal/straight arrow with optional stop-gradient glyph."""
        x1, y1 = p1
        x2, y2 = p2
        if route == "straight":
            pts = [(x1, y1), (x2, y2)]
            mx, my = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
        elif route == "hv":
            pts = [(x1, y1), (x2, y1), (x2, y2)]
            mx, my = 0.5 * (x1 + x2), y1
        elif route == "vh":
            pts = [(x1, y1), (x1, y2), (x2, y2)]
            mx, my = x1, 0.5 * (y1 + y2)
        elif route == "hvh":
            xm = x1 + mid_ratio * (x2 - x1)
            pts = [(x1, y1), (xm, y1), (xm, y2), (x2, y2)]
            mx, my = xm, 0.5 * (y1 + y2)
        elif route == "vhv":
            ym = y1 + mid_ratio * (y2 - y1)
            pts = [(x1, y1), (x1, ym), (x2, ym), (x2, y2)]
            mx, my = 0.5 * (x1 + x2), ym
        else:
            raise ValueError(f"Unknown route: {route}")

        # Draw polyline segments up to last segment
        if len(pts) > 2:
            xs, ys = zip(*pts[:-1])
            self.ax.plot(xs, ys, color=color, lw=lw, ls=ls, solid_capstyle="round", solid_joinstyle="round", zorder=zorder)
        if arrow:
            self.ax.annotate(
                "", xy=pts[-1], xytext=pts[-2],
                arrowprops=dict(
                    arrowstyle="-|>", color=color, lw=lw, ls=ls,
                    mutation_scale=head_scale, shrinkA=0, shrinkB=0,
                ),
                zorder=zorder,
            )
        else:
            self.ax.plot([pts[-2][0], pts[-1][0]], [pts[-2][1], pts[-1][1]], color=color, lw=lw, ls=ls, zorder=zorder)

        gx, gy = sg_pos if sg_pos is not None else (mx, my)
        if stop_grad == "cross":
            self.ax.add_patch(Rectangle((gx - 0.11, gy - 0.11), 0.22, 0.22, facecolor="white", edgecolor="none", zorder=5))
            self.ax.text(gx, gy, r"$\times$", ha="center", va="center", fontsize=8.8, color=PAPER_PALETTE["muted"], zorder=6)
            if sg_text:
                self.ax.text(gx + sg_offset[0], gy + sg_offset[1], sg_text, ha="center", va="center", fontsize=6.6, color=PAPER_PALETTE["muted"], zorder=6)
        elif stop_grad == "circle":
            self.add_stop_grad_circle(gx, gy, r=0.105, color=color)

        if label:
            self.ax.text(mx + label_offset[0], my + label_offset[1], label, ha="center", va="center", fontsize=label_size, color=PAPER_PALETTE["ink"], zorder=6)

    def add_dashed_column(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        title: str,
        edge: str = "#3B6E5C",
        title_color: str = "#2F5B4A",
        fill: str = "#FFFFFF",
        rx: float = 0.22,
        lw: float = 1.15,
        title_size: float = 9.0,
    ) -> ArchNode:
        """Tall rounded dashed-border stage column (Wavelet Video style)."""
        self.ax.add_patch(FancyBboxPatch(
            (x, y), w, h,
            boxstyle=f"round,pad=0,rounding_size={rx}",
            facecolor=fill, edgecolor=edge, linewidth=lw,
            linestyle=(0, (5, 3)), zorder=0.5,
        ))
        self.ax.text(
            x + 0.5 * w, y + h - 0.34, title,
            ha="center", va="center", fontsize=title_size,
            fontweight="bold", style="italic", color=title_color, linespacing=1.18, zorder=2,
        )
        return ArchNode(x, y, w, h)

    def add_eq_pill(
        self,
        x: float,
        y: float,
        w: float = 0.66,
        h: float = 0.26,
        text: str = "eq. (3)",
        face: str = "#FEF7E6",
        edge: str = "#475569",
        lw: float = 0.72,
        fontsize: float = 6.9,
    ) -> ArchNode:
        """Compact rounded equation reference badge."""
        self.ax.add_patch(FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0,rounding_size=0.06",
            facecolor=face, edgecolor=edge, linewidth=lw, zorder=4,
        ))
        self.ax.text(x + 0.5 * w, y + 0.5 * h, text, ha="center", va="center", fontsize=fontsize, fontweight="bold", color="#1F2937", zorder=5)
        return ArchNode(x, y, w, h)

    def add_mini_waveform(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        xs: np.ndarray,
        ys: np.ndarray,
        color: str = "#3E86C6",
        fill_pos: Optional[str] = "#CBE6F8",
        fill_neg: Optional[str] = None,
        baseline: Optional[float] = 0.0,
        lw: float = 0.85,
        peaks: Optional[Sequence[int]] = None,
        frame: bool = False,
        axes_l: bool = False,
    ) -> ArchNode:
        """Embed a real continuous signal/wavelet waveform inside an architecture diagram."""
        xn = (xs - float(np.min(xs))) / max(float(np.max(xs) - np.min(xs)), 1e-9)
        y_min = float(min(np.min(ys), baseline if baseline is not None else np.min(ys)))
        y_max = float(max(np.max(ys), baseline if baseline is not None else np.max(ys)))
        yr = max(y_max - y_min, 1e-9)
        px = x + xn * w
        py = y + ((ys - y_min) / yr) * h
        if frame:
            self.ax.add_patch(Rectangle((x, y), w, h, facecolor="#FFFFFF", edgecolor="#CBD5E1", linewidth=0.55, zorder=1.5))
        if axes_l:
            self.ax.plot([x, x, x + w], [y + h, y, y], color="#334155", lw=0.65, zorder=2.5)
        if baseline is not None:
            by = y + ((baseline - y_min) / yr) * h
            self.ax.plot([x, x + w], [by, by], color="#94A3B8", lw=0.45, ls=":", zorder=2)
            if fill_pos is not None:
                self.ax.fill_between(px, by, np.maximum(py, by), color=fill_pos, alpha=0.65, linewidth=0, zorder=2)
            if fill_neg is not None:
                self.ax.fill_between(px, by, np.minimum(py, by), color=fill_neg, alpha=0.55, linewidth=0, zorder=2)
        self.ax.plot(px, py, color=color, lw=lw, zorder=3)
        if peaks:
            for pi in peaks:
                self.ax.plot([px[pi], px[pi]], [y, py[pi]], color="#C0392B", lw=1.0, zorder=4)
                self.ax.scatter([px[pi]], [py[pi]], s=18, marker="^", color="#334155", edgecolor="white", linewidth=0.35, zorder=5)
        return ArchNode(x, y, w, h)

    def add_distribution_circle(
        self,
        cx: float,
        cy: float,
        r: float = 0.42,
        kind: str = "gaussian",
        label: str = "",
        color: str = "#3E86C6",
    ) -> None:
        """Crisp circular manifold geometry icon (Gaussian, Ring, Glyph — SADL Fig. 1 style)."""
        self.ax.add_patch(Circle((cx, cy), r, facecolor="#FFFFFF", edgecolor="#60A5FA", linewidth=0.95, zorder=2))
        rng = np.random.default_rng({"gaussian": 3, "ring": 5, "glyph": 9}.get(kind, 1))
        if kind == "gaussian":
            pts = rng.normal(0, 0.36 * r, size=(24, 2))
            pts = pts[np.linalg.norm(pts, axis=1) < 0.78 * r]
            xs, ys = cx + pts[:, 0], cy + pts[:, 1]
        elif kind == "ring":
            th = np.linspace(0, 2 * np.pi, 18, endpoint=False)
            xs = cx + 0.66 * r * np.cos(th)
            ys = cy + 0.66 * r * np.sin(th)
        elif kind == "glyph":
            # Crisp 'J'-shaped manifold curve of hollow dots
            t1 = np.linspace(0.55, -0.22, 8)
            x1, y1 = np.full_like(t1, 0.25 * r), t1 * r
            th = np.linspace(0, -np.pi, 7)
            x2, y2 = -0.05 * r + 0.30 * r * np.cos(th), -0.22 * r + 0.30 * r * np.sin(th)
            x3, y3 = np.linspace(-0.08 * r, 0.50 * r, 5), np.full(5, 0.55 * r)
            xs = cx + np.concatenate([x1, x2, x3])
            ys = cy + np.concatenate([y1, y2, y3])
        else:
            xs, ys = np.array([cx]), np.array([cy])
        self.ax.scatter(xs, ys, s=11, facecolor="#DCEEFF", edgecolor=color, linewidth=0.75, zorder=3)
        if label:
            self.ax.text(cx, cy - r - 0.16, label, ha="center", va="center", fontsize=6.9, color="#334155")

    def add_chevron_connector(
        self,
        cx: float,
        cy: float,
        w: float = 0.26,
        h: float = 0.20,
        face: str = "#F1F5F9",
        edge: str = "#334155",
    ) -> None:
        """Compact crisp block arrow connector between vertical columns."""
        pts = [
            (cx - 0.5 * w, cy - 0.28 * h),
            (cx + 0.08 * w, cy - 0.28 * h),
            (cx + 0.08 * w, cy - 0.5 * h),
            (cx + 0.5 * w, cy),
            (cx + 0.08 * w, cy + 0.5 * h),
            (cx + 0.08 * w, cy + 0.28 * h),
            (cx - 0.5 * w, cy + 0.28 * h),
        ]
        self.ax.add_patch(Polygon(pts, closed=True, facecolor=face, edgecolor=edge, linewidth=0.75, zorder=4))


# =============================================================================
# Flagship Showcase 1: SADL Fig. 2 — Demand–Supply Mechanism + Live Phase Plot
# =============================================================================

def build_sadl_mechanism_demo(save_stem: Optional[Path] = None) -> plt.Figure:
    """Museum-grade serif/STIX mechanism diagram inspired by SADL Fig. 2."""
    apply_paper_serif_style(base_font_size=8.6)
    fig = plt.figure(figsize=(8.6, 3.85))
    ax_main = fig.add_axes([0.01, 0.02, 0.98, 0.96])
    cv = ArchCanvas(ax_main, width=12.4, height=5.55)

    # Panel headers
    ax_main.text(0.28, 5.18, r"(a) Forward readout and backward of $\mathcal{S}$", ha="left", va="center", fontsize=9.8, fontweight="bold", color=PAPER_PALETTE["ink"])
    ax_main.text(8.98, 5.18, r"(b) Three regimes at fixed demand", ha="left", va="center", fontsize=9.8, fontweight="bold", color=PAPER_PALETTE["ink"])

    # Subtle top micro-legend for panel (a)
    cv.add_arrow((0.85, 4.76), (1.35, 4.76), color="#6B98C4", lw=0.85, head_scale=6.8)
    ax_main.text(1.45, 4.76, "Forward values", ha="left", va="center", fontsize=7.0, color=PAPER_PALETTE["muted"])
    cv.add_arrow((2.98, 4.76), (3.48, 4.76), color="#475569", lw=0.85, ls=(0, (3, 2)), head_scale=6.8)
    ax_main.text(3.58, 4.76, r"$\mathcal{S}$ gradient", ha="left", va="center", fontsize=7.0, color=PAPER_PALETTE["muted"])
    cv.add_arrow((5.18, 4.76), (4.68, 4.76), color="#64748B", lw=0.85, ls=(0, (3, 2)), stop_grad="cross", sg_text="sg", sg_offset=(0.0, -0.17), head_scale=6.8)
    ax_main.text(5.30, 4.76, "Stop-gradient", ha="left", va="center", fontsize=7.0, color=PAPER_PALETTE["muted"])

    # Feature slabs H and Z on the left
    slabs_h = cv.add_tensor_slabs(0.70, 3.05, w=0.28, h=0.82, count=5, dx=0.075, dy=0.075, face="#A4D6F6", edge="#3E86C6", label=r"$H$", label_dx=-0.18, label_size=12.5)
    slabs_z = cv.add_tensor_slabs(0.70, 1.48, w=0.28, h=0.82, count=5, dx=0.075, dy=0.075, face="#F8BAC8", edge="#CF4B65", label=r"$Z$", label_dx=-0.18, label_size=12.5)

    # Supply branch (ice blue borderless blocks)
    b_exc = cv.add_math_box(2.05, 3.74, 2.28, 0.74, "Excitation", r"$k_{\mathrm{exc}} = F_{\mathrm{exc}}(H)$", "Eq. (3)", style="ice_blue")
    b_tr  = cv.add_math_box(2.05, 2.74, 2.28, 0.74, "Transmission", r"$k_{\mathrm{tr}} = F_{\mathrm{tr}}(H,\mathrm{sg}(Z))$", "Eqs. (4)–(5)", style="ice_blue")
    b_sup = cv.add_math_box(4.78, 3.24, 1.88, 0.74, "Supply capacity", r"$k = \min\{k_{\mathrm{exc}},\, k_{\mathrm{tr}}\}$", "Eq. (8)", style="ice_blue")
    b_reg_s = cv.add_math_box(7.08, 2.40, 1.56, 0.88, "Supply Regularizer", r"$\mathcal{S}$", "Eq. (9)", style="ice_blue", title_size=8.0, eq_size=12.5)

    # Demand branch (rose pink borderless blocks)
    b_qreg = cv.add_math_box(2.05, 1.66, 2.28, 0.74, "Regularizer satisfaction", r"$q_{\mathrm{reg}} = F_{\mathrm{reg}}(\mathrm{sg}(Z))$", "Eq. (6)", style="rose_pink")
    b_qexc = cv.add_math_box(2.05, 0.68, 2.28, 0.74, "Endpoint excitation", r"$q_{\mathrm{exc}} = F_{\mathrm{exc}}(\mathrm{sg}(Z))$", "Eq. (3)", style="rose_pink")
    b_dem  = cv.add_math_box(4.78, 1.18, 1.88, 0.74, "Demand capacity", r"$q = \sqrt{q_{\mathrm{reg}}\, q_{\mathrm{exc}}}$", "Eq. (7)", style="rose_pink")
    ax_main.text(b_dem.cx, 1.00, "Fixed in this backward pass", ha="center", va="center", fontsize=6.4, color="#9C334D")

    # Forward blue arrows (H -> Excitation, Transmission -> Supply -> S)
    cv.add_arrow((slabs_h.x + slabs_h.w + 0.05, 3.60), (2.02, 4.11), route="hvh", mid_ratio=0.52, color="#4A90C2", lw=0.9)
    cv.add_arrow((slabs_h.x + slabs_h.w + 0.05, 3.60), (2.02, 3.16), route="hvh", mid_ratio=0.52, color="#4A90C2", lw=0.9)
    cv.add_arrow(b_exc.e, (b_sup.x - 0.02, b_sup.cy + 0.14), route="hvh", mid_ratio=0.5, color="#4A90C2", lw=0.9)
    cv.add_arrow(b_tr.e,  (b_sup.x - 0.02, b_sup.cy - 0.14), route="hvh", mid_ratio=0.5, color="#4A90C2", lw=0.9)
    cv.add_arrow(b_sup.e, (b_reg_s.x - 0.02, b_reg_s.cy + 0.18), route="hv", color="#4A90C2", lw=0.9, label=r"$k$", label_offset=(0.0, 0.16))

    # Forward rose arrows (Z -> q_reg, q_exc -> Demand -> S with stop-grad!)
    cv.add_arrow((slabs_z.x + slabs_z.w + 0.05, 1.98), (2.02, 2.02), route="straight", color="#CF4B65", lw=0.9)
    cv.add_arrow((slabs_z.x + slabs_z.w + 0.05, 1.98), (2.02, 1.05), route="hvh", mid_ratio=0.52, color="#CF4B65", lw=0.9)
    # Cross-branch stop-grad from Z -> Transmission
    cv.add_arrow((1.62, 1.98), (2.02, 2.94), route="vh", color="#CF4B65", lw=0.9, stop_grad="cross", sg_pos=(1.62, 2.66), sg_text="sg", sg_offset=(0.20, 0.0))
    cv.add_arrow(b_qreg.e, (b_dem.x - 0.02, b_dem.cy + 0.14), route="hvh", mid_ratio=0.5, color="#CF4B65", lw=0.9)
    cv.add_arrow(b_qexc.e, (b_dem.x - 0.02, b_dem.cy - 0.14), route="hvh", mid_ratio=0.5, color="#CF4B65", lw=0.9)
    cv.add_arrow(b_dem.e, (b_reg_s.x - 0.02, b_reg_s.cy - 0.18), route="hv", color="#CF4B65", lw=0.9, label=r"$q$", label_offset=(0.0, -0.17))
    # Stop-grad cross on q -> S
    cv.ax.add_patch(Rectangle((6.88 - 0.09, b_reg_s.cy - 0.18 - 0.09), 0.18, 0.18, facecolor="white", edgecolor="none", zorder=5))
    ax_main.text(6.88, b_reg_s.cy - 0.18, r"$\times$", ha="center", va="center", fontsize=8.0, color="#9C334D", zorder=6)

    # Bottom backward flow summary strip
    ax_main.plot([0.28, 8.64], [0.47, 0.47], color="#CBD5E1", lw=0.7)
    ax_main.text(0.28, 0.25, r"$\mathcal{S}$ backward", ha="left", va="center", fontsize=7.5, fontweight="bold", color="#334155")
    ax_main.text(0.28, 0.07, r"when $k < q$", ha="left", va="center", fontsize=6.6, color="#64748B")
    ax_main.text(2.15, 0.21, "Encoder", ha="center", va="center", fontsize=8.2, fontweight="bold", color=PAPER_PALETTE["ink"])
    cv.add_arrow((3.45, 0.21), (2.68, 0.21), color="#475569", lw=0.85, ls=(0, (3, 2)), head_scale=6.5)
    ax_main.text(3.66, 0.21, r"$H$", ha="center", va="center", fontsize=9.8, color=PAPER_PALETTE["ink"])
    cv.add_arrow((4.62, 0.21), (3.88, 0.21), color="#475569", lw=0.85, ls=(0, (3, 2)), head_scale=6.5)
    ax_main.text(5.36, 0.28, "Smaller supply term", ha="center", va="center", fontsize=7.2, color="#334155")
    ax_main.text(5.36, 0.10, r"$k_{\mathrm{exc}}$ or $k_{\mathrm{tr}}$", ha="center", va="center", fontsize=7.4, color="#64748B")
    cv.add_arrow((6.96, 0.21), (6.16, 0.21), color="#475569", lw=0.85, ls=(0, (3, 2)), head_scale=6.5)
    ax_main.text(7.14, 0.21, r"$k$", ha="center", va="center", fontsize=9.8, color=PAPER_PALETTE["ink"])
    cv.add_arrow((8.02, 0.21), (7.33, 0.21), color="#475569", lw=0.85, ls=(0, (3, 2)), head_scale=6.5)
    ax_main.text(8.22, 0.21, r"$\mathcal{S}$", ha="center", va="center", fontsize=10.5, color=PAPER_PALETTE["ink"])

    # Panel (b): Live embedded 2D mathematical regime phase plot!
    ax_main.text(10.75, 4.71, "Below demand:\ncorrect the smaller supply term", ha="center", va="center", fontsize=7.5, color=PAPER_PALETTE["ink"])
    ax_ph = fig.add_axes([0.742, 0.235, 0.235, 0.56])
    q = 1.0
    ax_ph.set_xlim(0, 1.92)
    ax_ph.set_ylim(0, 1.92)
    ax_ph.set_aspect("equal")

    # 3 pastel regime polygons
    ax_ph.add_patch(Polygon([(0, 0), (q, q), (q, 1.92), (0, 1.92)], closed=True, facecolor="#CBE6F8", edgecolor="none", zorder=0))
    ax_ph.add_patch(Polygon([(0, 0), (1.92, 0), (1.92, q), (q, q)], closed=True, facecolor="#FCDDE5", edgecolor="none", zorder=0))
    ax_ph.add_patch(Rectangle((q, q), 1.92 - q, 1.92 - q, facecolor="#E0F0E3", edgecolor="none", zorder=0))

    # Reference lines & diagonal Tie
    ax_ph.plot([0, q], [0, q], color="#475569", lw=0.85, zorder=2)
    ax_ph.plot([q, q], [0, 1.92], color="#64748B", lw=0.75, ls=(0, (3, 2)), zorder=2)
    ax_ph.plot([0, 1.92], [q, q], color="#64748B", lw=0.75, ls=(0, (3, 2)), zorder=2)
    ax_ph.scatter([q], [q], s=14, color="#475569", zorder=3)

    # Regime annotations
    ax_ph.text(0.49, 1.50, "Excitation\nactive", ha="center", va="center", fontsize=7.3, fontweight="bold", color="#1A365D")
    ax_ph.text(0.49, 1.15, r"$k_{\mathrm{exc}} < \min\{k_{\mathrm{tr}}, q\}$", ha="center", va="center", fontsize=6.4, color="#2C5E8A")

    ax_ph.text(1.46, 1.62, r"$\mathcal{S}=0$", ha="center", va="center", fontsize=8.0, fontweight="bold", color="#1E5631")
    ax_ph.text(1.46, 1.36, r"$k_{\mathrm{exc}} \geq q$" + "\n" + r"$k_{\mathrm{tr}} \geq q$", ha="center", va="center", fontsize=6.3, color="#2D6A4F")
    ax_ph.text(1.46, 1.09, "Both meet demand", ha="center", va="center", fontsize=5.8, color="#35754A")

    ax_ph.text(1.46, 0.56, "Transmission\nactive", ha="center", va="center", fontsize=7.2, fontweight="bold", color="#6E1E32")
    ax_ph.text(1.46, 0.25, r"$k_{\mathrm{tr}} < \min\{k_{\mathrm{exc}}, q\}$", ha="center", va="center", fontsize=6.3, color="#9C334D")
    ax_ph.text(0.45, 0.34, "Tie", rotation=45, ha="center", va="center", fontsize=6.2, color="#475569")

    ax_ph.set_xticks([0, q])
    ax_ph.set_xticklabels([r"$0$", r"$q$"], fontsize=8.0)
    ax_ph.set_yticks([0, q])
    ax_ph.set_yticklabels([r"$0$", r"$q$"], fontsize=8.0)
    ax_ph.set_xlabel(r"$k_{\mathrm{exc}}$", fontsize=9.2, labelpad=2)
    ax_ph.set_ylabel(r"$k_{\mathrm{tr}}$", fontsize=9.2, labelpad=7)
    ax_ph.spines["top"].set_visible(False)
    ax_ph.spines["right"].set_visible(False)

    # Loss equation cleanly centered underneath the phase plot
    ax_main.text(10.75, 0.42, r"$\mathcal{S} = \left[\log\,\frac{q + \epsilon}{k + \epsilon}\right]_+^2$", ha="center", va="center", fontsize=10.5, color=PAPER_PALETTE["ink"])

    if save_stem is not None:
        _save_multi(fig, save_stem)
    return fig


# =============================================================================
# Flagship Showcase 2: Looped Flows Fig. 2 — Progressive Denoising Grids
# =============================================================================

def build_looped_flow_demo(save_stem: Optional[Path] = None) -> plt.Figure:
    """Museum-grade serif/STIX unrolled diagram inspired by Looped Flows Fig. 2."""
    apply_paper_serif_style(base_font_size=8.8)
    fig = plt.figure(figsize=(8.6, 3.35))
    ax = fig.add_axes([0.01, 0.02, 0.98, 0.96])
    cv = ArchCanvas(ax, width=12.4, height=4.75)

    # Centered top legend
    cv.add_arrow((4.38, 4.44), (5.05, 4.44), color="#1F2937", lw=0.95, stop_grad="circle", head_scale=7.0)
    ax.text(5.16, 4.44, "Stop-gradient", ha="left", va="center", fontsize=8.2, color=PAPER_PALETTE["ink"])
    cv.add_gradient_state_bar(6.62, 4.24, w=0.14, h=0.40, cmap="Purples", vmin=0.22, vmax=0.78)
    ax.text(6.88, 4.44, r"Recurrent state $\mathbf{z}$", ha="left", va="center", fontsize=8.2, color=PAPER_PALETTE["ink"])

    # Clean 4×4 target pattern (checker-like structured solution)
    target_mat = np.array([
        [0.06, 0.85, 0.08, 0.82],
        [0.78, 0.10, 0.86, 0.09],
        [0.08, 0.84, 0.10, 0.80],
        [0.82, 0.08, 0.76, 0.05],
    ])
    clue_mat = np.array([
        [0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.92, 0.0],
        [0.0, 0.0, 0.0, 0.0],
        [0.28, 0.0, 0.0, 0.0],
    ])

    # Hairline vertical divider between paradigms
    ax.plot([4.32, 4.32], [0.28, 4.02], color="#94A3B8", lw=0.7, zorder=1)

    # ------------------------------------------------------------------
    # LEFT: Truncated BPTT (3 steps)
    # ------------------------------------------------------------------
    ax.text(2.12, 3.92, "Truncated BPTT", ha="center", va="center", fontsize=9.8, fontweight="bold", color=PAPER_PALETTE["ink"])
    ax.text(0.84, 3.38, r"Target $\mathbf{x}$", ha="center", va="center", fontsize=8.0, color=PAPER_PALETTE["ink"])
    ax.text(0.84, 0.42, r"Problem $\mathbf{c}$", ha="center", va="center", fontsize=8.0, color=PAPER_PALETTE["ink"])
    ax.text(0.76, 2.25, "Loss", ha="right", va="center", fontsize=7.6, color="#334155")

    bptt_xs = [0.46, 1.72, 2.98]
    gsize = 0.78
    for i, x0 in enumerate(bptt_xs):
        cx = x0 + 0.5 * gsize
        cv.add_matrix_grid(x0, 2.45, gsize, target_mat, cmap="Purples", edge="#4B5563")
        fbox = cv.add_math_box(cx - 0.30, 1.56, 0.60, 0.50, eq=r"$f$", style="slate_soft", border=True, lw=0.8, rx=0.10, eq_size=11.0)
        cv.add_matrix_grid(x0, 0.62, gsize, clue_mat, cmap="Purples", edge="#4B5563")
        # Problem -> f -> Loss dashed -> Target
        cv.add_arrow((cx, 1.41), fbox.s, color="#1F2937", lw=0.85, head_scale=6.5)
        cv.add_arrow(fbox.n, (cx, 2.43), color="#334155", lw=0.85, ls=(0, (2.5, 2)), head_scale=6.2)
        if i < len(bptt_xs) - 1:
            # Recurrent state bar + stop-grad circle
            sbar = cv.add_gradient_state_bar(cx + 0.56, 1.56, w=0.11, h=0.50, cmap="Purples", vmin=0.15, vmax=0.55)
            cv.add_arrow(fbox.e, sbar.w_pt, color="#1F2937", lw=0.8, head_scale=5.8)
            next_cx = bptt_xs[i + 1] + 0.5 * gsize
            cv.add_arrow(sbar.e, (next_cx - 0.31, 1.81), color="#1F2937", lw=0.8, stop_grad="circle", head_scale=6.0)

    # ------------------------------------------------------------------
    # RIGHT: Looped Flows (5 progressive denoising steps)
    # ------------------------------------------------------------------
    ax.text(8.36, 3.92, "Looped flows", ha="center", va="center", fontsize=9.8, fontweight="bold", color=PAPER_PALETTE["ink"])
    ax.text(5.16, 3.38, r"Target $\mathbf{x}_1$", ha="center", va="center", fontsize=8.0, color=PAPER_PALETTE["ink"])
    ax.text(5.20, 2.25, "Loss", ha="right", va="center", fontsize=7.6, color="#334155")

    rng = np.random.default_rng(17)
    noise_mat = rng.uniform(0.05, 0.90, size=(4, 4))
    lf_xs = [4.90, 6.42, 7.94, 9.46, 10.98]
    ts = [0.05, 0.25, 0.50, 0.78, 0.98]
    for i, (x0, ti) in enumerate(zip(lf_xs, ts)):
        cx = x0 + 0.5 * gsize
        cv.add_matrix_grid(x0, 2.45, gsize, target_mat, cmap="Purples", edge="#4B5563")
        dbox = cv.add_math_box(
            cx - 0.31, 1.56, 0.62, 0.50,
            eq=rf"$D_{{t_{{{i + 1}}}}}$", style="white", border=True, lw=0.85, rx=0.10, eq_size=10.0,
        )
        interp_mat = (1.0 - ti) * noise_mat + ti * target_mat
        cmap_i = "Greys" if i == 0 else "Purples"
        cv.add_matrix_grid(
            x0, 0.66, gsize, interp_mat, cmap=cmap_i, edge="#4B5563",
            bg_card=True, bg_label=(r"$\mathbf{c}$" if i == 0 else ""),
            vmin=0.0, vmax=1.0,
        )
        cv.add_arrow((cx, 1.45), dbox.s, color="#1F2937", lw=0.85, head_scale=6.5)
        cv.add_arrow(dbox.n, (cx, 2.43), color="#334155", lw=0.85, ls=(0, (2.5, 2)), head_scale=6.2)

        if i < len(lf_xs) - 1:
            vmax_bar = 0.35 + 0.16 * i
            sbar = cv.add_gradient_state_bar(cx + 0.67, 1.56, w=0.11, h=0.50, cmap="Purples", vmin=0.14, vmax=min(0.95, vmax_bar))
            cv.add_arrow(dbox.e, sbar.w_pt, color="#1F2937", lw=0.8, head_scale=5.8)
            next_cx = lf_xs[i + 1] + 0.5 * gsize
            cv.add_arrow(sbar.e, (next_cx - 0.32, 1.81), color="#1F2937", lw=0.8, stop_grad="circle", head_scale=6.0)

    # Bottom interpolant axis
    ax.text(5.05, 0.34, r"$\mathbf{x}_0$", ha="right", va="center", fontsize=9.0, color=PAPER_PALETTE["ink"])
    ax.text(11.62, 0.34, r"$\mathbf{x}_1$", ha="left", va="center", fontsize=9.0, color=PAPER_PALETTE["ink"])
    cv.add_arrow((5.18, 0.34), (11.50, 0.34), color="#1F2937", lw=0.9, head_scale=6.8)
    ax.text(8.34, 0.11, r"Interpolant $\mathbf{x}_{t_i} = (1 - t_i)\,\mathbf{x}_0 + t_i\,\mathbf{x}_1$", ha="center", va="center", fontsize=8.3, color=PAPER_PALETTE["ink"])

    if save_stem is not None:
        _save_multi(fig, save_stem)
    return fig


# =============================================================================
# Flagship Showcase 3: Wavelet Video 3-Column Pipeline (b64fb46 style)
# =============================================================================

def build_wavelet_pipeline_demo(save_stem: Optional[Path] = None) -> plt.Figure:
    """3-column scientific signal-processing pipeline modeled on Wavelet Video Fig. 2."""
    apply_paper_serif_style(base_font_size=8.2)
    fig = plt.figure(figsize=(10.2, 4.95))
    ax = fig.add_axes([0.008, 0.015, 0.984, 0.97])
    cv = ArchCanvas(ax, width=13.2, height=6.4)

    # Three tall dashed vertical columns
    c1 = cv.add_dashed_column(0.18, 0.20, 4.10, 5.95, "(1) Wavelet-based Semantic Boundary\nIdentification", edge="#3B6E5C", title_color="#234E3F")
    c2 = cv.add_dashed_column(4.56, 0.20, 3.85, 5.95, "(2) Adaptive Budget Allocation", edge="#4A7BB7", title_color="#1E4676")
    c3 = cv.add_dashed_column(8.69, 0.20, 4.30, 5.95, "(3) Diversity-Aware Intra-segment\nFrame Selection", edge="#475569", title_color="#1F2937")
    cv.add_chevron_connector(4.42, 5.56, w=0.25, h=0.20, face="#E2EFEA", edge="#2F5B4A")
    cv.add_chevron_connector(8.55, 5.56, w=0.25, h=0.20, face="#EBF3FC", edge="#3E6CA3")

    # ---------------- Column 1: Wavelet Decomposition & Peak Finding ----------------
    t = np.linspace(0, 10, 160)
    rng = np.random.default_rng(12)
    sig = 0.55 + 0.25 * np.sin(0.9 * t) + 0.14 * np.cos(2.6 * t) + 0.06 * rng.normal(size=len(t))
    ax.text(c1.cx, 5.26, r"Temporal relevance signal $\mathbf{S}$ (via BLIP-2 ITM)", ha="center", va="center", fontsize=6.9, color="#1F2937", style="italic")
    w_top = cv.add_mini_waveform(0.42, 4.48, 3.60, 0.64, t, sig, color="#3E86C6", fill_pos="#CBE6F8", baseline=float(np.min(sig)), lw=0.8, axes_l=True)

    # Mother wavelet db4 + eq. (3)
    tw = np.linspace(-3, 3, 120)
    psi = np.exp(-0.55 * tw ** 2) * np.sin(2.9 * tw + 0.4)
    wav_box = cv.add_mini_waveform(0.46, 3.60, 1.18, 0.64, tw, psi, color="#6D5494", fill_pos=None, baseline=0.0, lw=0.85, frame=True)
    ax.text(wav_box.cx + 0.85, wav_box.cy + 0.12, r"$db4$ wavelet", ha="center", va="center", fontsize=7.0, style="italic", color="#334155")
    cv.add_arrow((wav_box.x + wav_box.w + 0.05, wav_box.cy - 0.05), (2.72, wav_box.cy - 0.05), color="#334155", lw=0.75, head_scale=6.0)
    cv.add_eq_pill(2.95, 3.79, 0.78, 0.28, "eq. (3)")
    cv.add_arrow((2.23, 4.44), (2.23, 3.44), color="#334155", lw=0.78, head_scale=6.2)

    # Warm cream multi-level decomposition card
    decomp = FancyBboxPatch((0.38, 1.76), 3.68, 1.62, boxstyle="round,pad=0,rounding_size=0.14", facecolor="#FEF8E7", edgecolor="#E2D2A6", linewidth=0.85, zorder=1.2)
    ax.add_patch(decomp)
    ax.text(0.56, 3.12, r"$\mathbf{S} \rightarrow d_1$", ha="left", va="center", fontsize=7.8, fontweight="bold", color="#1F2937", zorder=3)
    d1 = 0.3 * np.sin(8.5 * t) * np.cos(1.3 * t)
    cv.add_mini_waveform(1.62, 2.94, 2.26, 0.34, t, d1, color="#3E86C6", fill_pos="#DCEEFF", baseline=0.0, lw=0.65)
    ax.text(1.06, 2.72, r"$\alpha_1 \rightarrow d_2$", ha="left", va="center", fontsize=7.6, color="#1F2937", zorder=3)
    d2 = 0.38 * np.sin(4.4 * t + 0.5)
    cv.add_mini_waveform(2.04, 2.54, 1.84, 0.32, t, d2, color="#8B6F47", fill_pos="#EFE3CE", baseline=0.0, lw=0.65)
    ax.text(1.42, 2.32, r"$\alpha_2 \cdots \rightarrow d_J$", ha="left", va="center", fontsize=7.5, color="#1F2937", zorder=3)
    dJ = 0.42 * np.sin(2.0 * t - 0.6)
    cv.add_mini_waveform(2.60, 2.15, 1.28, 0.30, t, dJ, color="#9B5947", fill_pos="#F2DAD3", baseline=0.0, lw=0.65)
    ax.text(2.12, 1.97, r"$\alpha_J$", ha="left", va="center", fontsize=7.6, color="#1F2937", zorder=3)
    aJ = 0.55 + 0.3 * np.exp(-0.5 * ((t - 6.0) / 1.4) ** 2)
    cv.add_mini_waveform(2.60, 1.84, 1.28, 0.28, t, aJ, color="#C0392B", fill_pos="#FADBD8", baseline=0.35, lw=0.65)
    ax.text(0.54, 1.95, "Multi-level\ndecomposition", ha="left", va="center", fontsize=6.5, style="italic", color="#5B4D33", zorder=3)
    # Branch lines inside cream card
    ax.plot([0.96, 0.96, 1.04], [3.02, 2.72, 2.72], color="#475569", lw=0.65, zorder=2.5)
    ax.plot([1.34, 1.34, 1.40], [2.62, 2.32, 2.32], color="#475569", lw=0.65, zorder=2.5)
    ax.plot([2.04, 2.04, 2.10], [2.22, 1.97, 1.97], color="#475569", lw=0.65, zorder=2.5)

    # Bottom peak finding signal C
    peaks_sig = (
        0.12 + 0.08 * np.abs(np.sin(4.2 * t))
        + 0.72 * np.exp(-0.5 * ((t - 1.9) / 0.22) ** 2)
        + 0.65 * np.exp(-0.5 * ((t - 4.7) / 0.25) ** 2)
        + 0.58 * np.exp(-0.5 * ((t - 8.2) / 0.24) ** 2)
    )
    peak_idx = [int(np.argmin(np.abs(t - pt))) for pt in (1.9, 4.7, 8.2)]
    cv.add_mini_waveform(0.42, 0.56, 3.60, 0.80, t, peaks_sig, color="#6D5494", fill_pos="#E6DCF2", baseline=0.05, peaks=peak_idx, lw=0.8, axes_l=True)
    cv.add_eq_pill(0.56, 1.36, 0.76, 0.25, "eq. (4)")
    ax.text(2.38, 1.46, "find peaks", ha="center", va="center", fontsize=6.9, style="italic", color="#1F2937")
    ax.annotate("", xy=(1.22, 1.24), xytext=(2.02, 1.42), arrowprops=dict(arrowstyle="-|>", color="#64748B", lw=0.6, ls="--", mutation_scale=5.5))
    ax.annotate("", xy=(2.18, 1.18), xytext=(2.36, 1.38), arrowprops=dict(arrowstyle="-|>", color="#64748B", lw=0.6, ls="--", mutation_scale=5.5))
    ax.annotate("", xy=(3.35, 1.12), xytext=(2.72, 1.42), arrowprops=dict(arrowstyle="-|>", color="#64748B", lw=0.6, ls="--", mutation_scale=5.5))
    ax.text(c1.cx, 0.36, r"Semantic change signals $\mathbf{C}$", ha="center", va="center", fontsize=7.1, style="italic", color="#1F2937")
    cv.add_arrow((2.23, 1.72), (2.23, 1.56), color="#334155", lw=0.75, head_scale=5.8)

    # ---------------- Column 2: Adaptive Budget Allocation ----------------
    # Top allocation table
    tbl_x, tbl_y, tbl_w, tbl_h = 4.96, 4.78, 3.06, 0.68
    ax.add_patch(Rectangle((tbl_x, tbl_y), tbl_w, tbl_h, facecolor="#E6F4EC", edgecolor="#3B6E5C", linewidth=0.8, zorder=2))
    ax.plot([tbl_x, tbl_x + tbl_w], [tbl_y + 0.34, tbl_y + 0.34], color="#3B6E5C", lw=0.7, zorder=3)
    for dx in (1.14, 1.78, 2.42):
        ax.plot([tbl_x + dx, tbl_x + dx], [tbl_y, tbl_y + tbl_h], color="#3B6E5C", lw=0.6, zorder=3)
    headers = [("Segment", 0.57), ("A", 1.46), ("B", 2.10), ("C", 2.74)]
    budgets = (2, 2, 4)
    vals = [("Budget", 0.57)] + [(str(n), pos) for n, (_, pos) in zip(budgets, headers[1:])]
    for txt, ox in headers:
        ax.text(tbl_x + ox, tbl_y + 0.51, txt, ha="center", va="center", fontsize=7.4, style="italic", fontweight="bold", color="#1F2937", zorder=4)
    for txt, ox in vals:
        ax.text(tbl_x + ox, tbl_y + 0.17, txt, ha="center", va="center", fontsize=7.6, color="#1F2937", zorder=4)

    ax.text(5.86, 4.54, "Softmax-Weighted", ha="center", va="center", fontsize=7.1, style="italic", color="#1F2937")
    cv.add_eq_pill(7.24, 4.18, 0.78, 0.27, "eq. (7)")
    cv.add_arrow((6.48, 3.92), (6.48, 4.74), color="#334155", lw=0.8, head_scale=6.2)
    cv.add_math_box(4.84, 4.02, 0.66, 0.44, eq=r"$F(x)$", style="white", border=True, lw=0.9, rx=0.08, eq_size=8.0)

    # Segment filtering + gradient importance bar
    ax.text(6.46, 3.74, "Segment filtering (retain A, B, C)", ha="center", va="center", fontsize=7.2, style="italic", color="#1F2937")
    bar_data = np.array([[0.22, 0.48, 0.92, 0.16]])
    ax.imshow(bar_data, extent=[4.80, 8.16, 3.16, 3.44], cmap="Blues", vmin=0, vmax=1, aspect="auto", zorder=2)
    ax.add_patch(Rectangle((4.80, 3.16), 3.36, 0.28, facecolor="none", edgecolor="#334155", lw=0.65, zorder=3))
    for bx in (5.64, 6.48, 7.32):
        ax.plot([bx, bx], [3.16, 3.44], color="#FFFFFF", lw=0.8, zorder=3)
    # Smooth gradient legend strip below
    grad_strip = np.linspace(0.05, 0.95, 80).reshape(1, -1)
    ax.imshow(grad_strip, extent=[4.80, 8.16, 2.94, 3.06], cmap="Blues", vmin=0, vmax=1, aspect="auto", zorder=2)
    ax.text(4.80, 2.78, "low", ha="left", va="center", fontsize=6.6, style="italic", color="#334155")
    ax.text(8.16, 2.78, "high", ha="right", va="center", fontsize=6.6, style="italic", color="#334155")
    cv.add_arrow((5.30, 2.78), (7.66, 2.78), color="#475569", lw=0.6, head_scale=5.0)

    ax.text(5.78, 2.40, "Importance Scoring", ha="center", va="center", fontsize=7.2, style="italic", color="#1F2937")
    cv.add_eq_pill(7.24, 2.26, 0.78, 0.27, "eq. (6)")
    cv.add_arrow((6.48, 2.10), (6.48, 2.70), color="#334155", lw=0.8, head_scale=6.2)

    # Segmented timeline strip
    ax.add_patch(Rectangle((4.80, 1.72), 3.36, 0.34, facecolor="#EDF2F7", edgecolor="#475569", lw=0.65, zorder=2))
    for xdiv in (5.62, 6.40, 7.50):
        ax.plot([xdiv, xdiv], [1.72, 2.06], color="#C0392B", lw=1.6, zorder=4)
    for lbl, lx in [("Seg. A", 5.21), ("Seg. B", 6.01), ("Seg. C", 6.95), ("Seg. D", 7.83)]:
        ax.text(lx, 1.89, lbl, ha="center", va="center", fontsize=7.0, style="italic", color="#1F2937", zorder=3)

    # Semantic boundary cut row
    ax.add_patch(Rectangle((4.80, 1.18), 1.48, 0.34, facecolor="#FFFFFF", edgecolor="#64748B", lw=0.7, ls="--", zorder=2))
    for lx in (5.16, 5.54, 5.92):
        ax.plot([lx, lx], [1.24, 1.46], color="#C0392B", lw=1.5, zorder=3)
    ax.text(5.54, 1.00, "Semantic boundaries", ha="center", va="center", fontsize=6.8, style="italic", color="#1F2937")
    cv.add_arrow((6.34, 1.35), (6.72, 1.35), color="#334155", lw=0.75, head_scale=5.8)
    cv.add_eq_pill(7.24, 1.22, 0.78, 0.27, "eq. (5)")

    # Bottom schematic video frame deck
    for i in range(6):
        fx = 5.00 + i * 0.44
        fy = 0.38
        ax.add_patch(Polygon([(fx, fy), (fx + 0.54, fy + 0.08), (fx + 0.54, fy + 0.48), (fx, fy + 0.40)], closed=True, facecolor="#1E293B", edgecolor="#FFFFFF", lw=0.8, zorder=2 + i * 0.1))
        ax.add_patch(Polygon([(fx + 0.08, fy + 0.08), (fx + 0.46, fy + 0.14), (fx + 0.46, fy + 0.40), (fx + 0.08, fy + 0.34)], closed=True, facecolor="#D6C79B", edgecolor="none", alpha=0.82, zorder=2.05 + i * 0.1))
    ax.text(c2.cx, 0.29, "Video stream", ha="center", va="center", fontsize=6.8, style="italic", color="#475569")

    # ---------------- Column 3: Intra-segment Keyframe Selection ----------------
    seg_card = FancyBboxPatch((8.94, 2.58), 3.80, 2.74, boxstyle="round,pad=0,rounding_size=0.14", facecolor="#F4F6F9", edgecolor="#CBD5E1", linewidth=0.8, zorder=1.2)
    ax.add_patch(seg_card)
    ax.text(9.18, 5.10, f"Segment C : {budgets[-1]}", ha="left", va="center", fontsize=7.6, fontweight="bold", color="#1F2937", zorder=3)
    ax.text(10.84, 4.78, "1. Select the most relevant frame\nas an anchor", ha="center", va="center", fontsize=6.7, style="italic", color="#1F2937", zorder=3)
    ts3 = np.linspace(0, 6, 80)
    s3 = 0.5 + 0.22 * np.sin(1.8 * ts3) + 0.12 * np.cos(3.7 * ts3)
    cv.add_mini_waveform(10.66, 3.96, 1.88, 0.56, ts3, s3, color="#3E86C6", fill_pos="#DCEEFF", baseline=0.22, lw=0.75, axes_l=True)
    ip = int(np.argmax(s3))
    ax.scatter([10.66 + (ts3[ip] / 6.0) * 1.88], [3.96 + (s3[ip] - 0.22) / max(float(np.max(s3) - 0.22), 1e-6) * 0.56], s=18, color="#C0392B", zorder=5)
    # Anchor frame thumbnail icon
    ax.add_patch(Rectangle((9.18, 4.02), 0.78, 0.48, facecolor="#1E293B", edgecolor="#334155", lw=0.7, zorder=3))
    ax.add_patch(Rectangle((9.26, 4.10), 0.62, 0.32, facecolor="#E5D8B0", edgecolor="none", zorder=3.1))
    cv.add_arrow((10.56, 4.24), (10.04, 4.24), color="#334155", lw=0.75, head_scale=5.8)

    ax.text(10.84, 3.64, "2. Select remaining frames via\nMaximal Marginal Relevance", ha="center", va="center", fontsize=6.7, style="italic", color="#1F2937", zorder=3)
    ax.add_patch(Rectangle((9.18, 2.86), 0.78, 0.48, facecolor="#1E293B", edgecolor="#334155", lw=0.7, zorder=3))
    ax.add_patch(Rectangle((9.26, 2.94), 0.62, 0.32, facecolor="#B6D2E4", edgecolor="none", zorder=3.1))
    ax.text(9.57, 2.71, "Selected Set", ha="center", va="center", fontsize=6.3, style="italic", color="#334155")
    for k in range(5):
        cxk = 11.44 + k * 0.14
        ax.add_patch(Rectangle((cxk, 2.88 + k * 0.03), 0.54, 0.40, facecolor="#1E293B", edgecolor="#FFFFFF", lw=0.6, zorder=2.5 + k * 0.1))
        ax.add_patch(Rectangle((cxk + 0.06, 2.94 + k * 0.03), 0.42, 0.28, facecolor="#D6C79B", edgecolor="none", alpha=0.82, zorder=2.55 + k * 0.1))
    ax.text(11.96, 2.71, "Candidate Set", ha="center", va="center", fontsize=6.3, style="italic", color="#334155")
    cv.add_arrow((11.34, 3.12), (10.04, 3.12), color="#334155", lw=0.75, head_scale=5.8)
    cv.add_eq_pill(10.34, 2.76, 0.76, 0.26, "eq. (8)")

    # Three output segment cards joined by union ∪
    seg_specs = [(f"Seg. {key} : {n}", 9.0 + i * 1.32, n, "#D8E4EE")
                 for i, (key, n) in enumerate(zip("ABC", budgets))]
    for lbl, sx, n_fr, bgc in seg_specs:
        ax.add_patch(FancyBboxPatch((sx, 1.18), 1.06, 1.06, boxstyle="round,pad=0,rounding_size=0.10", facecolor=bgc, edgecolor="#94A3B8", lw=0.65, zorder=2))
        ax.text(sx + 0.53, 2.08, lbl, ha="center", va="center", fontsize=6.8, style="italic", fontweight="bold", color="#1F2937", zorder=3)
        for j in range(n_fr):
            ty = 1.66 - j * 0.24 if n_fr == 2 else 1.80 - j * 0.195
            ax.add_patch(Rectangle((sx + 0.14, ty), 0.78, 0.18, facecolor="#1E293B", edgecolor="#FFFFFF", lw=0.5, zorder=3))
            ax.add_patch(Rectangle((sx + 0.22, ty + 0.03), 0.62, 0.12, facecolor="#E5D8B0" if j % 2 == 0 else "#C2D8C0", edgecolor="none", zorder=3.1))
    ax.text(10.18, 1.04, r"$\cup$", ha="center", va="center", fontsize=11.0, color="#1F2937")
    ax.text(11.50, 1.04, r"$\cup$", ha="center", va="center", fontsize=11.0, color="#1F2937")

    # Bottom lavender Final keyframe set strip
    ax.text(10.84, 0.88, "Final keyframe set", ha="center", va="center", fontsize=7.0, style="italic", fontweight="bold", color="#1F2937")
    ax.add_patch(FancyBboxPatch((8.98, 0.34), 3.72, 0.42, boxstyle="round,pad=0,rounding_size=0.09", facecolor="#E8DFF2", edgecolor="#9B87C4", lw=0.75, zorder=2))
    for i in range(sum(budgets)):
        kx = 9.10 + i * 0.44
        ax.add_patch(Polygon([(kx, 0.41), (kx + 0.38, 0.46), (kx + 0.38, 0.70), (kx, 0.65)], closed=True, facecolor="#1E293B", edgecolor="#FFFFFF", lw=0.55, zorder=3))
        ax.add_patch(Polygon([(kx + 0.06, 0.46), (kx + 0.32, 0.50), (kx + 0.32, 0.64), (kx + 0.06, 0.60)], closed=True, facecolor="#E5D8B0" if i % 2 == 0 else "#B6D2E4", edgecolor="none", zorder=3.1))

    if save_stem is not None:
        _save_multi(fig, save_stem)
    return fig


# =============================================================================
# Flagship Showcase 4: SADL Fig. 1 — Full System + Zoomed Manifold Overview
# =============================================================================

def build_sadl_overview_demo(save_stem: Optional[Path] = None) -> plt.Figure:
    """Two-panel unrolled world-model + zoomed regularizer overview (SADL Fig. 1 style)."""
    apply_paper_serif_style(base_font_size=8.6)
    fig = plt.figure(figsize=(8.8, 3.65))
    ax = fig.add_axes([0.01, 0.02, 0.98, 0.96])
    cv = ArchCanvas(ax, width=12.6, height=5.15)

    # Left half: 2-step unrolled ViT world model
    o1 = cv.add_math_box(0.55, 0.55, 1.32, 1.18, style="slate_soft", border=True, lw=0.8, rx=0.06)
    ax.add_patch(Rectangle((0.63, 0.63), 1.16, 1.02, facecolor="#1E293B", edgecolor="none", zorder=3.2))
    ax.add_patch(Rectangle((0.86, 0.78), 0.70, 0.58, facecolor="#4A6B8A", edgecolor="none", alpha=0.65, zorder=3.3))
    ax.add_patch(Rectangle((0.76, 1.10), 0.42, 0.42, facecolor="#C084FC", edgecolor="none", alpha=0.55, zorder=3.4))
    ax.text(o1.cx, 0.30, r"$o_t$", ha="center", va="center", fontsize=10.5)

    o2 = cv.add_math_box(3.30, 0.55, 1.32, 1.18, style="slate_soft", border=True, lw=0.8, rx=0.06)
    ax.add_patch(Rectangle((3.38, 0.63), 1.16, 1.02, facecolor="#1E293B", edgecolor="none", zorder=3.2))
    ax.add_patch(Rectangle((3.62, 0.80), 0.70, 0.58, facecolor="#5A8F7B", edgecolor="none", alpha=0.65, zorder=3.3))
    ax.add_patch(Rectangle((3.88, 1.06), 0.42, 0.42, facecolor="#93C5FD", edgecolor="none", alpha=0.60, zorder=3.4))
    ax.text(o2.cx, 0.30, r"$o_{t+1}$", ha="center", va="center", fontsize=10.5)

    vit1 = cv.add_math_box(0.75, 2.02, 0.92, 0.44, title="ViT", style="ice_blue", rx=0.09, title_size=9.2)
    vit2 = cv.add_math_box(3.50, 2.02, 0.92, 0.44, title="ViT", style="ice_blue", rx=0.09, title_size=9.2)
    ax.text(2.58, 2.34, "shared\nweights", ha="center", va="center", fontsize=7.6, color="#334155")
    cv.add_arrow((2.16, 2.24), (1.72, 2.24), color="#64748B", lw=0.8, ls="--", head_scale=6.0)
    cv.add_arrow((3.00, 2.24), (3.45, 2.24), color="#64748B", lw=0.8, ls="--", head_scale=6.0)

    ax.text(1.21, 2.86, r"$H_t$", ha="center", va="center", fontsize=10.5)
    ax.text(3.96, 2.86, r"$H_{t+1}$", ha="center", va="center", fontsize=10.5)
    p1 = cv.add_math_box(0.68, 3.24, 1.06, 0.44, title="Projector", style="ice_blue", rx=0.09, title_size=8.6)
    p2 = cv.add_math_box(3.43, 3.24, 1.06, 0.44, title="Projector", style="ice_blue", rx=0.09, title_size=8.6)
    ax.text(1.21, 4.02, r"$Z_t$", ha="center", va="center", fontsize=10.5)
    ax.text(3.96, 4.02, r"$Z_{t+1}$", ha="center", va="center", fontsize=10.5)

    pred = cv.add_math_box(1.94, 4.44, 1.38, 0.46, title="Predictor", style="ice_blue", rx=0.09, title_size=8.8)
    ax.text(1.18, 4.67, r"$a_t$", ha="center", va="center", fontsize=10.5)
    ax.text(3.96, 4.67, r"$\hat{Z}_{t+1}$", ha="center", va="center", fontsize=10.8)
    mse = cv.add_math_box(4.30, 4.22, 0.62, 0.30, title="MSE", style="rose_pink", rx=0.07, title_size=7.6)

    # Regularizer pills D and S (clear of Projector right edges)
    d1 = cv.add_math_box(2.14, 3.79, 0.72, 0.36, eq=r"$\mathcal{D}(Z_t)$", style="rose_pink", rx=0.08, eq_size=8.5)
    s1 = cv.add_math_box(2.14, 2.74, 0.56, 0.36, eq=r"$\mathcal{S}_t$", style="rose_pink", rx=0.08, eq_size=8.8)
    d2 = cv.add_math_box(4.88, 3.79, 0.88, 0.36, eq=r"$\mathcal{D}(Z_{t+1})$", style="rose_pink", rx=0.08, eq_size=8.2)
    s2 = cv.add_math_box(4.88, 2.74, 0.64, 0.36, eq=r"$\mathcal{S}_{t+1}$", style="rose_pink", rx=0.08, eq_size=8.6)

    # Clean wiring
    cv.add_arrow((1.21, 1.75), vit1.s, color="#4A90C2", lw=0.9, head_scale=6.2)
    cv.add_arrow((3.96, 1.75), vit2.s, color="#4A90C2", lw=0.9, head_scale=6.2)
    cv.add_arrow(vit1.n, (1.21, 2.68), color="#4A90C2", lw=0.9, head_scale=6.2)
    cv.add_arrow(vit2.n, (3.96, 2.68), color="#4A90C2", lw=0.9, head_scale=6.2)
    cv.add_arrow((1.21, 3.04), p1.s, color="#4A90C2", lw=0.9, head_scale=6.2)
    cv.add_arrow((3.96, 3.04), p2.s, color="#4A90C2", lw=0.9, head_scale=6.2)
    cv.add_arrow(p1.n, (1.21, 3.84), color="#4A90C2", lw=0.9, head_scale=6.2)
    cv.add_arrow(p2.n, (3.96, 3.84), color="#4A90C2", lw=0.9, head_scale=6.2)
    cv.add_arrow((1.21, 4.18), (pred.x - 0.02, 4.56), route="vh", color="#4A90C2", lw=0.9, head_scale=6.2)
    cv.add_arrow((1.38, 4.67), (pred.x - 0.02, 4.67), color="#4A90C2", lw=0.9, head_scale=6.2)
    cv.add_arrow(pred.e, (3.66, 4.67), color="#4A90C2", lw=0.9, head_scale=6.2)
    cv.add_arrow((3.96, 4.19), (3.96, 4.50), color="#C0392B", lw=1.0, head_scale=6.2)
    cv.add_arrow((3.96, 4.50), (3.96, 4.19), color="#C0392B", lw=1.0, head_scale=6.2)

    # Regularizer taps with stop-grad cross sg cleanly outside Projector boxes
    cv.add_arrow((1.42, 3.98), d1.w_pt, color="#C0392B", lw=0.85, head_scale=5.8)
    cv.add_arrow((1.42, 2.90), s1.w_pt, color="#C0392B", lw=0.85, head_scale=5.8)
    cv.add_arrow((1.92, 3.98), (2.12, 2.98), route="vh", color="#C0392B", lw=0.85, stop_grad="cross", sg_pos=(1.92, 3.46), sg_text="sg", sg_offset=(0.17, 0.0), head_scale=5.8)
    cv.add_arrow((4.26, 3.98), d2.w_pt, color="#C0392B", lw=0.85, head_scale=5.8)
    cv.add_arrow((4.26, 2.90), s2.w_pt, color="#C0392B", lw=0.85, head_scale=5.8)
    cv.add_arrow((4.66, 3.98), (4.86, 2.98), route="vh", color="#C0392B", lw=0.85, stop_grad="cross", sg_pos=(4.66, 3.46), sg_text="sg", sg_offset=(0.17, 0.0), head_scale=5.8)
    _ = mse

    # Zoomed crimson-bordered SADL overview card on the right
    zoom_card = FancyBboxPatch((6.10, 1.05), 6.18, 3.46, boxstyle="round,pad=0,rounding_size=0.18", facecolor="#FFFFFF", edgecolor="#CF4B65", linewidth=1.2, zorder=1.2)
    ax.add_patch(zoom_card)
    # Dashed zoom lines connecting left regularizer area to card
    ax.plot([5.80, 6.08], [4.16, 4.46], color="#93C5FD", lw=0.85, ls="--", zorder=1)
    ax.plot([5.56, 6.08], [2.72, 1.12], color="#93C5FD", lw=0.85, ls="--", zorder=1)

    # Centered rose pill header overlapping top border
    cv.add_math_box(8.16, 4.28, 2.06, 0.44, title="SADL", style="rose_pink", rx=0.10, title_size=11.0, zorder=5)
    ax.text(9.19, 3.84, r"$\mathcal{L}_{\mathrm{SADL}} = \lambda_D \mathcal{D}(Z) + \lambda_S \mathcal{S}(H, \mathrm{sg}(Z))$", ha="center", va="center", fontsize=11.0, color=PAPER_PALETTE["ink"], zorder=3)

    # Sub-panel (a): Demand Regularizer D(Z) with 3 circular manifold icons
    ax.text(7.72, 3.16, "Demand Regularizer", ha="center", va="center", fontsize=8.8, fontweight="bold", color=PAPER_PALETTE["ink"], zorder=3)
    cv.add_distribution_circle(6.80, 2.38, r=0.40, kind="gaussian", label="Gaussian")
    cv.add_distribution_circle(7.72, 2.38, r=0.40, kind="ring", label="Ring")
    cv.add_distribution_circle(8.64, 2.38, r=0.40, kind="glyph", label="Glyph")
    ax.text(7.72, 1.38, r"(a) Demand Regularizer $\mathcal{D}(Z)$", ha="center", va="center", fontsize=8.2, color="#334155", zorder=3)

    # Sub-panel (b): Supply Regularizer S(H, sg(Z))
    ax.text(10.66, 3.16, "Supply Regularizer", ha="center", va="center", fontsize=8.8, fontweight="bold", color=PAPER_PALETTE["ink"], zorder=3)
    h_box = cv.add_math_box(9.38, 2.52, 0.62, 0.36, eq=r"$H$", style="ice_blue", rx=0.06, eq_size=10.2)
    z_box = cv.add_math_box(9.38, 2.02, 0.62, 0.36, eq=r"$Z$", style="rose_pink", rx=0.06, eq_size=10.2)
    eq_box = cv.add_math_box(
        10.38, 1.98, 1.18, 0.90,
        title="", eq=r"$k = \min\{k_{\mathrm{exc}}, k_{\mathrm{tr}}\}$" + "\n" + r"$q = \sqrt{q_{\mathrm{reg}}\, q_{\mathrm{exc}}}$",
        style="ice_soft", border=True, lw=0.85, rx=0.08, eq_size=7.4,
    )
    ax.text(11.98, 2.43, r"$\mathcal{S}$", ha="center", va="center", fontsize=12.5, color=PAPER_PALETTE["ink"], zorder=3)
    cv.add_arrow(h_box.e, (eq_box.x - 0.02, 2.70), color="#4A90C2", lw=0.9, head_scale=6.0)
    cv.add_arrow(z_box.e, (eq_box.x - 0.02, 2.20), color="#C0392B", lw=0.9, stop_grad="cross", sg_pos=(10.18, 2.20), sg_text="sg", sg_offset=(0.0, -0.19), head_scale=6.0)
    cv.add_arrow(eq_box.e, (11.82, 2.43), color="#4A90C2", lw=0.9, head_scale=6.0)
    ax.text(10.66, 1.38, r"(b) Supply Regularizer $\mathcal{S}(H, \mathrm{sg}(Z))$", ha="center", va="center", fontsize=8.2, color="#334155", zorder=3)

    if save_stem is not None:
        _save_multi(fig, save_stem)
    return fig


def _save_multi(fig: plt.Figure, save_stem: Path, formats: Sequence[str] = (".pdf", ".svg", ".png")) -> None:
    save_stem = Path(save_stem)
    save_stem.parent.mkdir(parents=True, exist_ok=True)
    for ext in formats:
        out = save_stem.with_suffix(ext)
        fig.savefig(out)
        print(f"Saved: {out}")


def main() -> None:
    parser = argparse.ArgumentParser(description="LaTeX-grade serif/STIX architecture diagram engine (v2).")
    parser.add_argument("--demo", action="store_true", help="Generate SADL mechanism & Looped Flows diagrams.")
    parser.add_argument("--more", action="store_true", help="Generate Wavelet Video pipeline & SADL overview.")
    parser.add_argument("--all", action="store_true", help="Generate all 4 flagship architecture diagrams.")
    parser.add_argument("--outdir", type=Path, default=Path("./demo_figs"), help="Output directory.")
    args = parser.parse_args()

    ran = False
    if args.demo or args.all:
        f1 = build_sadl_mechanism_demo(args.outdir / "showcase_arch_sadl_mechanism")
        plt.close(f1)
        f2 = build_looped_flow_demo(args.outdir / "showcase_arch_looped_flow")
        plt.close(f2)
        ran = True
    if args.more or args.all:
        f3 = build_wavelet_pipeline_demo(args.outdir / "showcase_arch_wavelet_pipeline")
        plt.close(f3)
        f4 = build_sadl_overview_demo(args.outdir / "showcase_arch_sadl_overview")
        plt.close(f4)
        ran = True
    if not ran:
        parser.print_help()


if __name__ == "__main__":
    main()
