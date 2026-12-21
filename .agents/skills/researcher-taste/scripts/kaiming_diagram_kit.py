#!/usr/bin/env python3
"""
kaiming_diagram_kit.py — Programmatic vector SVG diagram engine for ML/AI papers.

Designed for top-conference method & mechanism diagrams (GroupNorm 3D tensor cubes,
MAE patchified grids & asymmetric encoder–decoder trapezoids, Transformer stacks,
residual skip operators, and stop-grad arrows) using unified researcher-taste tokens.

Features:
- Pure Python stdlib SVG builder (zero Graphviz/TikZ/browser dependency).
- Exact Node anchor geometry (.n/.s/.e/.w/.center/.port) for symmetric alignment.
- Lightweight math markup -> SVG <tspan> subscripts/superscripts with italic vars.
- True 3D isometric tensor cubes with back-to-front painter's order, 3-tone shading,
  selective voxel/slice highlighting, and axis labels (N, C, H,W).
- Automatic high-DPI PNG rasterization via `resvg_py` for visual self-critique!

CLI Usage:
    uv run --with resvg-py kaiming_diagram_kit.py --demo --outdir ./demo_figs
"""

from __future__ import annotations

import argparse
import base64
import html
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List, Optional, Sequence, Set, Tuple

__all__ = [
    "PALETTE",
    "STYLES",
    "MACARON_STYLES",
    "Node",
    "DiagramCanvas",
    "format_math_svg",
    "build_groupnorm_cubes_demo",
    "build_mae_architecture_demo",
    "build_cvpr_architecture_demo",
]

PALETTE = {
    "crimson": "#C44E52",
    "blue": "#2B6CB0",
    "teal": "#2A9D8F",
    "amber": "#D97706",
    "purple": "#6B46C1",
    "slate": "#718096",
    "charcoal": "#2D3748",
    "grid": "#CBD5E0",
    "gray_fill": "#EBEBEB",
    "border": "#E2E8F0",
    # Modern CVPR Macaron / Morandi editorial palette
    "navy": "#1B3B6F",
    "sage": "#5A8F49",
    "lavender": "#7C5EA8",
    "peach": "#C97A2B",
    "sky": "#4A7BB7",
    "rose": "#C25959",
    "green_ok": "#2E9B5B",
    "red_err": "#D64545",
}

MACARON_STYLES = {
    "sage":     {"fill": "#EDF6E8", "grad": ("#F5FAF2", "#DCECD4"), "stroke": "#6EA05C", "text": "#2F5B24", "sub": "#547B46", "sw": 1.35},
    "lavender": {"fill": "#F1EDF8", "grad": ("#F7F4FC", "#DFD5F0"), "stroke": "#8A6FB4", "text": "#49326E", "sub": "#6D5494", "sw": 1.35},
    "peach":    {"fill": "#FEF6E4", "grad": ("#FFFBF0", "#F8E5BE"), "stroke": "#D89A3C", "text": "#7C4D0E", "sub": "#A86C1F", "sw": 1.35},
    "cream":    {"fill": "#FFFBEB", "grad": ("#FFFDF5", "#F9F0C8"), "stroke": "#D1B159", "text": "#6B5516", "sub": "#927728", "sw": 1.25},
    "sky":      {"fill": "#EBF3FC", "grad": ("#F5F9FE", "#D3E4F8"), "stroke": "#5686BF", "text": "#1E4676", "sub": "#3E6CA3", "sw": 1.35},
    "rose":     {"fill": "#FBEAEA", "grad": ("#FDF4F4", "#F2D2D2"), "stroke": "#C66363", "text": "#7F2626", "sub": "#AE4848", "sw": 1.35},
    "navy":     {"fill": "#E8EEF7", "grad": ("#2B508A", "#1B3B6F"), "stroke": "#1B3B6F", "text": "#FFFFFF", "sub": "#DBEAFE", "sw": 1.35},
}

STYLES = {
    "ours":     {"fill": "#FDF2F2", "stroke": "#C44E52", "text": "#A63338", "sub": "#C44E52", "sw": 1.6},
    "baseline": {"fill": "#EBF4FF", "stroke": "#2B6CB0", "text": "#1E4E8C", "sub": "#2B6CB0", "sw": 1.4},
    "teal":     {"fill": "#E6F5F3", "stroke": "#2A9D8F", "text": "#1F7A6F", "sub": "#2A9D8F", "sw": 1.4},
    "amber":    {"fill": "#FEF6E7", "stroke": "#D97706", "text": "#92400E", "sub": "#B45309", "sw": 1.4},
    "purple":   {"fill": "#F3EEFF", "stroke": "#6B46C1", "text": "#4C1D95", "sub": "#6B46C1", "sw": 1.4},
    "neutral":  {"fill": "#F8FAFC", "stroke": "#2D3748", "text": "#2D3748", "sub": "#64748B", "sw": 1.25},
    "muted":    {"fill": "#F1F5F9", "stroke": "#94A3B8", "text": "#334155", "sub": "#64748B", "sw": 1.2},
    "frozen":   {"fill": "#F8FAFC", "stroke": "#718096", "text": "#475569", "sub": "#718096", "sw": 1.35},
    "dark":     {"fill": "#2D3748", "stroke": "#2D3748", "text": "#FFFFFF", "sub": "#CBD5E0", "sw": 1.3},
    **MACARON_STYLES,
}


def _hex_to_rgb(hx: str) -> Tuple[int, int, int]:
    hx = hx.lstrip("#")
    return int(hx[0:2], 16), int(hx[2:4], 16), int(hx[4:6], 16)


def _shade_hex(hx: str, factor: float) -> str:
    """Lighten (factor > 1) or darken (factor < 1) a hex color cleanly."""
    r, g, b = _hex_to_rgb(hx)
    if factor >= 1.0:
        t = min(1.0, factor - 1.0)
        r = int(round(r + (255 - r) * t))
        g = int(round(g + (255 - g) * t))
        b = int(round(b + (255 - b) * t))
    else:
        r = int(round(r * factor))
        g = int(round(g * factor))
        b = int(round(b * factor))
    r, g, b = max(0, min(255, r)), max(0, min(255, g)), max(0, min(255, b))
    return f"#{r:02X}{g:02X}{b:02X}"


_MATH_TOKEN_RE = re.compile(r"([A-Za-z])_\{([^}]+)\}|([A-Za-z])_([A-Za-z0-9]+)|([A-Za-z])\^\{([^}]+)\}|([A-Za-z])\^([A-Za-z0-9]+)")


def format_math_svg(text: str, base_size: float = 11.0) -> str:
    """Convert lightweight math tokens like f_q, L_{MSE}, x^2 into SVG <tspan> markup.

    Uses explicit dy reset after every sub/superscript so trailing text stays on baseline.
    """
    sub_size = round(base_size * 0.74, 2)
    out: List[str] = []
    pos = 0
    for m in _MATH_TOKEN_RE.finditer(text):
        out.append(html.escape(text[pos:m.start()]))
        if m.group(1) is not None or m.group(3) is not None:
            var = m.group(1) or m.group(3)
            sub = m.group(2) or m.group(4)
            shift = round(base_size * 0.22, 2)
            out.append(
                f'<tspan font-style="italic">{html.escape(var)}</tspan>'
                f'<tspan dy="{shift}" font-size="{sub_size}">{html.escape(sub)}</tspan>'
                f'<tspan dy="{-shift}" font-size="{base_size}">&#8203;</tspan>'
            )
        else:
            var = m.group(5) or m.group(7)
            sup = m.group(6) or m.group(8)
            shift = round(base_size * 0.30, 2)
            out.append(
                f'<tspan font-style="italic">{html.escape(var)}</tspan>'
                f'<tspan dy="{-shift}" font-size="{sub_size}">{html.escape(sup)}</tspan>'
                f'<tspan dy="{shift}" font-size="{base_size}">&#8203;</tspan>'
            )
        pos = m.end()
    out.append(html.escape(text[pos:]))
    return "".join(out)


@dataclass(frozen=True)
class Node:
    """Axis-aligned bounding box with exact port anchor helpers."""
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
    def center(self) -> Tuple[float, float]:
        return (self.cx, self.cy)

    @property
    def n(self) -> Tuple[float, float]:
        return (self.cx, self.y)

    @property
    def s(self) -> Tuple[float, float]:
        return (self.cx, self.y + self.h)

    @property
    def w_pt(self) -> Tuple[float, float]:
        return (self.x, self.cy)

    @property
    def e(self) -> Tuple[float, float]:
        return (self.x + self.w, self.cy)

    @property
    def nw(self) -> Tuple[float, float]:
        return (self.x, self.y)

    @property
    def ne(self) -> Tuple[float, float]:
        return (self.x + self.w, self.y)

    @property
    def sw(self) -> Tuple[float, float]:
        return (self.x, self.y + self.h)

    @property
    def se(self) -> Tuple[float, float]:
        return (self.x + self.w, self.y + self.h)

    def port(self, side: str, frac: float = 0.5) -> Tuple[float, float]:
        side = side.lower()
        if side == "n":
            return (self.x + frac * self.w, self.y)
        if side == "s":
            return (self.x + frac * self.w, self.y + self.h)
        if side == "w":
            return (self.x, self.y + frac * self.h)
        if side == "e":
            return (self.x + self.w, self.y + frac * self.h)
        raise ValueError(f"Unknown side: {side}")


class DiagramCanvas:
    """Minimal, crisp SVG diagram canvas aligned with researcher-taste design tokens."""

    def __init__(
        self,
        width: float,
        height: float,
        bg: str = "#FFFFFF",
        border: Optional[str] = "#E2E8F0",
        rx: float = 10.0,
        font_family: str = "Arial, Helvetica, DejaVu Sans, sans-serif",
    ) -> None:
        self.width = width
        self.height = height
        self.bg = bg
        self.border = border
        self.rx = rx
        self.font_family = font_family
        self.elements: List[str] = []

    def _color(self, c: str) -> str:
        return PALETTE.get(c, c)

    def _marker_id(self, c: str) -> str:
        if c in PALETTE:
            return f"arr-{c}"
        return "arr-charcoal"

    def _defs_svg(self) -> str:
        markers = []
        for name, hx in PALETTE.items():
            markers.append(
                f'<marker id="arr-{name}" viewBox="0 0 10 10" refX="8.2" refY="5" '
                f'markerWidth="5.8" markerHeight="5.8" orient="auto-start-reverse">'
                f'<path d="M 0 1.5 L 8.6 5 L 0 8.5 z" fill="{hx}"/></marker>'
            )
        grads = []
        for name, st in MACARON_STYLES.items():
            c0, c1 = st["grad"]
            grads.append(
                f'<linearGradient id="grad-{name}" x1="0" y1="0" x2="0" y2="1">'
                f'<stop offset="0%" stop-color="{c0}"/>'
                f'<stop offset="100%" stop-color="{c1}"/>'
                f'</linearGradient>'
            )
        hatch = (
            '<pattern id="hatch-mask" width="6" height="6" patternTransform="rotate(45 0 0)" '
            'patternUnits="userSpaceOnUse">'
            '<line x1="0" y1="0" x2="0" y2="6" stroke="#CBD5E0" stroke-width="1.3"/>'
            '</pattern>\n  '
            '<pattern id="hatch-amber" width="6" height="6" patternTransform="rotate(45 0 0)" '
            'patternUnits="userSpaceOnUse">'
            '<line x1="0" y1="0" x2="0" y2="6" stroke="#D99262" stroke-width="1.4" opacity="0.65"/>'
            '</pattern>'
        )
        return "<defs>\n  " + "\n  ".join(markers) + "\n  " + "\n  ".join(grads) + "\n  " + hatch + "\n</defs>"

    def add_raw(self, svg_fragment: str) -> None:
        self.elements.append(svg_fragment)

    def add_text(
        self,
        x: float,
        y: float,
        text: str,
        size: float = 11.0,
        color: str = "charcoal",
        weight: str = "normal",
        anchor: str = "middle",
        style: str = "normal",
        math: bool = False,
        mono: bool = False,
        opacity: float = 1.0,
    ) -> None:
        col = self._color(color)
        content = format_math_svg(text, base_size=size) if math else html.escape(text)
        ff = ' font-family="Consolas, DejaVu Sans Mono, monospace"' if mono else ""
        op = f' opacity="{opacity}"' if opacity < 1.0 else ""
        fs = f' font-style="{style}"' if style != "normal" else ""
        self.elements.append(
            f'<text x="{x:.1f}" y="{y:.1f}" text-anchor="{anchor}" font-size="{size}" '
            f'font-weight="{weight}" fill="{col}"{fs}{ff}{op}>{content}</text>'
        )

    def add_divider(
        self,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        color: str = "grid",
        lw: float = 1.0,
        dashed: bool = True,
    ) -> None:
        col = self._color(color)
        da = ' stroke-dasharray="4,4"' if dashed else ""
        self.elements.append(
            f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
            f'stroke="{col}" stroke-width="{lw}"{da}/>'
        )

    def add_panel(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        title: str = "",
        tag: str = "",
        title_color: str = "charcoal",
        bg: str = "none",
        border: str = "none",
        rx: float = 8.0,
        dashed: bool = False,
    ) -> Node:
        fill = "none" if bg == "none" else self._color(bg)
        stroke = "none" if border == "none" else self._color(border)
        da = ' stroke-dasharray="4,3"' if dashed else ""
        if fill != "none" or stroke != "none":
            self.elements.append(
                f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" '
                f'rx="{rx:.1f}" fill="{fill}" stroke="{stroke}" stroke-width="1.1"{da}/>'
            )
        if tag:
            self.add_text(x + 12, y + 18, tag, size=11, color=title_color, weight="bold", anchor="start")
        if title:
            tx = x + 32 if tag else x + w / 2
            ta = "start" if tag else "middle"
            self.add_text(tx, y + 18, title, size=11, color=title_color, weight="bold", anchor=ta)
        return Node(x, y, w, h)

    def add_box(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        title: str,
        subtitle: str = "",
        style: str = "neutral",
        dashed: bool = False,
        rx: float = 6.0,
        title_size: float = 11.0,
        sub_size: float = 8.8,
        math: bool = False,
    ) -> Node:
        st = STYLES.get(style, STYLES["neutral"])
        da = ' stroke-dasharray="4,2.5"' if (dashed or style == "frozen") else ""
        self.elements.append(
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx:.1f}" '
            f'fill="{st["fill"]}" stroke="{st["stroke"]}" stroke-width="{st["sw"]}"{da}/>'
        )
        cx, cy = x + 0.5 * w, y + 0.5 * h
        if subtitle:
            self.add_text(cx, cy - 2.5, title, size=title_size, color=st["text"], weight="bold", math=math)
            self.add_text(cx, cy + sub_size + 2.2, subtitle, size=sub_size, color=st["sub"], math=math)
        else:
            self.add_text(cx, cy + title_size * 0.35, title, size=title_size, color=st["text"], weight="bold", math=math)
        return Node(x, y, w, h)

    def add_stack(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        layers: int = 3,
        dx: float = 4.0,
        dy: float = -4.0,
        title: str = "",
        subtitle: str = "",
        style: str = "baseline",
        rx: float = 6.0,
    ) -> Node:
        """Draw a stacked module deck (e.g., ViT Encoder x 24)."""
        st = STYLES.get(style, STYLES["baseline"])
        for i in range(layers - 1, 0, -1):
            self.elements.append(
                f'<rect x="{x + i * dx:.1f}" y="{y + i * dy:.1f}" width="{w:.1f}" height="{h:.1f}" '
                f'rx="{rx:.1f}" fill="{_shade_hex(st["fill"], 0.97)}" stroke="{st["stroke"]}" '
                f'stroke-width="{st["sw"] * 0.75:.2f}" opacity="{0.65 + 0.1 * (layers - i):.2f}"/>'
            )
        return self.add_box(x, y, w, h, title=title, subtitle=subtitle, style=style, rx=rx)

    def add_trapezoid(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        narrow_ratio: float = 0.56,
        direction: str = "right",
        title: str = "",
        subtitle: str = "",
        style: str = "baseline",
        title_size: float = 10.5,
        sub_size: float = 8.5,
    ) -> Node:
        """Draw a clean symmetric encoder/decoder trapezoid (MAE / U-Net style)."""
        st = STYLES.get(style, STYLES["baseline"])
        pad_h = 0.5 * h * (1.0 - narrow_ratio)
        pad_w = 0.5 * w * (1.0 - narrow_ratio)
        if direction == "right":
            pts = [(x, y), (x + w, y + pad_h), (x + w, y + h - pad_h), (x, y + h)]
        elif direction == "left":
            pts = [(x, y + pad_h), (x + w, y), (x + w, y + h), (x, y + h - pad_h)]
        elif direction == "up":
            pts = [(x + pad_w, y), (x + w - pad_w, y), (x + w, y + h), (x, y + h)]
        elif direction == "down":
            pts = [(x, y), (x + w, y), (x + w - pad_w, y + h), (x + pad_w, y + h)]
        else:
            raise ValueError(f"Unknown trapezoid direction: {direction}")
        pts_str = " ".join(f"{px:.1f},{py:.1f}" for px, py in pts)
        self.elements.append(
            f'<polygon points="{pts_str}" fill="{st["fill"]}" stroke="{st["stroke"]}" '
            f'stroke-width="{st["sw"]}" stroke-linejoin="round"/>'
        )
        cx, cy = x + 0.5 * w, y + 0.5 * h
        if subtitle:
            self.add_text(cx, cy - 2.0, title, size=title_size, color=st["text"], weight="bold")
            self.add_text(cx, cy + sub_size + 2.5, subtitle, size=sub_size, color=st["sub"])
        elif title:
            self.add_text(cx, cy + title_size * 0.35, title, size=title_size, color=st["text"], weight="bold")
        return Node(x, y, w, h)

    def add_op_circle(
        self,
        cx: float,
        cy: float,
        r: float = 11.0,
        symbol: str = "+",
        style: str = "ours",
    ) -> Node:
        st = STYLES.get(style, STYLES["ours"])
        self.elements.append(
            f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r:.1f}" fill="{st["fill"]}" '
            f'stroke="{st["stroke"]}" stroke-width="{st["sw"]}"/>'
        )
        self.add_text(cx, cy + 4.3, symbol, size=13, color=st["text"], weight="bold")
        return Node(cx - r, cy - r, 2 * r, 2 * r)

    def add_patch_grid(
        self,
        x: float,
        y: float,
        rows: int = 4,
        cols: int = 4,
        cell: float = 16.0,
        gap: float = 2.0,
        masked: Optional[Set[Tuple[int, int]]] = None,
        tile_colors: Optional[Sequence[str]] = None,
        label_below: str = "",
        reconstructed: bool = False,
    ) -> Node:
        """Draw a patchified image grid (MAE/ViT style) with optional hatched masked cells."""
        masked_set = masked or set()
        default_tiles = [
            "#6BAED6", "#9ECAE1", "#74C476", "#A1D99B",
            "#4292C6", "#FD8D3C", "#FDBE85", "#9E9AC8",
            "#2B6CB0", "#E6550D", "#31A354", "#756BB1",
            "#6BAED6", "#FDD0A2", "#74C476", "#BCBDDC",
        ]
        palette_list = list(tile_colors) if tile_colors else default_tiles
        total_w = cols * cell + (cols - 1) * gap
        total_h = rows * cell + (rows - 1) * gap

        # Subtle backing frame
        self.elements.append(
            f'<rect x="{x - 3:.1f}" y="{y - 3:.1f}" width="{total_w + 6:.1f}" height="{total_h + 6:.1f}" '
            f'rx="4" fill="#FFFFFF" stroke="#CBD5E0" stroke-width="0.9"/>'
        )
        for r in range(rows):
            for c in range(cols):
                px = x + c * (cell + gap)
                py = y + r * (cell + gap)
                is_masked = (r, c) in masked_set
                idx = (r * cols + c) % len(palette_list)
                if is_masked and not reconstructed:
                    self.elements.append(
                        f'<rect x="{px:.1f}" y="{py:.1f}" width="{cell:.1f}" height="{cell:.1f}" '
                        f'rx="1.8" fill="#F1F5F9" stroke="#CBD5E0" stroke-width="0.7"/>'
                    )
                    self.elements.append(
                        f'<rect x="{px:.1f}" y="{py:.1f}" width="{cell:.1f}" height="{cell:.1f}" '
                        f'rx="1.8" fill="url(#hatch-mask)" opacity="0.75"/>'
                    )
                else:
                    fill_col = palette_list[idx]
                    stroke_col = PALETTE["crimson"] if (is_masked and reconstructed) else _shade_hex(fill_col, 0.85)
                    sw = 1.2 if (is_masked and reconstructed) else 0.55
                    op = 0.72 if (is_masked and reconstructed) else 0.88
                    self.elements.append(
                        f'<rect x="{px:.1f}" y="{py:.1f}" width="{cell:.1f}" height="{cell:.1f}" '
                        f'rx="1.8" fill="{fill_col}" stroke="{stroke_col}" stroke-width="{sw}" opacity="{op}"/>'
                    )
        if label_below:
            self.add_text(x + 0.5 * total_w, y + total_h + 17, label_below, size=9.2, color="charcoal", weight="bold")
        return Node(x - 3, y - 3, total_w + 6, total_h + 6)

    def add_token_sequence(
        self,
        x: float,
        y: float,
        tokens: Sequence[Tuple[str, str, bool]],
        token_w: float = 13.0,
        token_h: float = 18.0,
        gap: float = 2.5,
        vertical: bool = False,
        label_below: str = "",
    ) -> Node:
        """Draw a sequence of colored or dashed mask tokens.

        Each token tuple: (fill_color_hex, short_label, is_dashed_mask)
        """
        n = len(tokens)
        total_w = token_w if vertical else n * token_w + max(0, n - 1) * gap
        total_h = n * token_h + max(0, n - 1) * gap if vertical else token_h
        for i, (fill_hx, lbl, is_mask) in enumerate(tokens):
            tx = x if vertical else x + i * (token_w + gap)
            ty = y + i * (token_h + gap) if vertical else y
            stroke = "#94A3B8" if is_mask else _shade_hex(fill_hx, 0.78)
            da = ' stroke-dasharray="2.5,2"' if is_mask else ""
            self.elements.append(
                f'<rect x="{tx:.1f}" y="{ty:.1f}" width="{token_w:.1f}" height="{token_h:.1f}" '
                f'rx="2.5" fill="{fill_hx}" stroke="{stroke}" stroke-width="0.9"{da}/>'
            )
            if lbl:
                tcol = "#64748B" if is_mask else "#FFFFFF"
                self.add_text(tx + 0.5 * token_w, ty + 0.5 * token_h + 3.0, lbl, size=7.2, color=tcol, weight="bold")
        if label_below:
            self.add_text(x + 0.5 * total_w, y + total_h + 15, label_below, size=8.6, color="slate")
        return Node(x, y, total_w, total_h)

    def add_tensor_cube(
        self,
        x: float,
        y: float,
        w: float = 78.0,
        h: float = 70.0,
        depth_x: float = 34.0,
        depth_y: float = -24.0,
        nx: int = 4,
        ny: int = 3,
        nz: int = 4,
        highlight_fn: Optional[Callable[[int, int, int], bool]] = None,
        base_color: str = "#EDF2F7",
        highlight_color: str = "#2B6CB0",
        edge_color: str = "#64748B",
        axis_labels: Tuple[str, str, str] = ("C", "H, W", "N"),
        title: str = "",
        subtitle: str = "",
        title_color: str = "charcoal",
    ) -> Node:
        """Draw a true 3D isometric (N, C, H,W) tensor cube with selective voxel highlighting.

        Coordinate convention:
          ix in [0, nx-1] -> horizontal left-to-right (C axis)
          iy in [0, ny-1] -> vertical bottom-to-top (H, W spatial axis)
          iz in [0, nz-1] -> depth front-to-back (N batch axis)
        """
        dx, dy = w / nx, h / ny
        ox, oy = depth_x / nz, depth_y / nz

        def _pt(ix: float, iy: float, iz: float) -> Tuple[float, float]:
            return (x + ix * dx + iz * ox, y + h - iy * dy + iz * oy)

        def _poly(pts: Sequence[Tuple[float, float]], fill: str, stroke: str, sw: float = 0.65) -> None:
            ps = " ".join(f"{px:.1f},{py:.1f}" for px, py in pts)
            self.elements.append(
                f'<polygon points="{ps}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}" stroke-linejoin="round"/>'
            )

        # Back-to-front painter's order so nearer voxels cleanly occlude farther ones
        for iz in range(nz - 1, -1, -1):
            for iy in range(ny):
                for ix in range(nx):
                    active = bool(highlight_fn(ix, iy, iz)) if highlight_fn else False
                    c_base = highlight_color if active else base_color
                    c_front = _shade_hex(c_base, 1.00 if active else 0.98)
                    c_top = _shade_hex(c_base, 1.24 if active else 1.04)
                    c_right = _shade_hex(c_base, 0.78 if active else 0.89)
                    sc = _shade_hex(highlight_color, 0.65) if active else edge_color
                    sw = 0.75 if active else 0.50

                    # Front face (iz == 0 always visible; draw internal front when active or edge)
                    if iz == 0:
                        _poly([_pt(ix, iy, iz), _pt(ix + 1, iy, iz), _pt(ix + 1, iy + 1, iz), _pt(ix, iy + 1, iz)], c_front, sc, sw)
                    # Top face
                    if iy == ny - 1:
                        _poly([_pt(ix, iy + 1, iz), _pt(ix + 1, iy + 1, iz), _pt(ix + 1, iy + 1, iz + 1), _pt(ix, iy + 1, iz + 1)], c_top, sc, sw)
                    # Right face
                    if ix == nx - 1:
                        _poly([_pt(ix + 1, iy, iz), _pt(ix + 1, iy, iz + 1), _pt(ix + 1, iy + 1, iz + 1), _pt(ix + 1, iy + 1, iz)], c_right, sc, sw)

        # Clean outer silhouette emphasis
        outline = [
            _pt(0, 0, 0), _pt(nx, 0, 0), _pt(nx, 0, nz),
            _pt(nx, ny, nz), _pt(0, ny, nz), _pt(0, ny, 0),
        ]
        self.elements.append(
            f'<polygon points="{" ".join(f"{p[0]:.1f},{p[1]:.1f}" for p in outline)}" '
            f'fill="none" stroke="{PALETTE["charcoal"]}" stroke-width="1.15" stroke-linejoin="round"/>'
        )
        # Internal three visible outer ridge lines
        corner = _pt(nx, ny, 0)
        for tgt in (_pt(0, ny, 0), _pt(nx, 0, 0), _pt(nx, ny, nz)):
            self.elements.append(
                f'<line x1="{corner[0]:.1f}" y1="{corner[1]:.1f}" x2="{tgt[0]:.1f}" y2="{tgt[1]:.1f}" '
                f'stroke="{PALETTE["charcoal"]}" stroke-width="0.95"/>'
            )

        # Axis labels (C, H,W, N)
        lbl_c, lbl_hw, lbl_n = axis_labels
        if lbl_c:
            self.add_text(x + 0.5 * w, y + h + 13.5, lbl_c, size=8.6, color="slate", style="italic")
        if lbl_hw:
            self.add_text(x - 6, y + 0.5 * h + 3, lbl_hw, size=7.8, color="slate", anchor="end", style="italic")
        if lbl_n:
            self.add_text(x + w + 0.55 * depth_x + 5, y + h + 0.5 * depth_y + 7, lbl_n, size=8.6, color="slate", anchor="start", style="italic")

        # Title & subtitle below cube
        cx_all = x + 0.5 * (w + depth_x) - 4
        if title:
            self.add_text(cx_all, y + h + 32, title, size=10.5, color=title_color, weight="bold")
        if subtitle:
            self.add_text(cx_all, y + h + 46, subtitle, size=8.3, color="slate")

        return Node(x, y + depth_y, w + depth_x, h - depth_y)

    # ------------------------------------------------------------------
    # Modern CVPR Editorial / Macaron Architecture Primitives
    # ------------------------------------------------------------------

    def _add_soft_shadow(self, x: float, y: float, w: float, h: float, rx: float = 8.0, dx: float = 1.5, dy: float = 2.6, opacity: float = 0.065) -> None:
        """Deterministic soft drop shadow (works identically in resvg, browsers, and GitHub)."""
        self.elements.append(
            f'<rect x="{x + dx:.1f}" y="{y + dy:.1f}" width="{w:.1f}" height="{h:.1f}" '
            f'rx="{rx:.1f}" fill="#0F172A" opacity="{opacity:.3f}"/>'
        )

    def add_icon(self, cx: float, cy: float, kind: str, size: float = 14.0) -> None:
        """Pure-vector academic micro-icons (zero broken OS emoji dependencies)."""
        s = size / 14.0
        if kind == "flame":
            self.elements.append(
                f'<g transform="translate({cx:.1f},{cy:.1f}) scale({s:.2f})">'
                '<path d="M 0 -7.2 C 3.2 -4.2, 5.4 -1.4, 5.0 2.2 C 4.6 5.2, 2.5 7.0, 0 7.0 '
                'C -2.5 7.0, -4.8 5.1, -4.9 2.0 C -5.0 -0.8, -3.3 -2.6, -2.0 -4.1 '
                'C -1.8 -2.3, -0.7 -1.6, -0.4 -2.2 C -0.6 -4.0, -0.3 -5.6, 0 -7.2 Z" '
                'fill="#EF6C33" stroke="#B93815" stroke-width="0.65" stroke-linejoin="round"/>'
                '<path d="M 0 -1.5 C 1.5 0.2, 2.3 1.7, 2.1 3.4 C 1.9 4.9, 1.0 5.6, 0 5.6 '
                'C -1.1 5.6, -2.1 4.7, -2.1 3.2 C -2.1 1.7, -1.1 0.1, 0 -1.5 Z" fill="#FDE047"/>'
                '</g>'
            )
        elif kind == "snowflake":
            arms = []
            for deg in (0, 60, 120):
                arms.append(
                    f'<g transform="rotate({deg})">'
                    '<line x1="0" y1="-6.4" x2="0" y2="6.4" stroke="#3B82F6" stroke-width="1.3" stroke-linecap="round"/>'
                    '<path d="M -1.8 -4.4 L 0 -2.8 L 1.8 -4.4" fill="none" stroke="#3B82F6" stroke-width="1.05" stroke-linecap="round"/>'
                    '<path d="M -1.8 4.4 L 0 2.8 L 1.8 4.4" fill="none" stroke="#3B82F6" stroke-width="1.05" stroke-linecap="round"/>'
                    '</g>'
                )
            self.elements.append(
                f'<g transform="translate({cx:.1f},{cy:.1f}) scale({s:.2f})">'
                + "".join(arms)
                + '<circle cx="0" cy="0" r="1.4" fill="#DBEAFE" stroke="#3B82F6" stroke-width="0.7"/></g>'
            )
        elif kind == "check":
            self.elements.append(
                f'<g transform="translate({cx:.1f},{cy:.1f}) scale({s:.2f})">'
                '<circle cx="0" cy="0" r="6.2" fill="#2E9B5B"/>'
                '<path d="M -3.0 0.2 L -0.9 2.3 L 3.2 -2.2" fill="none" stroke="#FFFFFF" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/>'
                '</g>'
            )
        elif kind == "cross":
            self.elements.append(
                f'<g transform="translate({cx:.1f},{cy:.1f}) scale({s:.2f})">'
                '<circle cx="0" cy="0" r="6.2" fill="#D64545"/>'
                '<path d="M -2.5 -2.5 L 2.5 2.5 M 2.5 -2.5 L -2.5 2.5" stroke="#FFFFFF" stroke-width="1.7" stroke-linecap="round"/>'
                '</g>'
            )
        elif kind == "bulb":
            self.elements.append(
                f'<g transform="translate({cx:.1f},{cy:.1f}) scale({s:.2f})">'
                '<circle cx="0" cy="-1.2" r="4.6" fill="#FDE68A" stroke="#D97706" stroke-width="1.0"/>'
                '<rect x="-2.1" y="3.2" width="4.2" height="2.6" rx="1" fill="#CBD5E0" stroke="#64748B" stroke-width="0.6"/>'
                '<line x1="0" y1="-7.6" x2="0" y2="-6.6" stroke="#D97706" stroke-width="1.0" stroke-linecap="round"/>'
                '<line x1="6.4" y1="-3.0" x2="5.4" y2="-2.5" stroke="#D97706" stroke-width="1.0" stroke-linecap="round"/>'
                '<line x1="-6.4" y1="-3.0" x2="-5.4" y2="-2.5" stroke="#D97706" stroke-width="1.0" stroke-linecap="round"/>'
                '</g>'
            )
        elif kind == "robot":
            self.elements.append(
                f'<g transform="translate({cx:.1f},{cy:.1f}) scale({s:.2f})">'
                '<line x1="0" y1="-7.0" x2="0" y2="-4.6" stroke="#2B6CB0" stroke-width="1.1"/>'
                '<circle cx="0" cy="-7.6" r="1.3" fill="#C44E52"/>'
                '<rect x="-6.0" y="-4.6" width="12.0" height="9.2" rx="2.6" fill="#DBEAFE" stroke="#2B6CB0" stroke-width="1.2"/>'
                '<circle cx="-2.4" cy="-0.3" r="1.25" fill="#1E4676"/>'
                '<circle cx="2.4" cy="-0.3" r="1.25" fill="#1E4676"/>'
                '<line x1="-2.2" y1="2.4" x2="2.2" y2="2.4" stroke="#2B6CB0" stroke-width="1.0" stroke-linecap="round"/>'
                '</g>'
            )
        elif kind == "image":
            self.elements.append(
                f'<g transform="translate({cx:.1f},{cy:.1f}) scale({s:.2f})">'
                '<rect x="-6.0" y="-5.0" width="12.0" height="10.0" rx="1.8" fill="#EBF3FC" stroke="#4A7BB7" stroke-width="1.1"/>'
                '<circle cx="-2.6" cy="-2.0" r="1.3" fill="#F59E0B"/>'
                '<path d="M -5.0 3.6 L -1.2 -0.6 L 1.6 2.0 L 3.4 0.3 L 5.0 3.6 Z" fill="#5A9E6F"/>'
                '</g>'
            )
        else:
            raise ValueError(f"Unknown icon kind: {kind}")

    def add_stage_box(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        title: str = "",
        icon: Optional[str] = None,
        style: str = "lavender",
        dashed: bool = True,
        shadow: bool = True,
        rx: float = 12.0,
        title_size: float = 11.2,
        title_align: str = "left",
        title_italic: bool = True,
    ) -> Node:
        """Soft Macaron pastel container zone (GUIDE / FMLR / Customized Fusion style)."""
        st = STYLES.get(style, STYLES["lavender"])
        if shadow:
            self._add_soft_shadow(x, y, w, h, rx=rx, dx=1.6, dy=2.8, opacity=0.06)
        da = ' stroke-dasharray="4.5,3"' if dashed else ""
        self.elements.append(
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx:.1f}" '
            f'fill="{st["fill"]}" stroke="{st["stroke"]}" stroke-width="{st["sw"]}"{da}/>'
        )
        if title:
            fstyle = "italic" if title_italic else "normal"
            if title_align == "center":
                tx = x + 0.5 * w + (9.0 if icon else 0.0)
                if icon:
                    self.add_icon(x + 0.5 * w - max(36.0, len(title) * 3.1), y + 17.5, icon, size=14.5)
                self.add_text(tx, y + 21.5, title, size=title_size, color=st["text"], weight="bold", anchor="middle", style=fstyle)
            else:
                tx = x + (31.0 if icon else 14.0)
                if icon:
                    self.add_icon(x + 17.5, y + 17.5, icon, size=14.5)
                self.add_text(tx, y + 21.5, title, size=title_size, color=st["text"], weight="bold", anchor="start", style=fstyle)
        return Node(x, y, w, h)

    def add_layer_bar(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        title: str,
        style: str = "lavender",
        gradient: bool = True,
        shadow: bool = True,
        rx: float = 8.0,
        font_size: float = 9.8,
        italic: bool = True,
        math: bool = False,
    ) -> Node:
        """Wide rounded pastel gradient bar for Transformer / Encoder / Fusion layers."""
        st = STYLES.get(style, STYLES["lavender"])
        if shadow:
            self._add_soft_shadow(x, y, w, h, rx=rx, dx=0.8, dy=1.6, opacity=0.055)
        fill_attr = f"url(#grad-{style})" if (gradient and style in MACARON_STYLES) else st["fill"]
        self.elements.append(
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx:.1f}" '
            f'fill="{fill_attr}" stroke="{st["stroke"]}" stroke-width="1.05"/>'
        )
        self.add_text(
            x + 0.5 * w, y + 0.5 * h + font_size * 0.35, title,
            size=font_size, color=st["text"], weight="bold",
            style="italic" if italic else "normal", math=math,
        )
        return Node(x, y, w, h)

    def add_token_row(
        self,
        x: float,
        y: float,
        count: int,
        size: float = 15.0,
        gap: float = 4.0,
        fill: str = "#DCEAD4",
        stroke: str = "#6EA05C",
        labels: Optional[Sequence[str]] = None,
        label_color: str = "#2D3748",
        vertical: bool = False,
        group_box: bool = False,
        group_dashed: bool = True,
        rx: float = 3.5,
    ) -> Node:
        """Row/column of crisp rounded token squares with optional dashed grouping frame."""
        tw = size if vertical else count * size + max(0, count - 1) * gap
        th = count * size + max(0, count - 1) * gap if vertical else size
        if group_box:
            pad = 4.0
            da = ' stroke-dasharray="3,2.2"' if group_dashed else ""
            self.elements.append(
                f'<rect x="{x - pad:.1f}" y="{y - pad:.1f}" width="{tw + 2 * pad:.1f}" height="{th + 2 * pad:.1f}" '
                f'rx="{rx + 2:.1f}" fill="#FFFFFF" fill-opacity="0.6" stroke="{stroke}" stroke-width="0.95"{da}/>'
            )
        for i in range(count):
            tx = x if vertical else x + i * (size + gap)
            ty = y + i * (size + gap) if vertical else y
            self.elements.append(
                f'<rect x="{tx:.1f}" y="{ty:.1f}" width="{size:.1f}" height="{size:.1f}" '
                f'rx="{rx:.1f}" fill="{fill}" stroke="{stroke}" stroke-width="0.95"/>'
            )
            if labels and i < len(labels) and labels[i]:
                self.add_text(tx + 0.5 * size, ty + 0.5 * size + 2.8, labels[i], size=7.2, color=label_color, weight="bold")
        pad_out = 4.0 if group_box else 0.0
        return Node(x - pad_out, y - pad_out, tw + 2 * pad_out, th + 2 * pad_out)

    def add_feature_slabs(
        self,
        x: float,
        y: float,
        w: float = 18.0,
        h: float = 28.0,
        count: int = 4,
        dx: float = 4.5,
        dy: float = -2.8,
        colors: Optional[Sequence[str]] = None,
        label_below: str = "",
    ) -> Node:
        """Stacked translucent multi-channel feature slabs (Customized Fusion style)."""
        cols = list(colors) if colors else ["#93C5FD", "#A7F3D0", "#FDE68A", "#C4B5FD"]
        for i in range(count - 1, -1, -1):
            c = cols[i % len(cols)]
            self.elements.append(
                f'<rect x="{x + i * dx:.1f}" y="{y + i * dy:.1f}" width="{w:.1f}" height="{h:.1f}" '
                f'rx="2.5" fill="{c}" fill-opacity="0.82" stroke="{_shade_hex(c, 0.65)}" stroke-width="0.9"/>'
            )
        min_y = y + (count - 1) * dy
        max_x = x + w + (count - 1) * dx
        if label_below:
            self.add_text(0.5 * (x + max_x), y + h + 13, label_below, size=8.4, color="slate", math=True)
        return Node(x, min_y, max_x - x, y + h - min_y)

    def add_ribbon_arrow(
        self,
        x: float,
        y: float,
        length: float = 34.0,
        shaft_w: float = 11.0,
        head_w: float = 21.0,
        head_l: float = 12.0,
        direction: str = "right",
        fill: str = "#DFD5F0",
        stroke: str = "#8A6FB4",
        label: str = "",
        label_color: str = "lavender",
    ) -> Node:
        """Soft pastel block/ribbon arrow for major stage transitions or feedback paths."""
        hw_s, hw_h = 0.5 * shaft_w, 0.5 * head_w
        sl = length - head_l
        if direction == "right":
            pts = [
                (x, y - hw_s), (x + sl, y - hw_s), (x + sl, y - hw_h),
                (x + length, y),
                (x + sl, y + hw_h), (x + sl, y + hw_s), (x, y + hw_s),
            ]
            node = Node(x, y - hw_h, length, head_w)
        elif direction == "left":
            pts = [
                (x + length, y - hw_s), (x + head_l, y - hw_s), (x + head_l, y - hw_h),
                (x, y),
                (x + head_l, y + hw_h), (x + head_l, y + hw_s), (x + length, y + hw_s),
            ]
            node = Node(x, y - hw_h, length, head_w)
        elif direction == "down":
            pts = [
                (x - hw_s, y), (x + hw_s, y), (x + hw_s, y + sl),
                (x + hw_h, y + sl), (x, y + length), (x - hw_h, y + sl), (x - hw_s, y + sl),
            ]
            node = Node(x - hw_h, y, head_w, length)
        else:
            raise ValueError(f"Unsupported ribbon direction: {direction}")
        ps = " ".join(f"{px:.1f},{py:.1f}" for px, py in pts)
        self.elements.append(
            f'<polygon points="{ps}" fill="{fill}" stroke="{stroke}" stroke-width="1.05" stroke-linejoin="round"/>'
        )
        if label:
            self.add_text(node.cx, node.cy - (hw_h + 5 if direction in ("left", "right") else 0), label, size=8.0, color=label_color, weight="bold")
        return node

    def add_callout_pill(
        self,
        cx: float,
        cy: float,
        text: str,
        style: str = "sky",
        font_size: float = 8.4,
        pad_x: float = 10.0,
        pad_y: float = 4.5,
        italic: bool = False,
        math: bool = False,
    ) -> Node:
        """Crisp rounded pill badge (e.g., 'Context-aware Gate', '27% lower latency')."""
        st = STYLES.get(style, STYLES["sky"])
        est_w = max(46.0, len(text) * font_size * 0.54 + 2 * pad_x)
        h = font_size + 2 * pad_y
        x, y = cx - 0.5 * est_w, cy - 0.5 * h
        self.elements.append(
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{est_w:.1f}" height="{h:.1f}" rx="{0.5 * h:.1f}" '
            f'fill="{st["fill"]}" stroke="{st["stroke"]}" stroke-width="1.05"/>'
        )
        self.add_text(
            cx, cy + font_size * 0.34, text,
            size=font_size, color=st["text"], weight="bold",
            style="italic" if italic else "normal", math=math,
        )
        return Node(x, y, est_w, h)

    def add_embedded_image(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        img_path: Path | str,
        rx: float = 6.0,
        border: str = "#CBD5E0",
        label_below: str = "",
    ) -> Node:
        """Embed a local PNG/JPG image via base64 with rounded clipPath (for hybrid teasers)."""
        p = Path(img_path)
        mime = "image/jpeg" if p.suffix.lower() in (".jpg", ".jpeg") else "image/png"
        b64 = base64.b64encode(p.read_bytes()).decode("ascii")
        cid = f"clip-img-{len(self.elements)}"
        self.elements.append(
            f'<defs><clipPath id="{cid}"><rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx:.1f}"/></clipPath></defs>'
            f'<image x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" preserveAspectRatio="xMidYMid slice" '
            f'clip-path="url(#{cid})" href="data:{mime};base64,{b64}"/>'
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx:.1f}" '
            f'fill="none" stroke="{border}" stroke-width="1.0"/>'
        )
        if label_below:
            self.add_text(x + 0.5 * w, y + h + 13, label_below, size=8.4, color="slate")
        return Node(x, y, w, h)

    def connect(
        self,
        p1: Tuple[float, float],
        p2: Tuple[float, float],
        route: str = "straight",
        mid_ratio: float = 0.5,
        color: str = "charcoal",
        lw: float = 1.5,
        dashed: bool = False,
        stop_grad: bool = False,
        label: str = "",
        label_dx: float = 0.0,
        label_dy: float = -7.0,
        curve_offset: float = 28.0,
        corner_radius: float = 6.0,
    ) -> None:
        """Connect two points with straight, rounded orthogonal, quadratic, or cubic S-curve arrows."""
        x1, y1 = p1
        x2, y2 = p2
        col = self._color(color)
        mid_id = self._marker_id(color)
        da = ' stroke-dasharray="4,3"' if (dashed or stop_grad) else ""

        def _rounded_poly(pts: Sequence[Tuple[float, float]], r: float) -> str:
            if r <= 0 or len(pts) < 3:
                return f"M {pts[0][0]:.1f} {pts[0][1]:.1f} " + " ".join(f"L {px:.1f} {py:.1f}" for px, py in pts[1:])
            segs = [f"M {pts[0][0]:.1f} {pts[0][1]:.1f}"]
            for i in range(1, len(pts) - 1):
                ax, ay = pts[i - 1]
                bx, by = pts[i]
                cx, cy = pts[i + 1]
                v1x, v1y = ax - bx, ay - by
                v2x, v2y = cx - bx, cy - by
                l1 = (v1x ** 2 + v1y ** 2) ** 0.5
                l2 = (v2x ** 2 + v2y ** 2) ** 0.5
                rr = min(r, 0.45 * l1, 0.45 * l2)
                if rr < 0.5 or l1 == 0 or l2 == 0:
                    segs.append(f"L {bx:.1f} {by:.1f}")
                    continue
                p_in = (bx + v1x / l1 * rr, by + v1y / l1 * rr)
                p_out = (bx + v2x / l2 * rr, by + v2y / l2 * rr)
                segs.append(f"L {p_in[0]:.1f} {p_in[1]:.1f} Q {bx:.1f} {by:.1f} {p_out[0]:.1f} {p_out[1]:.1f}")
            segs.append(f"L {pts[-1][0]:.1f} {pts[-1][1]:.1f}")
            return " ".join(segs)

        if route == "straight":
            d = f"M {x1:.1f} {y1:.1f} L {x2:.1f} {y2:.1f}"
            mx, my = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
        elif route == "hv":
            d = _rounded_poly([(x1, y1), (x2, y1), (x2, y2)], corner_radius)
            mx, my = 0.5 * (x1 + x2), y1
        elif route == "vh":
            d = _rounded_poly([(x1, y1), (x1, y2), (x2, y2)], corner_radius)
            mx, my = x1, 0.5 * (y1 + y2)
        elif route == "hvh":
            xm = x1 + mid_ratio * (x2 - x1)
            d = _rounded_poly([(x1, y1), (xm, y1), (xm, y2), (x2, y2)], corner_radius)
            mx, my = xm, 0.5 * (y1 + y2)
        elif route == "vhv":
            ym = y1 + mid_ratio * (y2 - y1)
            d = _rounded_poly([(x1, y1), (x1, ym), (x2, ym), (x2, y2)], corner_radius)
            mx, my = 0.5 * (x1 + x2), ym
        elif route == "curve":
            cx_q = 0.5 * (x1 + x2)
            cy_q = 0.5 * (y1 + y2) + curve_offset
            d = f"M {x1:.1f} {y1:.1f} Q {cx_q:.1f} {cy_q:.1f} {x2:.1f} {y2:.1f}"
            mx, my = 0.25 * x1 + 0.5 * cx_q + 0.25 * x2, 0.25 * y1 + 0.5 * cy_q + 0.25 * y2
        elif route == "s_curve":
            xm = x1 + mid_ratio * (x2 - x1)
            d = f"M {x1:.1f} {y1:.1f} C {xm:.1f} {y1:.1f}, {xm:.1f} {y2:.1f}, {x2:.1f} {y2:.1f}"
            mx, my = xm, 0.5 * (y1 + y2)
        else:
            raise ValueError(f"Unknown route: {route}")

        self.elements.append(
            f'<path d="{d}" fill="none" stroke="{col}" stroke-width="{lw}"{da} marker-end="url(#{mid_id})"/>'
        )
        if stop_grad:
            self.elements.append(
                f'<rect x="{mx - 8:.1f}" y="{my - 7:.1f}" width="16" height="14" fill="#FFFFFF"/>'
            )
            self.add_text(mx, my + 3.8, "//", size=9.8, color="slate", weight="bold")
        if label:
            self.add_text(mx + label_dx, my + label_dy, label, size=8.6, color="slate" if stop_grad else color)

    def add_legend_strip(
        self,
        y: float,
        items: Sequence[Tuple[str, str, bool]],
        item_spacing: float = 200.0,
    ) -> None:
        """Draw a subtle horizontal bottom reading key.

        Each item: (kind: 'solid'|'dashed'|'stop_grad'|'swatch', label, color_key)
        """
        self.add_divider(28, y - 16, self.width - 28, y - 16, color="border", lw=1.0, dashed=False)
        total_w = (len(items) - 1) * item_spacing
        start_x = 0.5 * (self.width - total_w) - 52
        for i, (kind, lbl, color) in enumerate(items):
            ix = start_x + i * item_spacing
            col = self._color(color)
            if kind == "solid":
                self.connect((ix, y), (ix + 34, y), color=color, lw=1.6)
            elif kind == "dashed":
                self.connect((ix, y), (ix + 34, y), color=color, lw=1.5, dashed=True)
            elif kind == "stop_grad":
                self.connect((ix, y), (ix + 40, y), color=color, lw=1.5, stop_grad=True)
            elif kind == "swatch":
                self.elements.append(
                    f'<rect x="{ix + 14:.1f}" y="{y - 6:.1f}" width="14" height="12" rx="2.5" '
                    f'fill="{col}" stroke="{_shade_hex(col, 0.78)}" stroke-width="0.8"/>'
                )
            tx = ix + (48 if kind == "stop_grad" else (34 if kind == "swatch" else 42))
            self.add_text(tx, y + 3.6, lbl, size=9.2, color="slate", anchor="start")

    def to_svg(self) -> str:
        border_attr = f'stroke="{self.border}" stroke-width="1.4"' if self.border else 'stroke="none"'
        header = (
            '<?xml version="1.0" encoding="UTF-8"?>\n'
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {self.width:.0f} {self.height:.0f}" '
            f'width="{self.width:.0f}" height="{self.height:.0f}" font-family="{self.font_family}">\n'
            f'{self._defs_svg()}\n'
            f'<rect x="0.7" y="0.7" width="{self.width - 1.4:.1f}" height="{self.height - 1.4:.1f}" '
            f'rx="{self.rx:.1f}" fill="{self.bg}" {border_attr}/>\n'
        )
        return header + "\n".join(self.elements) + "\n</svg>\n"

    def save(self, save_stem: Path, render_png: bool = True, zoom: float = 2.0) -> Tuple[Path, Optional[Path]]:
        save_stem = Path(save_stem)
        save_stem.parent.mkdir(parents=True, exist_ok=True)
        svg_path = save_stem.with_suffix(".svg")
        svg_text = self.to_svg()
        svg_path.write_text(svg_text, encoding="utf-8")
        print(f"Saved: {svg_path}")

        png_path: Optional[Path] = None
        if render_png:
            try:
                import resvg_py  # type: ignore

                png_bytes = resvg_py.svg_to_bytes(svg_string=svg_text, zoom=zoom)
                png_path = save_stem.with_suffix(".png")
                png_path.write_bytes(png_bytes)
                print(f"Saved: {png_path}")
            except ImportError:
                print(
                    "[Note] resvg_py not installed; skipped PNG rasterization. "
                    "Run with: uv run --with resvg-py kaiming_diagram_kit.py --demo"
                )
        return svg_path, png_path


# =============================================================================
# Built-in Showcase Diagrams (Museum-Grade Kaiming Archetypes)
# =============================================================================

def build_groupnorm_cubes_demo() -> DiagramCanvas:
    """GroupNorm Fig. 2-inspired 4-cube 3D isometric (N, C, H, W) normalization diagram."""
    cv = DiagramCanvas(width=820, height=256, rx=12)
    cv.add_text(
        410, 28,
        "Normalization Methods Across 4D Feature Tensors  (N, C, H, W)",
        size=13.0, color="charcoal", weight="bold",
    )
    cv.add_text(
        410, 45,
        "Colored voxels share the same mean μ and variance σ² — GroupNorm bridges LayerNorm and InstanceNorm independent of batch N.",
        size=8.9, color="slate",
    )

    specs = [
        (
            "Batch Norm",
            "slice: (N, H, W)",
            lambda ix, iy, iz: ix == 1,
            PALETTE["blue"],
            "charcoal",
            False,
        ),
        (
            "Layer Norm",
            "slice: (C, H, W)",
            lambda ix, iy, iz: iz == 0,
            PALETTE["teal"],
            "charcoal",
            False,
        ),
        (
            "Instance Norm",
            "slice: (H, W)",
            lambda ix, iy, iz: (ix == 1 and iz == 0),
            PALETTE["amber"],
            "charcoal",
            False,
        ),
        (
            "Group Norm (Ours)",
            "slice: (C/G, H, W) · G=2",
            lambda ix, iy, iz: (iz == 0 and ix in (0, 1)),
            PALETTE["crimson"],
            "crimson",
            True,
        ),
    ]

    xs = [64, 260, 456, 652]
    for x0, (title, sub, hfn, hcol, tcol, is_ours) in zip(xs, specs):
        if is_ours:
            cv.elements.append(
                f'<rect x="{x0 - 34:.1f}" y="60" width="166" height="150" rx="9" '
                f'fill="#FDF2F2" stroke="#E8B8BB" stroke-width="1.2" stroke-dasharray="4,3"/>'
            )
        cv.add_tensor_cube(
            x=x0, y=94, w=76, h=64, depth_x=32, depth_y=-22,
            nx=4, ny=3, nz=4,
            highlight_fn=hfn,
            base_color="#F1F5F9",
            highlight_color=hcol,
            edge_color="#94A3B8",
            axis_labels=("C", "H,W", "N"),
            title=title,
            subtitle=sub,
            title_color=tcol,
        )

    cv.add_legend_strip(
        236,
        [
            ("swatch", "Active normalization slice (μ, σ²)", "crimson"),
            ("swatch", "Other tensor elements", "#CBD5E0"),
        ],
        item_spacing=245,
    )
    return cv


def build_mae_architecture_demo() -> DiagramCanvas:
    """MAE Fig. 1-inspired asymmetric encoder–decoder architecture diagram."""
    cv = DiagramCanvas(width=940, height=278, rx=12)
    cv.add_text(
        470, 27,
        "Asymmetric Masked Autoencoder (MAE) — Architecture & Information Flow",
        size=13.0, color="charcoal", weight="bold",
    )
    cv.add_text(
        470, 44,
        "Heavy encoder processes only 25% visible patches (no mask tokens); lightweight decoder reconstructs masked pixels during pre-training only.",
        size=8.8, color="slate",
    )

    masked_set = {
        (0, 1), (0, 2), (0, 3),
        (1, 0), (1, 1), (1, 3),
        (2, 0), (2, 2), (2, 3),
        (3, 0), (3, 1), (3, 2),
    }  # 12/16 = 75% masked, 4 visible

    # 1. Input patchified image
    in_grid = cv.add_patch_grid(
        34, 92, rows=4, cols=4, cell=17, gap=2,
        masked=masked_set, label_below="Input (75% masked)",
    )

    # 2. Visible-only tokens (25%)
    vis_tokens = [
        ("#6BAED6", "", False),
        ("#31A354", "", False),
        ("#FD8D3C", "", False),
        ("#756BB1", "", False),
    ]
    t_vis = cv.add_token_sequence(
        148, 86, vis_tokens, token_w=24, token_h=17, gap=5, vertical=True,
        label_below="25% visible",
    )

    # 3. Heavy ViT Encoder Trapezoid (Ours)
    enc = cv.add_trapezoid(
        214, 72, w=146, h=114, narrow_ratio=0.60, direction="right",
        title="ViT Encoder", subtitle="24 blocks · d=1024",
        style="ours", title_size=11.5, sub_size=8.6,
    )

    # Highlight badge under encoder emphasizing speedup
    cv.elements.append(
        '<rect x="218" y="198" width="138" height="20" rx="10" fill="#FDF2F2" stroke="#E8B8BB" stroke-width="1"/>'
    )
    cv.add_text(287, 211.5, "No [M] tokens → 3×+ faster", size=8.0, color="crimson", weight="bold")

    # 4. Encoded latent + inserted [M] mask tokens
    lat_tokens = [
        ("#C44E52", "z", False),
        ("#F1F5F9", "M", True),
        ("#C44E52", "z", False),
        ("#F1F5F9", "M", True),
        ("#C44E52", "z", False),
        ("#F1F5F9", "M", True),
        ("#C44E52", "z", False),
    ]
    t_lat = cv.add_token_sequence(
        406, 67, lat_tokens, token_w=22, token_h=15.5, gap=2.5, vertical=True,
        label_below="Encoded + [M]",
    )

    # 5. Lightweight Decoder Trapezoid
    dec = cv.add_trapezoid(
        476, 86, w=128, h=86, narrow_ratio=0.66, direction="left",
        title="Decoder", subtitle="8 blocks · d=512",
        style="baseline", title_size=11.0, sub_size=8.4,
    )
    cv.elements.append(
        '<rect x="478" y="186" width="124" height="20" rx="10" fill="#EBF4FF" stroke="#BFDBFE" stroke-width="1"/>'
    )
    cv.add_text(540, 199.5, "Discarded after pre-train", size=7.8, color="blue", weight="bold")

    # 6. Reconstructed pixel grid
    out_grid = cv.add_patch_grid(
        648, 92, rows=4, cols=4, cell=17, gap=2,
        masked=masked_set, reconstructed=True, label_below="Reconstructed",
    )

    # 7. Loss box (MSE on masked patches only)
    loss_box = cv.add_box(
        772, 102, 134, 54,
        title="MSE Loss", subtitle="masked patches only",
        style="teal", title_size=11.0, sub_size=8.4,
    )

    # Connecting arrows
    cv.connect(in_grid.e, (t_vis.x - 4, in_grid.cy), color="charcoal", lw=1.5)
    cv.connect((t_vis.x + t_vis.w + 4, enc.cy), enc.w_pt, color="crimson", lw=1.7)
    cv.connect(enc.e, (t_lat.x - 4, enc.cy), color="crimson", lw=1.7)
    cv.connect((t_lat.x + t_lat.w + 4, dec.cy), dec.w_pt, color="blue", lw=1.5)
    cv.connect(dec.e, (out_grid.x - 4, dec.cy), color="blue", lw=1.5)
    cv.connect((out_grid.x + out_grid.w + 4, loss_box.cy), loss_box.w_pt, color="teal", lw=1.5)

    # Dashed target comparison from Input -> Loss (stop-grad ground truth)
    cv.elements.append(
        '<path d="M 71.0 87.0 L 71.0 57.0 L 839.0 57.0 L 839.0 99.0" '
        'fill="none" stroke="#718096" stroke-width="1.25" stroke-dasharray="4,3" marker-end="url(#arr-slate)"/>'
    )
    cv.elements.append('<rect x="376" y="49" width="188" height="15" fill="#FFFFFF"/>')
    cv.add_text(470, 60, "target: normalized raw pixels (// stop-grad)", size=8.0, color="slate")

    # Legend strip
    cv.add_legend_strip(
        255,
        [
            ("solid", "Visible token flow (Encoder)", "crimson"),
            ("solid", "Full sequence (Decoder)", "blue"),
            ("stop_grad", "Raw pixel target (detached)", "slate"),
        ],
        item_spacing=260,
    )
    return cv


def build_cvpr_architecture_demo() -> DiagramCanvas:
    """Modern CVPR 2025–2026 editorial pastel architecture diagram (GUIDE / Customized Fusion / FMLR style)."""
    cv = DiagramCanvas(width=980, height=428, rx=14)
    cv.add_text(
        490, 27,
        "Layer-Wise Geometric Injection Architecture  (CVPR Pastel Preset)",
        size=13.5, color="charcoal", weight="bold",
    )
    cv.add_text(
        490, 44,
        "Soft pastel containers · gradient layer bars · vector trainable/frozen icons · S-curve injection · zoomed gate inset.",
        size=8.6, color="slate",
    )

    # ==================================================================
    # 1. Left Stage: Frozen Geometric Encoder (Sage pastel container)
    # ==================================================================
    enc_stage = cv.add_stage_box(
        30, 62, 224, 248, title="Geometric Encoder", icon="snowflake",
        style="sage", dashed=True, shadow=True, rx=12,
    )
    cv.add_layer_bar(48, 94, 188, 25, "Encoder Layer L", style="sage")
    cv.add_layer_bar(48, 126, 188, 25, "Encoder Layer l", style="sage")
    cv.add_text(142, 166, "⋮", size=14, color="sage", weight="bold")

    # Inner Frame Attention & Global Attention sub-boxes (Cream + Sky)
    f_box = cv.add_stage_box(48, 174, 188, 56, title="Frame Attention", style="peach", dashed=True, shadow=False, rx=8, title_size=8.8, title_align="center", title_italic=True)
    cv.add_token_row(84, 204, count=6, size=14.5, gap=5.5, fill="#FDE6B6", stroke="#C98A2B", rx=3.5)

    g_box = cv.add_stage_box(48, 240, 188, 56, title="Global Attention", style="sky", dashed=True, shadow=False, rx=8, title_size=8.8, title_align="center", title_italic=True)
    cv.add_token_row(84, 270, count=6, size=14.5, gap=5.5, fill="#CEE2F7", stroke="#4A7BB7", rx=3.5)
    _ = f_box, g_box

    # Input bottom-left tokens + feature slabs
    g_in = cv.add_box(48, 338, 108, 42, title="Geom. Enc.", subtitle="depth & rays", style="sage", title_size=9.5, sub_size=7.6)
    cv.add_icon(144, 348, "snowflake", size=11)
    slabs = cv.add_feature_slabs(178, 344, w=18, h=28, count=4, dx=4.5, dy=-2.8, label_below="g_l")
    cv.connect(g_in.e, (slabs.x - 3, g_in.cy), color="sage", lw=1.4)
    cv.connect((slabs.cx, slabs.y - 2), (142, enc_stage.y + enc_stage.h + 2), route="vhv", mid_ratio=0.5, color="sage", lw=1.45, dashed=True)

    # ==================================================================
    # 2. Center Stage: Trainable Multimodal LLM (Lavender pastel container)
    # ==================================================================
    llm_stage = cv.add_stage_box(
        304, 62, 366, 248, title="Multimodal LLM", icon="flame",
        style="lavender", dashed=True, shadow=True, rx=12,
    )
    top_llm = cv.add_layer_bar(326, 94, 322, 26, "LLM Layer N", style="lavender")
    cv.add_layer_bar(326, 128, 322, 26, "LLM Layer n", style="lavender")
    cv.add_text(487, 168, "⋮", size=14, color="lavender", weight="bold")

    # Fusion Layer sub-zone (subtle white translucent band)
    cv.elements.append(
        '<rect x="326" y="176" width="322" height="72" rx="9" fill="#FFFFFF" fill-opacity="0.72" '
        'stroke="#B4A0D6" stroke-width="1.05" stroke-dasharray="3.5,2.5"/>'
    )
    cv.add_text(637, 192, "Fusion Layer", size=8.6, color="lavender", weight="bold", anchor="end", style="italic")

    gate_pill = cv.add_callout_pill(402, 197, "Context-aware Gate", style="sky", font_size=8.2, pad_x=9, pad_y=3.8, italic=True)
    op_plus = cv.add_op_circle(515, 197, r=10.5, symbol="+", style="ours")

    # Token groups inside Fusion Layer: Geometric (sage) + Visual (rose) + Text (peach)
    tok_geo = cv.add_token_row(342, 224, count=4, size=14.5, gap=4.0, fill="#DCEAD4", stroke="#6EA05C", group_box=True)
    tok_vis = cv.add_token_row(440, 224, count=4, size=14.5, gap=4.0, fill="#F3D0D0", stroke="#C25959", group_box=True)
    tok_txt = cv.add_token_row(548, 224, count=3, size=14.5, gap=4.0, fill="#FCE4B8", stroke="#C98A2B", group_box=False)
    cv.connect(tok_geo.n, (gate_pill.cx - 22, gate_pill.y + gate_pill.h + 1), color="sage", lw=1.25)
    cv.connect(tok_vis.n, (op_plus.cx - 8, op_plus.y + op_plus.h + 1), color="rose", lw=1.25, route="vhv", mid_ratio=0.55)
    cv.connect(gate_pill.e, op_plus.w_pt, color="sky", lw=1.35)

    # Bottom LLM Layer bar
    cv.add_layer_bar(326, 260, 322, 28, "LLM Layer 1", style="lavender")

    # Visual + Question inputs under LLM stage
    v_in = cv.add_box(336, 338, 120, 42, title="Visual Enc.", subtitle="patch tokens", style="rose", title_size=9.5, sub_size=7.6)
    cv.add_icon(444, 348, "snowflake", size=11)
    q_in = cv.add_box(492, 338, 156, 42, title="Prompt Tokenize", subtitle="“Which object is closest?”", style="peach", title_size=9.5, sub_size=7.4)
    cv.add_icon(635, 348, "image", size=11)

    cv.connect(v_in.n, (478, llm_stage.y + llm_stage.h + 2), route="vhv", mid_ratio=0.5, color="rose", lw=1.5)
    cv.connect(q_in.n, (tok_txt.cx, llm_stage.y + llm_stage.h + 2), color="peach", lw=1.5)

    # Smooth S-curve cross-layer injection arrows (Encoder -> LLM Fusion!)
    cv.connect((238, 138), (324, 107), route="s_curve", mid_ratio=0.5, color="charcoal", lw=1.35)
    cv.connect((238, 204), (324, 141), route="s_curve", mid_ratio=0.5, color="charcoal", lw=1.35)
    cv.connect((238, 268), (336, 231), route="s_curve", mid_ratio=0.45, color="sage", lw=1.55)

    # ==================================================================
    # 3. Right Column: Output Decoder + Zoomed Gate Micro-Circuit Inset
    # ==================================================================
    dec_box = cv.add_box(734, 82, 114, 48, title="Decoder", subtitle="autoregressive", style="sky", title_size=10.5, sub_size=7.8)
    cv.add_icon(835, 93, "snowflake", size=10.5)
    cv.add_icon(892, 106, "robot", size=34)

    # Soft ribbon arrow from LLM top -> Decoder
    cv.add_ribbon_arrow(672, 106, length=58, shaft_w=10, head_w=19, head_l=11, direction="right", fill="#DFD5F0", stroke="#8A6FB4")
    _ = top_llm

    # Answer speech bubble with bulb icon
    cv.elements.append(
        '<rect x="752" y="150" width="186" height="36" rx="18" fill="#FFFBEB" stroke="#D1B159" stroke-width="1.2" stroke-dasharray="3.5,2.5"/>'
    )
    cv.add_icon(774, 168, "bulb", size=18)
    cv.add_text(856, 172, "Answer:  B. bed", size=10.2, color="#6B5516", weight="bold")
    cv.connect((892, 128), (892, 148), color="amber", lw=1.3, dashed=True)

    # Zoom-in Context-aware Gate Micro-Circuit Inset
    gate_in = cv.add_stage_box(
        716, 210, 234, 170, title="Context-aware Gate", icon=None,
        style="muted", dashed=True, shadow=True, rx=10, title_size=9.5, title_align="center", title_italic=True,
    )
    # Pointer line from main pill -> zoom inset routed cleanly through the open corridor above tokens
    cv.connect((gate_pill.cx + 12, gate_pill.y + gate_pill.h), (gate_in.x - 2, 214), route="vh", color="sky", lw=1.1, dashed=True, corner_radius=5)

    mlp = cv.add_box(738, 294, 58, 28, title="MLP", style="neutral", title_size=8.8, rx=5)
    sig = cv.add_box(738, 248, 58, 28, title="Sigmoid", style="sky", title_size=8.4, rx=5)
    op_mul = cv.add_op_circle(828, 308, r=9.5, symbol="×", style="baseline")
    tanh_b = cv.add_box(846, 250, 48, 26, title="tanh", style="peach", title_size=8.4, rx=5)
    h_box = cv.add_box(738, 340, 58, 24, title="h_l", style="rose", title_size=8.6, rx=5, math=True)
    g_box2 = cv.add_box(799, 340, 58, 24, title="g_l", style="sage", title_size=8.6, rx=5, math=True)
    a_out = cv.add_callout_pill(922, 263, "a_l", style="ours", font_size=8.2, pad_x=7, pad_y=3.5, math=True)

    cv.connect(h_box.n, mlp.s, color="rose", lw=1.2)
    cv.connect(mlp.n, sig.s, color="charcoal", lw=1.2)
    cv.connect(sig.e, (828, 297), route="hv", color="sky", lw=1.2)
    cv.connect(g_box2.n, (828, op_mul.y + op_mul.h + 1), color="sage", lw=1.2)
    cv.connect(op_mul.e, (870, tanh_b.y + tanh_b.h + 2), route="hv", color="charcoal", lw=1.2)
    cv.connect(tanh_b.e, (a_out.x - 2, tanh_b.cy), route="straight", color="crimson", lw=1.2)

    # Bottom clean legend strip with crisp vector icons
    cv.add_divider(30, 396, 950, 396, color="border", lw=1.0, dashed=False)
    cv.add_icon(158, 412, "flame", size=12.5)
    cv.add_text(170, 415.5, "Trainable", size=8.9, color="slate", anchor="start")
    cv.add_icon(278, 412, "snowflake", size=12.5)
    cv.add_text(290, 415.5, "Frozen", size=8.9, color="slate", anchor="start")
    cv.connect((390, 412), (424, 412), color="charcoal", lw=1.5)
    cv.add_text(432, 415.5, "Forward + backprop", size=8.9, color="slate", anchor="start")
    cv.connect((588, 412), (622, 412), color="sage", lw=1.5, dashed=True)
    cv.add_text(630, 415.5, "Cross-layer injection", size=8.9, color="slate", anchor="start")
    cv.connect((782, 412), (816, 412), color="sky", lw=1.2, dashed=True)
    cv.add_text(824, 415.5, "Zoomed inset", size=8.9, color="slate", anchor="start")
    return cv


def main() -> None:
    parser = argparse.ArgumentParser(description="Programmatic ML/AI SVG diagram engine (v2).")
    parser.add_argument("--demo", action="store_true", help="Generate GroupNorm, MAE & CVPR pastel showcases.")
    parser.add_argument("--cvpr", action="store_true", help="Generate CVPR pastel architecture showcase only.")
    parser.add_argument("--outdir", type=Path, default=Path("./demo_figs"), help="Output directory.")
    parser.add_argument("--no-png", action="store_true", help="Skip resvg_py PNG rasterization.")
    args = parser.parse_args()

    render_png = not args.no_png
    if args.demo:
        build_groupnorm_cubes_demo().save(args.outdir / "showcase_groupnorm_cubes", render_png=render_png, zoom=2.0)
        build_mae_architecture_demo().save(args.outdir / "showcase_mae_architecture", render_png=render_png, zoom=2.0)
        build_cvpr_architecture_demo().save(args.outdir / "showcase_cvpr_architecture", render_png=render_png, zoom=2.0)
    elif args.cvpr:
        build_cvpr_architecture_demo().save(args.outdir / "showcase_cvpr_architecture", render_png=render_png, zoom=2.0)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
