#!/usr/bin/env python3
"""
kaiming_plot_kit.py (v2) — Publication-grade Matplotlib plotting engine
inspired by Kaiming He's visual aesthetic (ResNet, GroupNorm, MoCo, MAE, JiT)
and top-tier CVPR/NeurIPS/Nature typography standards.

Single Source of Truth for visual design tokens across researcher-taste:
- High data-ink ratio: no top/right spines, subtle dashed horizontal gridlines.
- Muted, colorblind-conscious academic color palette + custom seq/div colormaps.
- Automatic tail-label collision avoidance + crisp white text halos.
- High-frequency conference plot primitives: error bands, Pareto/scaling curves,
  ablation delta charts, block-structured heatmaps, pure-NumPy density scatter,
  zoom insets, matched-height colorbars, panel tags, and shared legends.
- Exact CVPR/NeurIPS column widths (single: 3.25 in, double: 6.875 in).
- Exports editable vector PDF + SVG + 300-DPI PNG via save_figure().

CLI Usage:
    uv run --with matplotlib --with numpy kaiming_plot_kit.py --demo --outdir ./demo_figs
    uv run --with matplotlib --with numpy kaiming_plot_kit.py --gallery --outdir ./demo_figs
    uv run --with matplotlib --with numpy kaiming_plot_kit.py --all --outdir ./demo_figs
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib as mpl
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from mpl_toolkits.axes_grid1 import make_axes_locatable
from mpl_toolkits.axes_grid1.inset_locator import mark_inset
import numpy as np

__all__ = [
    "PALETTE",
    "SERIES_COLORS",
    "COL_WIDTH_SINGLE",
    "COL_WIDTH_DOUBLE",
    "GRID_ALPHA",
    "apply_kaiming_style",
    "get_sequential_cmap",
    "get_diverging_cmap",
    "style_axes",
    "direct_label",
    "place_tail_labels",
    "annotate_gap",
    "mark_default_point",
    "add_panel_label",
    "add_shared_legend",
    "add_matched_colorbar",
    "add_zoom_inset",
    "plot_error_band",
    "plot_pareto_frontier",
    "plot_ablation_delta",
    "plot_distance_matrix",
    "plot_density_scatter",
    "save_figure",
    "plot_myth_killer_demo",
    "plot_sweet_spot_demo",
    "plot_data_gallery_demo",
]

# Muted academic color palette (Single Source of Truth)
PALETTE: Dict[str, str] = {
    "crimson": "#C44E52",      # Primary highlight / Ours
    "blue": "#2B6CB0",         # Primary baseline / Strong comparator
    "teal": "#2A9D8F",         # Secondary highlight / Transfer metric
    "amber": "#D97706",        # Secondary baseline
    "purple": "#6B46C1",       # Third baseline
    "slate": "#718096",        # Neutral / Weak baseline / Reference
    "charcoal": "#2D3748",     # Axis text & spines
    "grid": "#CBD5E0",         # Subtle dashed grid
    "gray_fill": "#EBEBEB",    # Default setting / shaded band
}

SERIES_COLORS: List[str] = [
    PALETTE["crimson"],
    PALETTE["blue"],
    PALETTE["teal"],
    PALETTE["amber"],
    PALETTE["purple"],
    PALETTE["slate"],
]

COL_WIDTH_SINGLE = 3.25   # inches (CVPR/ICCV/ECCV/NeurIPS single column)
COL_WIDTH_DOUBLE = 6.875  # inches (CVPR/ICCV/ECCV/NeurIPS double column)
GRID_ALPHA = 0.45         # Subtle dashed horizontal grid opacity


def apply_kaiming_style(base_font_size: float = 8.0) -> None:
    """Configure Matplotlib rcParams for crisp, publication-grade ML conference plots."""
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
        "mathtext.fontset": "stixsans",
        "font.size": base_font_size,
        "axes.titlesize": base_font_size + 0.6,
        "axes.titleweight": "bold",
        "axes.titlepad": 6.0,
        "axes.labelsize": base_font_size,
        "axes.labelpad": 4.0,
        "axes.edgecolor": PALETTE["charcoal"],
        "axes.linewidth": 0.8,
        "axes.labelcolor": PALETTE["charcoal"],
        "xtick.labelsize": base_font_size - 0.6,
        "ytick.labelsize": base_font_size - 0.6,
        "xtick.color": PALETTE["charcoal"],
        "ytick.color": PALETTE["charcoal"],
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.major.width": 0.75,
        "ytick.major.width": 0.75,
        "xtick.major.size": 2.8,
        "ytick.major.size": 2.8,
        "legend.frameon": False,
        "legend.fontsize": base_font_size - 0.6,
        "lines.linewidth": 1.6,
        "lines.solid_capstyle": "round",
        "lines.markersize": 4.4,
        "grid.color": PALETTE["grid"],
        "grid.linestyle": "--",
        "grid.linewidth": 0.6,
        "grid.alpha": GRID_ALPHA,
        "figure.dpi": 150,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.05,
        "savefig.facecolor": "white",
        "pdf.fonttype": 42,   # Embed editable TrueType fonts in PDF/PS
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    })


def get_sequential_cmap(name: str = "kaiming_seq") -> LinearSegmentedColormap:
    """Muted academic sequential colormap (light mist -> deep navy)."""
    return LinearSegmentedColormap.from_list(
        name,
        ["#F7FAFC", "#BEE3F8", "#63B3ED", "#2B6CB0", "#1A365D"],
        N=256,
    )


def get_diverging_cmap(name: str = "kaiming_div") -> LinearSegmentedColormap:
    """Muted academic diverging colormap (academic blue <-> white <-> crimson)."""
    return LinearSegmentedColormap.from_list(
        name,
        ["#1E4E8C", "#63A4D6", "#F8FAFC", "#E58B8E", "#A63338"],
        N=256,
    )


def style_axes(ax: plt.Axes, grid_axis: str = "y") -> plt.Axes:
    """Remove top/right spines and apply subtle dashed gridlines."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_axisbelow(True)
    if grid_axis in ("x", "y", "both"):
        ax.grid(True, axis=grid_axis)
    else:
        ax.grid(False)
    return ax


def _text_halo(lw: float = 2.4, color: str = "white") -> List[pe.PathEffect]:
    return [pe.withStroke(linewidth=lw, foreground=color)]


def direct_label(
    ax: plt.Axes,
    x: float,
    y: float,
    text: str,
    color: str,
    dx: float = 4.0,
    dy: float = 0.0,
    ha: str = "left",
    va: str = "center",
    weight: str = "normal",
    fontsize: Optional[float] = None,
    halo: bool = True,
) -> None:
    """Place a clean direct label next to a curve (in offset points) with optional white halo."""
    txt = ax.annotate(
        text,
        xy=(x, y),
        xytext=(dx, dy),
        textcoords="offset points",
        color=color,
        fontsize=fontsize if fontsize is not None else mpl.rcParams["font.size"] - 0.4,
        fontweight=weight,
        ha=ha,
        va=va,
    )
    if halo:
        txt.set_path_effects(_text_halo(2.4, "white"))


def place_tail_labels(
    ax: plt.Axes,
    x_end: float,
    entries: Sequence[Tuple[float, str, str, str]],
    min_gap_frac: float = 0.09,
    dx_pts: float = 6.0,
    draw_leaders: bool = True,
    fontsize: Optional[float] = None,
    halo: bool = True,
) -> None:
    """Place right-edge direct curve labels with iterative vertical collision avoidance.

    Args:
        entries: Sequence of (y_end, label, color, fontweight) tuples.
        min_gap_frac: Minimum vertical separation as a fraction of the current y-axis span.
        dx_pts: Horizontal offset in points beyond ``x_end``.
        draw_leaders: Draw subtle thin leader lines when a label shifts noticeably.
    """
    if not entries:
        return
    ymin, ymax = ax.get_ylim()
    yspan = (ymax - ymin) or 1.0
    min_gap = min_gap_frac * yspan

    sorted_items = sorted(entries, key=lambda item: item[0])
    adj_y = [float(item[0]) for item in sorted_items]

    # Iterative repulsion pass to keep all labels separated & inside axis bounds
    for _ in range(40):
        moved = False
        for i in range(1, len(adj_y)):
            diff = adj_y[i] - adj_y[i - 1]
            if diff < min_gap:
                shift = 0.5 * (min_gap - diff)
                adj_y[i - 1] -= shift
                adj_y[i] += shift
                moved = True
        # Clamp softly inside [ymin + pad, ymax - pad]
        pad = 0.04 * yspan
        if adj_y[0] < ymin + pad:
            adj_y[0] = ymin + pad
            moved = True
        if adj_y[-1] > ymax - pad:
            adj_y[-1] = ymax - pad
            moved = True
        if not moved:
            break

    fs = fontsize if fontsize is not None else mpl.rcParams["font.size"] - 0.5
    for (orig_y, label, color, weight), final_y in zip(sorted_items, adj_y):
        shifted = abs(final_y - orig_y) > 0.022 * yspan
        if draw_leaders and shifted:
            ax.annotate(
                label,
                xy=(x_end, orig_y),
                xytext=(dx_pts + 7.0, (final_y - orig_y) / yspan * ax.get_window_extent().height * 72.0 / ax.figure.dpi),
                textcoords="offset points",
                color=color,
                fontsize=fs,
                fontweight=weight,
                ha="left",
                va="center",
                arrowprops=dict(arrowstyle="-", color=PALETTE["grid"], lw=0.7, shrinkA=1, shrinkB=2),
                path_effects=_text_halo(2.2, "white") if halo else None,
            )
        else:
            direct_label(
                ax, x_end, final_y, label, color,
                dx=dx_pts, dy=0.0, ha="left", va="center",
                weight=weight, fontsize=fs, halo=halo,
            )


def annotate_gap(
    ax: plt.Axes,
    x: float,
    y_low: float,
    y_high: float,
    label: str,
    text_xy: Tuple[float, float],
    pad: float = 0.25,
    rad: float = -0.18,
    mutation_scale: float = 7.5,
    fontsize: Optional[float] = None,
) -> None:
    """Draw a double-headed vertical gap arrow with a clean curved callout that avoids crossing curves."""
    y_low, y_high = min(y_low, y_high), max(y_low, y_high)
    pad = min(pad, 0.25 * abs(y_high - y_low))
    ax.annotate(
        "",
        xy=(x, y_low + pad),
        xytext=(x, y_high - pad),
        arrowprops=dict(
            arrowstyle="<->",
            color=PALETTE["charcoal"],
            lw=0.95,
            mutation_scale=mutation_scale,
            shrinkA=0,
            shrinkB=0,
        ),
    )
    if ax.get_xscale() == "log":
        if text_xy[1] > y_high:
            target_xy = (x * (0.94 if text_xy[0] < x else 1.06), y_high + pad)
        elif text_xy[1] < y_low:
            target_xy = (x * (0.94 if text_xy[0] < x else 1.06), y_low - pad)
        else:
            target_xy = (x * (0.90 if text_xy[0] < x else 1.10), 0.5 * (y_low + y_high))
    else:
        x_span = abs(ax.get_xlim()[1] - ax.get_xlim()[0]) or 1.0
        if text_xy[1] > y_high:
            target_xy = (x - 0.008 * x_span if text_xy[0] < x else x + 0.008 * x_span, y_high + pad)
        elif text_xy[1] < y_low:
            target_xy = (x - 0.008 * x_span if text_xy[0] < x else x + 0.008 * x_span, y_low - pad)
        else:
            x_dir = -1.0 if text_xy[0] < x else 1.0
            target_xy = (x + x_dir * 0.015 * x_span, 0.5 * (y_low + y_high))

    ax.annotate(
        label,
        xy=target_xy,
        xytext=text_xy,
        ha="center",
        va="center",
        fontsize=fontsize if fontsize is not None else mpl.rcParams["font.size"] - 0.9,
        color=PALETTE["charcoal"],
        arrowprops=dict(
            arrowstyle="->",
            color=PALETTE["slate"],
            lw=0.85,
            mutation_scale=8.0,
            connectionstyle=f"arc3,rad={rad}",
        ),
        path_effects=_text_halo(2.0, "white"),
    )


def mark_default_point(
    ax: plt.Axes,
    x: float,
    ys: Sequence[float],
    colors: Sequence[str],
    markers: Optional[Sequence[str]] = None,
    label: Optional[str] = None,
    label_y: Optional[float] = None,
    label_dx: float = -5.0,
    label_dy: float = 0.0,
    label_ha: str = "right",
) -> None:
    """Highlight the default operating point with a dotted guide line and white-edged markers.

    ``label_dx`` and ``label_dy`` are specified in offset points (matching ``direct_label``),
    making placement safe across linear, [0, 1], and log-scaled axes.
    """
    ax.axvline(x, color=PALETTE["slate"], ls=":", lw=1.0, zorder=1)
    marker_list = list(markers) if markers is not None else ["o"] * len(ys)
    for y_val, color, marker in zip(ys, colors, marker_list):
        ax.scatter(
            [x],
            [y_val],
            color=color,
            edgecolor="white",
            linewidth=0.9,
            s=52,
            marker=marker,
            zorder=5,
        )
    if label is not None and label_y is not None:
        ax.annotate(
            label,
            xy=(x, label_y),
            xytext=(label_dx, label_dy),
            textcoords="offset points",
            fontsize=mpl.rcParams["font.size"] - 0.8,
            color=PALETTE["slate"],
            ha=label_ha,
            va="center",
            path_effects=_text_halo(2.0, "white"),
        )


def add_panel_label(
    ax: plt.Axes,
    letter: str,
    x: float = -0.14,
    y: float = 1.07,
    paren: bool = True,
    fontsize: Optional[float] = None,
) -> None:
    """Add a crisp bold panel label such as '(a)' or 'a' aligned consistently to axes."""
    txt = f"({letter})" if paren else letter
    ax.text(
        x, y, txt,
        transform=ax.transAxes,
        fontsize=fontsize if fontsize is not None else mpl.rcParams["font.size"] + 1.1,
        fontweight="bold",
        color=PALETTE["charcoal"],
        va="bottom",
        ha="left",
    )


def add_shared_legend(
    fig: plt.Figure,
    handles: Sequence[Any],
    labels: Sequence[str],
    ncol: Optional[int] = None,
    loc: str = "top",
    y: Optional[float] = None,
) -> None:
    """Attach a single clean frameless legend strip shared across a multi-panel figure."""
    n = ncol if ncol is not None else len(labels)
    if loc == "top":
        fig.legend(
            handles, labels,
            loc="upper center",
            bbox_to_anchor=(0.5, 1.01 if y is None else y),
            ncol=n,
            frameon=False,
            columnspacing=1.4,
            handletextpad=0.5,
        )
    else:
        fig.legend(
            handles, labels,
            loc="lower center",
            bbox_to_anchor=(0.5, -0.02 if y is None else y),
            ncol=n,
            frameon=False,
            columnspacing=1.4,
            handletextpad=0.5,
        )


def add_matched_colorbar(
    fig: plt.Figure,
    ax: plt.Axes,
    mappable: Any,
    label: str = "",
    width: str = "4.5%",
    pad: float = 0.06,
) -> mpl.colorbar.Colorbar:
    """Attach a colorbar whose height exactly matches the parent axes."""
    divider = make_axes_locatable(ax)
    cax = divider.append_axes("right", size=width, pad=pad)
    cbar = fig.colorbar(mappable, cax=cax)
    cbar.outline.set_edgecolor(PALETTE["charcoal"])
    cbar.outline.set_linewidth(0.6)
    cbar.ax.tick_params(labelsize=mpl.rcParams["font.size"] - 1.0, width=0.6, length=2.2, color=PALETTE["charcoal"])
    if label:
        cbar.set_label(label, fontsize=mpl.rcParams["font.size"] - 0.5, color=PALETTE["charcoal"], labelpad=4)
    return cbar


def add_zoom_inset(
    ax: plt.Axes,
    xlim: Tuple[float, float],
    ylim: Tuple[float, float],
    bounds: Tuple[float, float, float, float] = (0.50, 0.36, 0.45, 0.38),
    loc1: int = 3,
    loc2: int = 4,
    border_color: Optional[str] = None,
) -> plt.Axes:
    """Add a clean magnifying inset zooming into a tight convergence region."""
    bcol = border_color or PALETTE["slate"]
    axins = ax.inset_axes(list(bounds))
    axins.set_facecolor("#FFFFFF")
    axins.set_xlim(*xlim)
    axins.set_ylim(*ylim)
    axins.tick_params(labelsize=mpl.rcParams["font.size"] - 1.8, length=2.0, width=0.6, pad=1.5)
    for sp in axins.spines.values():
        sp.set_edgecolor(bcol)
        sp.set_linewidth(0.7)
    axins.grid(True, axis="y", color=PALETTE["grid"], ls="--", lw=0.45, alpha=0.55)
    mark_inset(ax, axins, loc1=loc1, loc2=loc2, fc="none", ec=bcol, lw=0.6, ls=":")
    return axins


def plot_error_band(
    ax: plt.Axes,
    x: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
    color: str,
    label: Optional[str] = None,
    lw: float = 1.6,
    ls: str = "-",
    alpha: float = 0.16,
    marker: Optional[str] = None,
    markevery: Optional[int] = None,
    zorder: int = 3,
) -> mpl.lines.Line2D:
    """Plot a multi-seed mean curve with a subtle translucent +/- 1 std error band."""
    ax.fill_between(x, mean - std, mean + std, color=color, alpha=alpha, linewidth=0, zorder=zorder - 1)
    (line,) = ax.plot(
        x, mean, color=color, lw=lw, ls=ls, label=label,
        marker=marker, markevery=markevery, markersize=3.8,
        markeredgecolor="white", markeredgewidth=0.6, zorder=zorder,
    )
    return line


def plot_pareto_frontier(
    ax: plt.Axes,
    families: Sequence[Dict[str, Any]],
    xlabel: str = "Compute (GFLOPs)",
    ylabel: str = "Top-1 Accuracy (%)",
    x_log: bool = True,
    show_pareto: bool = True,
) -> None:
    """Plot scaling / compute-vs-accuracy Pareto curves across multiple model families.

    Each family dict:
        {
            "name": str,
            "x": Sequence[float],
            "y": Sequence[float],
            "color": str,
            "marker": str (optional, default 'o'),
            "sizes": Sequence[str] (optional, e.g. ["S", "B", "L", "H"]),
            "lw": float (optional),
            "ls": str (optional),
            "label_offset": Tuple[float, float] (optional offset points for last point),
            "highlight": bool (optional),
        }
    """
    style_axes(ax, grid_axis="both")
    if x_log:
        ax.set_xscale("log")

    all_pts: List[Tuple[float, float]] = []
    for fam in families:
        xs = np.asarray(fam["x"], dtype=float)
        ys = np.asarray(fam["y"], dtype=float)
        color = fam.get("color", PALETTE["slate"])
        marker = fam.get("marker", "o")
        highlight = bool(fam.get("highlight", False))
        lw = fam.get("lw", 1.9 if highlight else 1.4)
        ls = fam.get("ls", "-" if highlight else "--")
        sizes = fam.get("sizes", None)

        ax.plot(xs, ys, color=color, lw=lw, ls=ls, zorder=4 if highlight else 2, alpha=0.95)
        ms = 56 if highlight else 36
        ax.scatter(
            xs, ys, s=ms, color=color, marker=marker,
            edgecolor="white", linewidth=0.8, zorder=5 if highlight else 3,
        )
        if sizes is not None:
            for xi, yi, st in zip(xs, ys, sizes):
                txt = ax.annotate(
                    st, xy=(xi, yi), xytext=(0, 5.5 if highlight else -9.0),
                    textcoords="offset points", ha="center", va="center",
                    fontsize=mpl.rcParams["font.size"] - 1.7, color=color,
                    fontweight="bold" if highlight else "normal",
                )
                txt.set_path_effects(_text_halo(2.0, "white"))

        off_dx, off_dy = fam.get("label_offset", (5.0, 0.0))
        direct_label(
            ax, float(xs[-1]), float(ys[-1]), fam["name"], color,
            dx=off_dx, dy=off_dy, ha="left",
            weight="bold" if highlight else "normal",
            fontsize=mpl.rcParams["font.size"] - 0.8,
        )
        all_pts.extend(zip(xs.tolist(), ys.tolist()))

    if show_pareto and all_pts:
        # Upper-left efficient frontier (minimize x, maximize y)
        pts_sorted = sorted(all_pts, key=lambda p: p[0])
        frontier: List[Tuple[float, float]] = []
        best_y = -np.inf
        for px, py in pts_sorted:
            if py > best_y:
                frontier.append((px, py))
                best_y = py
        if len(frontier) >= 2:
            fx, fy = zip(*frontier)
            ax.plot(fx, fy, color=PALETTE["charcoal"], lw=0.8, ls=":", alpha=0.45, zorder=1)

    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)


def plot_ablation_delta(
    ax: plt.Axes,
    labels: Sequence[str],
    deltas: Sequence[float],
    baseline_label: str = "Default",
    unit: str = "%",
    pos_color: Optional[str] = None,
    neg_color: Optional[str] = None,
    xlabel: str = "Δ Top-1 Accuracy",
    style: str = "lollipop",
) -> None:
    """Horizontal delta chart anchored at 0 showing causal ablation impact clearly."""
    style_axes(ax, grid_axis="x")
    pcol = pos_color or PALETTE["teal"]
    ncol = neg_color or PALETTE["crimson"]

    y_pos = np.arange(len(labels))[::-1]
    d_arr = np.asarray(deltas, dtype=float)
    max_abs = max(float(np.max(np.abs(d_arr))), 0.5)

    ax.axvline(0.0, color=PALETTE["charcoal"], lw=0.95, zorder=2)

    for yi, dv in zip(y_pos, d_arr):
        col = pcol if dv >= 0 else ncol
        if style == "bar":
            ax.barh(yi, dv, height=0.56, color=col, alpha=0.85, edgecolor="none", zorder=3)
        else:
            ax.hlines(yi, 0.0, dv, color=col, lw=2.1, zorder=3)
            ax.scatter([dv], [yi], s=44, color=col, edgecolor="white", linewidth=0.8, zorder=4)

        txt = f"{dv:+.1f}{unit}" if dv != 0 else f"0.0{unit}"
        dx_pad = 0.045 * max_abs if dv >= 0 else -0.045 * max_abs
        ha = "left" if dv >= 0 else "right"
        t = ax.text(
            dv + dx_pad, yi, txt, va="center", ha=ha,
            fontsize=mpl.rcParams["font.size"] - 0.9,
            fontweight="bold", color=col,
        )
        t.set_path_effects(_text_halo(2.0, "white"))

    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=mpl.rcParams["font.size"] - 0.7)
    ax.set_xlim(-1.42 * max_abs, 1.42 * max_abs)
    ax.set_ylim(-0.65, len(labels) - 0.35)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0, pad=5)
    ax.set_xlabel(f"{xlabel} (vs. {baseline_label})")


def plot_distance_matrix(
    fig: plt.Figure,
    ax: plt.Axes,
    mat: np.ndarray,
    block_splits: Optional[Sequence[int]] = None,
    cmap: Any = None,
    colorbar_label: str = "Cosine distance",
    vmin: Optional[float] = None,
    vmax: Optional[float] = None,
    xlabel: str = "Sample index",
    ylabel: str = "Sample index",
) -> mpl.image.AxesImage:
    """Clean block-structured similarity/distance matrix with matched-height colorbar."""
    cm = cmap if cmap is not None else get_sequential_cmap()
    im = ax.imshow(mat, cmap=cm, vmin=vmin, vmax=vmax, interpolation="nearest", aspect="equal")
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_edgecolor(PALETTE["charcoal"])
        sp.set_linewidth(0.7)
    if block_splits:
        for b in block_splits:
            ax.axvline(b - 0.5, color="white", lw=1.0, ls="--", alpha=0.9)
            ax.axhline(b - 0.5, color="white", lw=1.0, ls="--", alpha=0.9)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    add_matched_colorbar(fig, ax, im, label=colorbar_label, width="5%", pad=0.05)
    return im


def _gaussian_smooth_2d(hist: np.ndarray, sigma: float = 1.6) -> np.ndarray:
    """Pure-NumPy separable 2D Gaussian blur (avoids SciPy dependency)."""
    radius = max(1, int(3.0 * sigma))
    coords = np.arange(-radius, radius + 1, dtype=float)
    kernel = np.exp(-0.5 * (coords / sigma) ** 2)
    kernel /= kernel.sum()
    tmp = np.apply_along_axis(lambda row: np.convolve(row, kernel, mode="same"), 1, hist)
    return np.apply_along_axis(lambda col: np.convolve(col, kernel, mode="same"), 0, tmp)


def plot_density_scatter(
    ax: plt.Axes,
    x: np.ndarray,
    y: np.ndarray,
    color: Optional[str] = None,
    label: Optional[str] = None,
    bins: int = 42,
    smooth_sigma: float = 1.6,
    levels: int = 4,
    point_size: float = 12.0,
    point_alpha: float = 0.45,
) -> None:
    """Scatter plot overlaid with lightweight pure-NumPy smoothed density contours."""
    col = color or PALETTE["blue"]
    style_axes(ax, grid_axis="both")
    ax.scatter(x, y, s=point_size, color=col, alpha=point_alpha, edgecolor="none", label=label, zorder=2)

    pad_x = 0.12 * (float(np.max(x)) - float(np.min(x)) + 1e-6)
    pad_y = 0.12 * (float(np.max(y)) - float(np.min(y)) + 1e-6)
    xr = (float(np.min(x)) - pad_x, float(np.max(x)) + pad_x)
    yr = (float(np.min(y)) - pad_y, float(np.max(y)) + pad_y)
    H, xe, ye = np.histogram2d(x, y, bins=bins, range=[xr, yr])
    Hs = _gaussian_smooth_2d(H.T, sigma=smooth_sigma)
    if float(Hs.max()) > 0:
        xc = 0.5 * (xe[:-1] + xe[1:])
        yc = 0.5 * (ye[:-1] + ye[1:])
        lvls = np.linspace(0.22 * Hs.max(), 0.90 * Hs.max(), levels)
        ax.contour(xc, yc, Hs, levels=lvls, colors=[col], linewidths=0.85, alpha=0.85, zorder=3)


def save_figure(
    fig: plt.Figure,
    save_stem: Path,
    formats: Sequence[str] = (".pdf", ".svg", ".png"),
) -> List[Path]:
    """Save figure in publication vector formats (PDF, SVG) plus high-DPI PNG."""
    save_stem = Path(save_stem)
    save_stem.parent.mkdir(parents=True, exist_ok=True)
    saved: List[Path] = []
    for ext in formats:
        suffix = ext if ext.startswith(".") else f".{ext}"
        out = save_stem.with_suffix(suffix)
        fig.savefig(out)
        print(f"Saved: {out}")
        saved.append(out)
    return saved


def plot_myth_killer_demo(save_stem: Optional[Path] = None) -> plt.Figure:
    """Archetype 1: Myth-Killer Diagnostic Plot (inspired by ResNet Fig. 1)."""
    apply_kaiming_style(base_font_size=8.5)
    fig, axes = plt.subplots(1, 2, figsize=(COL_WIDTH_DOUBLE, 2.55), sharey=True)

    iters = np.linspace(0, 64, 120)
    rng = np.random.default_rng(42)
    step_drop = np.where(iters > 32, 0.45, 1.0) * np.where(iters > 48, 0.72, 1.0)

    train_20 = 15.5 * np.exp(-iters / 14.0) * step_drop + 1.8 + 0.14 * np.sin(iters)
    train_56 = 18.0 * np.exp(-iters / 18.0) * step_drop + 5.0 + 0.18 * np.cos(iters)

    test_20 = 12.2 * np.exp(-iters / 15.0) * step_drop + 8.6 + rng.normal(0, 0.12, len(iters))
    test_56 = 12.6 * np.exp(-iters / 19.0) * step_drop + 11.6 + rng.normal(0, 0.15, len(iters))

    panels = [
        (axes[0], "Training error (%)", train_20, train_56, True),
        (axes[1], "Test error (%)", test_20, test_56, False),
    ]

    for ax, title, y_shallow, y_deep, is_left in panels:
        style_axes(ax, grid_axis="y")
        ax.plot(iters, y_shallow, color=PALETTE["blue"], lw=1.6)
        ax.plot(iters, y_deep, color=PALETTE["crimson"], lw=1.8)
        ax.set_title(title, pad=6)
        ax.set_xlabel(r"Iterations ($\times 10^3$)")
        if is_left:
            ax.set_ylabel("Error (%)")
        ax.set_xlim(0, 77)
        ax.set_ylim(0, 25)
        ax.set_yticks([0, 5, 10, 15, 20, 25])
        place_tail_labels(
            ax, float(iters[-1]),
            [
                (float(y_shallow[-1]), "20-layer", PALETTE["blue"], "normal"),
                (float(y_deep[-1]), "56-layer", PALETTE["crimson"], "bold"),
            ],
            min_gap_frac=0.11, dx_pts=5.0,
        )

    gap_idx = -14
    annotate_gap(
        axes[0],
        x=float(iters[gap_idx]),
        y_low=float(train_20[gap_idx]),
        y_high=float(train_56[gap_idx]),
        label="Higher train error\n(not overfitting)",
        text_xy=(44.0, 14.2),
        pad=0.2,
        rad=-0.16,
        mutation_scale=7.5,
    )

    fig.tight_layout(w_pad=1.6)
    if save_stem is not None:
        save_figure(fig, save_stem)
    return fig


def plot_sweet_spot_demo(save_stem: Optional[Path] = None) -> plt.Figure:
    """Archetype 5: Sweet-Spot / Dual-Probe Sweep (inspired by MAE masking ratio)."""
    apply_kaiming_style(base_font_size=8.5)
    fig, ax = plt.subplots(figsize=(COL_WIDTH_SINGLE, 2.45))
    style_axes(ax, grid_axis="y")

    ratios = np.array([10, 25, 40, 60, 75, 85, 90])
    ft_acc = np.array([83.4, 83.9, 84.3, 84.7, 84.9, 84.5, 83.6])
    lin_acc = np.array([62.0, 66.4, 69.2, 72.1, 73.5, 71.0, 66.2])

    ax.plot(ratios, ft_acc, "-o", color=PALETTE["crimson"], lw=1.7, ms=4.5)
    ax.plot(ratios, lin_acc, "--s", color=PALETTE["blue"], lw=1.6, ms=4.2)

    default_idx = 4
    mark_default_point(
        ax,
        x=float(ratios[default_idx]),
        ys=[float(ft_acc[default_idx]), float(lin_acc[default_idx])],
        colors=[PALETTE["crimson"], PALETTE["blue"]],
        markers=["o", "s"],
        label="Default (75%)",
        label_y=61.4,
        label_dx=-5.0,
        label_ha="right",
    )

    direct_label(ax, ratios[2], ft_acc[2], "Fine-tuning", PALETTE["crimson"], dx=0, dy=9, ha="center", weight="bold")
    direct_label(ax, ratios[3], lin_acc[3], "Linear probing", PALETTE["blue"], dx=-10, dy=-22, ha="center")

    ax.set_xlabel("Masking ratio (%)")
    ax.set_ylabel("Top-1 Accuracy (%)")
    ax.set_xlim(5, 96)
    ax.set_ylim(59, 89.5)
    ax.set_xticks([10, 25, 40, 60, 75, 90])

    fig.tight_layout()
    if save_stem is not None:
        save_figure(fig, save_stem)
    return fig


def plot_data_gallery_demo(save_stem: Optional[Path] = None) -> plt.Figure:
    """Showcase 2x2 publication-grade data visualization grid (illustrative synthetic data)."""
    apply_kaiming_style(base_font_size=7.8)
    fig, axes = plt.subplots(2, 2, figsize=(COL_WIDTH_DOUBLE, 4.95))
    rng = np.random.default_rng(7)

    # ------------------------------------------------------------------
    # (a) Multi-seed Error-Band Curves + Auto Tail Labels + Zoom Inset
    # ------------------------------------------------------------------
    ax = axes[0, 0]
    style_axes(ax, grid_axis="y")
    ep = np.linspace(0, 100, 50)
    curves = [
        ("Ours", PALETTE["crimson"], "-", 84.9 - 22.0 * np.exp(-ep / 20.0), 0.35 + 0.55 * np.exp(-ep / 30.0), "bold"),
        ("Baseline A", PALETTE["blue"], "-", 83.8 - 23.0 * np.exp(-ep / 22.0), 0.45 + 0.65 * np.exp(-ep / 28.0), "normal"),
        ("Baseline B", PALETTE["teal"], "--", 82.9 - 25.0 * np.exp(-ep / 25.0), 0.50 + 0.65 * np.exp(-ep / 32.0), "normal"),
    ]
    for name, col, ls, mean, std, wt in curves:
        plot_error_band(ax, ep, mean, std, col, lw=1.65 if wt == "bold" else 1.35, ls=ls, alpha=0.14)
    ax.set_xlim(0, 126)
    ax.set_ylim(58, 89)
    ax.set_xlabel("Training epochs")
    ax.set_ylabel("Validation Acc (%)")
    ax.set_title("Multi-seed Convergence (mean ± 1σ)")
    place_tail_labels(
        ax, 100.0,
        [(float(m[-1]), n, c, w) for n, c, _, m, _, w in curves],
        min_gap_frac=0.10, dx_pts=4.0, fontsize=6.7,
    )
    axins = add_zoom_inset(ax, xlim=(75, 100), ylim=(81.2, 86.2), bounds=(0.39, 0.14, 0.40, 0.41), loc1=1, loc2=2)
    for _, col, ls, mean, std, wt in curves:
        plot_error_band(axins, ep, mean, std, col, lw=1.3 if wt == "bold" else 1.05, ls=ls, alpha=0.16)
    axins.set_xticks([80, 90, 100])
    axins.set_yticks([82, 84, 86])
    add_panel_label(ax, "a", x=-0.16, y=1.05)

    # ------------------------------------------------------------------
    # (b) Log-FLOPs vs. Accuracy Scaling / Pareto Frontier
    # ------------------------------------------------------------------
    ax = axes[0, 1]
    families = [
        {
            "name": "Ours",
            "x": [4.6, 17.5, 61.0, 168.0],
            "y": [81.9, 83.6, 85.9, 86.9],
            "color": PALETTE["crimson"],
            "marker": "o",
            "sizes": ["S", "B", "L", "H"],
            "highlight": True,
            "label_offset": (4.0, 0.0),
        },
        {
            "name": "Peer A",
            "x": [5.2, 20.5, 78.0, 210.0],
            "y": [80.2, 82.4, 84.4, 85.5],
            "color": PALETTE["blue"],
            "marker": "s",
            "sizes": ["S", "B", "L", "H"],
            "label_offset": (4.0, 0.0),
        },
        {
            "name": "Peer B",
            "x": [6.5, 24.0, 95.0],
            "y": [79.1, 81.2, 83.4],
            "color": PALETTE["slate"],
            "marker": "^",
            "label_offset": (4.0, -1.5),
        },
    ]
    plot_pareto_frontier(ax, families, xlabel="Inference FLOPs (G, log scale)", ylabel="Top-1 Accuracy (%)")
    ax.set_xlim(3.2, 500)
    ax.set_ylim(78.0, 88.2)
    ax.set_title("Compute–Accuracy Scaling Frontier")
    add_panel_label(ax, "b", x=-0.16, y=1.05)

    # ------------------------------------------------------------------
    # (c) Controlled Ablation Delta Lollipop Chart
    # ------------------------------------------------------------------
    ax = axes[1, 0]
    labels = [
        "Decoupled head (+)",
        "Higher mask ratio (75%)",
        "No tokenizer (pixel MSE)",
        "w/o momentum update",
        "Naïve block masking",
        "Coupled softmax loss",
    ]
    deltas = [1.4, 0.9, 0.3, -1.1, -1.7, -2.4]
    plot_ablation_delta(
        ax, labels, deltas, baseline_label="83.5%", unit="%",
        xlabel="Δ Top-1 Acc", style="lollipop",
    )
    ax.set_title("Single-Factor Ablation Impact")
    add_panel_label(ax, "c", x=-0.44, y=1.05)

    # ------------------------------------------------------------------
    # (d) Block-Structured Cosine Distance Matrix
    # ------------------------------------------------------------------
    ax = axes[1, 1]
    n = 90
    mat = rng.uniform(0.60, 0.92, (n, n))
    for b0, b1 in [(0, 30), (30, 60), (60, 90)]:
        mat[b0:b1, b0:b1] = rng.uniform(0.14, 0.42, (b1 - b0, b1 - b0))
    mat = 0.5 * (mat + mat.T)
    np.fill_diagonal(mat, 0.0)
    plot_distance_matrix(
        fig, ax, mat, block_splits=[30, 60], cmap=get_sequential_cmap(),
        colorbar_label="Cosine distance", vmin=0.0, vmax=1.0,
        xlabel="Sentence index (sorted by group)", ylabel="Sentence index",
    )
    ax.set_xticks([15, 45, 75])
    ax.set_xticklabels(["G1", "G2", "G3"])
    ax.set_yticks([15, 45, 75])
    ax.set_yticklabels(["G1", "G2", "G3"])
    ax.set_title("Block-Structured Similarity Matrix")
    add_panel_label(ax, "d", x=-0.26, y=1.05)

    fig.subplots_adjust(left=0.10, right=0.95, top=0.91, bottom=0.145, wspace=0.40, hspace=0.42)
    fig.text(
        0.5, 0.018,
        "Illustrative synthetic data generated with scripts/kaiming_plot_kit.py (v2) — all four panels share unified design tokens.",
        ha="center", va="bottom", fontsize=6.5, color=PALETTE["slate"], style="italic",
    )
    if save_stem is not None:
        save_figure(fig, save_stem)
    return fig


def main() -> None:
    parser = argparse.ArgumentParser(description="Kaiming-style academic plotting engine (v2).")
    parser.add_argument("--demo", action="store_true", help="Generate Myth-Killer & Sweet-Spot demos.")
    parser.add_argument("--gallery", action="store_true", help="Generate 2x2 showcase data gallery.")
    parser.add_argument("--all", action="store_true", help="Generate all demo and gallery figures.")
    parser.add_argument("--outdir", type=Path, default=Path("./demo_figs"), help="Output directory.")
    args = parser.parse_args()

    ran = False
    if args.demo or args.all:
        fig1 = plot_myth_killer_demo(args.outdir / "archetype1_myth_killer")
        plt.close(fig1)
        fig2 = plot_sweet_spot_demo(args.outdir / "archetype5_sweet_spot")
        plt.close(fig2)
        ran = True
    if args.gallery or args.all:
        fig3 = plot_data_gallery_demo(args.outdir / "showcase_data_gallery")
        plt.close(fig3)
        ran = True
    if not ran:
        parser.print_help()


if __name__ == "__main__":
    main()
