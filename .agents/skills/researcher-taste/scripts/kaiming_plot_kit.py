#!/usr/bin/env python3
"""
kaiming_plot_kit.py (v7) — Publication-grade Matplotlib plotting engine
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
from matplotlib.patches import FancyArrowPatch
from mpl_toolkits.axes_grid1 import make_axes_locatable
from mpl_toolkits.axes_grid1.inset_locator import mark_inset
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np

__all__ = [
    "PALETTE",
    "SERIES_COLORS",
    "COL_WIDTH_SINGLE",
    "COL_WIDTH_DOUBLE",
    "GRID_ALPHA",
    "apply_kaiming_style",
    "apply_paper_serif_style",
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
    "plot_radar_chart",
    "plot_bubble_frontier",
    "plot_hero_bars",
    "plot_scaling_speedup",
    "plot_grouped_bars_academic",
    "plot_stacked_decomp",
    "plot_radial_metric_bars",
    "plot_dot_whisker_broken",
    "plot_pca3d_clean",
    "draw_subspace_projection_diagram",
    "plot_streaming_alarm",
    "plot_entropy_contours",
    "MORANDI_PALETTES",
    "get_density_wash_cmap",
    "plot_embedding_projection",
    "plot_umap_manifold",
    "plot_pca_biplot",
    "plot_neural_geometry_3d",
    "save_figure",
    "plot_myth_killer_demo",
    "plot_sweet_spot_demo",
    "plot_data_gallery_demo",
    "plot_cvpr_showcase_demo",
    "plot_exp_scaling_ebr_demo",
    "plot_exp_radial_multimodal_demo",
    "plot_exp_theory_geometry_demo",
    "plot_exp_streaming_diagnostics_demo",
    "plot_exp_tsne_umap_demo",
    "plot_exp_pca_neural_geometry_demo",
]

# Muted academic color palette + modern CVPR editorial accents (Single Source of Truth)
PALETTE: Dict[str, str] = {
    "crimson": "#C44E52",      # Primary highlight / Ours (classic preset)
    "blue": "#2B6CB0",         # Primary baseline / Strong comparator
    "teal": "#2A9D8F",         # Secondary highlight / Transfer metric
    "amber": "#D97706",        # Secondary baseline
    "purple": "#6B46C1",       # Third baseline
    "slate": "#718096",        # Neutral / Weak baseline / Reference
    "charcoal": "#2D3748",     # Axis text & spines
    "grid": "#CBD5E0",         # Subtle dashed grid
    "gray_fill": "#EBEBEB",    # Default setting / shaded band
    # Modern CVPR pastel / editorial additions
    "navy": "#1B3B6F",         # Hero bar / optimal star marker
    "sky_bar": "#9BBCE0",      # Soft baseline bar
    "sky_tint": "#EBF3FC",     # Optimal quadrant / callout pill fill
    "terracotta": "#D99262",   # Hatched ablation / negative contrast bar
    "lavender": "#8B6BB1",     # Radar / multi-model series
    "sage": "#5A9E6F",         # Radar / encoder series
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


def apply_kaiming_style(base_font_size: float = 8.0, preset: str = "sans") -> None:
    """Configure Matplotlib rcParams for crisp, publication-grade ML conference plots.

    Pass ``preset="serif"`` (or call ``apply_paper_serif_style()``) for Matplotlib Times + STIX math typography.
    """
    if preset == "serif":
        apply_paper_serif_style(base_font_size=base_font_size)
        return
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


def apply_paper_serif_style(base_font_size: float = 8.0) -> None:
    """Configure Matplotlib serif + STIX math print typography."""
    mpl.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": base_font_size,
        "axes.titlesize": base_font_size + 0.5,
        "axes.titleweight": "bold",
        "axes.titlepad": 5.0,
        "axes.labelsize": base_font_size,
        "axes.labelpad": 3.5,
        "axes.edgecolor": "#1F2937",
        "axes.linewidth": 0.65,
        "axes.labelcolor": "#1F2937",
        "xtick.labelsize": base_font_size - 0.8,
        "ytick.labelsize": base_font_size - 0.8,
        "xtick.color": "#1F2937",
        "ytick.color": "#1F2937",
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.4,
        "ytick.major.size": 2.4,
        "xtick.minor.size": 1.4,
        "ytick.minor.size": 1.4,
        "legend.frameon": False,
        "legend.fontsize": base_font_size - 0.9,
        "lines.linewidth": 1.35,
        "lines.solid_capstyle": "round",
        "grid.color": "#E5E9F0",
        "grid.linestyle": "-",
        "grid.linewidth": 0.55,
        "grid.alpha": 0.95,
        "figure.dpi": 150,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.05,
        "savefig.facecolor": "white",
        "pdf.fonttype": 42,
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


def _vector(values, name, length=None):
    """Prevent silent zip truncation and accidental NumPy broadcasting."""
    a = np.asarray(values, dtype=float)
    if a.ndim != 1 or not a.size or not np.all(np.isfinite(a)):
        raise ValueError(f"{name} must be a non-empty finite 1-D array")
    if length is not None and len(a) != length:
        raise ValueError(f"{name}: expected {length} values, received {len(a)}")
    return a


def _errors(values, n, name="err"):
    a = np.asarray(values, dtype=float)
    if a.ndim == 0:
        a = np.full(n, a.item())
    if a.shape not in ((n,), (2, n)) or not np.all(np.isfinite(a)) or np.any(a < 0):
        raise ValueError(f"{name} must contain finite nonnegative errors (scalar, N or 2 by N)")
    return a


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
    x = _vector(x, "x")
    mean = _vector(mean, "mean", len(x))
    std = _errors(std, len(x), "std")
    if std.ndim != 1:
        raise ValueError("std must be a scalar or a vector of standard deviations")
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
        xs = _vector(fam["x"], "x")
        ys = _vector(fam["y"], "y", len(xs))
        if x_log and np.any(xs <= 0):
            raise ValueError("Log costs must be positive")
        if fam.get("sizes") is not None and len(fam["sizes"]) != len(xs):
            raise ValueError("Provide one size label per point")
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
        pts_sorted = sorted(all_pts, key=lambda p: (p[0], -p[1]))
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
    unit: str = " pp",
    pos_color: Optional[str] = None,
    neg_color: Optional[str] = None,
    xlabel: str = "Δ Top-1 Accuracy",
    style: str = "bar",
) -> None:
    """Signed contrasts. Accuracy differences default to percentage points."""
    style_axes(ax, grid_axis="x")
    pcol = pos_color or PALETTE["teal"]
    ncol = neg_color or PALETTE["crimson"]

    y_pos = np.arange(len(labels))[::-1]
    d_arr = _vector(deltas, "deltas", len(labels))
    max_abs = max(float(np.max(np.abs(d_arr))), 0.5)

    for yi, dv in zip(y_pos, d_arr):
        col = pcol if dv >= 0 else ncol
        if style == "lollipop":
            ax.hlines(yi, 0.0, dv, color=col, lw=2.1, zorder=3)
            ax.scatter([dv], [yi], s=44, color=col, edgecolor="white", linewidth=0.8, zorder=4)
        else:
            ax.barh(yi, dv, height=0.58, color=col, alpha=0.88, edgecolor=col, linewidth=0.6, zorder=3)

        txt = f"{dv:+.1f}{unit}" if dv != 0 else f"0.0{unit}"
        dx_pad = 0.045 * max_abs if dv >= 0 else -0.045 * max_abs
        ha = "left" if dv >= 0 else "right"
        t = ax.text(
            dv + dx_pad, yi, txt, va="center", ha=ha,
            fontsize=mpl.rcParams["font.size"] - 0.9,
            fontweight="bold", color=col,
        )
        t.set_path_effects(_text_halo(2.0, "white"))

    ax.axvline(0.0, color=PALETTE["charcoal"], lw=0.95, zorder=4)

    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=mpl.rcParams["font.size"] - 0.7)
    ax.set_xlim(-1.45 * max_abs, 1.45 * max_abs)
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
        ax.set_xlabel("Iterations (thousands)")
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
        label="Training error rises\nwith depth",
        text_xy=(44.0, 14.2),
        pad=0.2,
        rad=-0.16,
        mutation_scale=7.5,
    )

    fig.tight_layout(w_pad=1.6, rect=(0, 0.08, 1, 1))
    fig.text(0.5, 0.01, "Illustrative synthetic curves", ha="center", fontsize=7)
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

    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.text(0.5, 0.01, "Illustrative synthetic sweep", ha="center", fontsize=7)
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
    # (c) Controlled Ablation Diverging Delta Bars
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
        ax, labels, deltas, baseline_label="83.5%", unit=" pp",
        xlabel="Δ Top-1 Acc", style="bar",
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
    ax.set_title("Block-Structured Distance Matrix")
    add_panel_label(ax, "d", x=-0.26, y=1.05)

    fig.subplots_adjust(left=0.10, right=0.95, top=0.91, bottom=0.145, wspace=0.40, hspace=0.42)
    fig.text(
        0.5, 0.018,
        "Synthetic examples. Shaded bands illustrate ±1 SD. Darker cells indicate larger distances.",
        ha="center", va="bottom", fontsize=6.5, color=PALETTE["slate"], style="italic",
    )
    if save_stem is not None:
        save_figure(fig, save_stem)
    return fig


def plot_radar_chart(
    ax: plt.Axes,
    categories: Sequence[str],
    series: Sequence[Dict[str, Any]],
    r_min: float = 0.0,
    r_max: float = 100.0,
    r_ticks: Sequence[float] = (25, 50, 75, 100),
    highlight_best: bool = True,
    polygon_grid: bool = True,
    label_pad: float = 1.14,
) -> None:
    """Modern CVPR-style multi-benchmark radar chart (inspired by GUIDE Fig. 1).

    ``ax`` must be created with ``subplot_kw={'projection': 'polar'}``.
    Each series dict:
        {"name": str, "values": Sequence[float], "color": str, "highlight": bool (opt)}
    """
    n = len(categories)
    if not series or n < 3:
        raise ValueError("Radar charts require a series and at least three categories")
    for item in series:
        _vector(item["values"], "values", n)
    angles = np.linspace(0, 2 * np.pi, n, endpoint=False)
    angles_closed = np.concatenate([angles, [angles[0]]])

    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)
    ax.set_ylim(r_min, r_max)
    ax.set_yticks([])
    ax.set_xticks(angles)
    ax.set_xticklabels([])
    ax.spines["polar"].set_visible(False)
    ax.grid(False)

    # Radial spokes
    for ang in angles:
        ax.plot([ang, ang], [r_min, r_max], color=PALETTE["grid"], lw=0.7, ls="-", zorder=0)

    # Concentric polygon (or circle) grid rings
    ring_ang = angles_closed if polygon_grid else np.linspace(0, 2 * np.pi, 180)
    for rt in r_ticks:
        is_outer = rt == r_ticks[-1]
        ax.plot(
            ring_ang, np.full_like(ring_ang, rt),
            color="#94A3B8" if is_outer else PALETTE["grid"],
            lw=0.95 if is_outer else 0.6,
            ls="-" if is_outer else "--",
            zorder=0,
        )

    # Plot series (non-highlighted first, Ours on top)
    ordered = sorted(series, key=lambda s: bool(s.get("highlight", False)))
    for s in ordered:
        vals = np.asarray(s["values"], dtype=float)
        vals_closed = np.concatenate([vals, [vals[0]]])
        col = s["color"]
        hi = bool(s.get("highlight", False))
        ax.fill(angles_closed, vals_closed, color=col, alpha=0.18 if hi else 0.09, zorder=3 if hi else 1)
        ax.plot(
            angles_closed, vals_closed, color=col,
            lw=2.0 if hi else 1.2, ls="-", label=s["name"], zorder=4 if hi else 2,
        )
        if hi:
            ax.scatter(
                angles, vals, s=30, color=col, edgecolor="white", linewidth=0.75, zorder=5,
            )

    # Category labels (+ optional best numeric value underneath in crimson)
    all_vals = np.vstack([np.asarray(s["values"], dtype=float) for s in series])
    best_vals = np.max(all_vals, axis=0)
    span = r_max - r_min
    for i, (ang, cat, bv) in enumerate(zip(angles, categories, best_vals)):
        deg = np.degrees(ang) % 360
        if 15 < deg < 165:
            ha = "left"
        elif 195 < deg < 345:
            ha = "right"
        else:
            ha = "center"
        va = "bottom" if (deg < 55 or deg > 305) else ("top" if 125 < deg < 235 else "center")
        r_lbl = r_min + span * label_pad
        ax.text(
            ang, r_lbl, cat, ha=ha, va=va,
            fontsize=mpl.rcParams["font.size"] - 0.9,
            fontweight="bold", color=PALETTE["charcoal"],
        )
        if highlight_best:
            ax.text(
                ang, r_lbl - span * 0.085 if va == "bottom" else r_lbl + span * 0.095 if va == "top" else r_lbl,
                f"{bv:.1f}" if va != "center" else "",
                ha=ha, va=va, fontsize=mpl.rcParams["font.size"] - 1.5,
                color=PALETTE["crimson"], fontweight="bold",
            )


def plot_bubble_frontier(
    ax: plt.Axes,
    points: Sequence[Dict[str, Any]],
    xlabel: str = "Mean Latency per Query (s)",
    ylabel: str = "Accuracy (%)",
    optimal_box: Optional[Tuple[float, float, float, float]] = None,
    curve_xy: Optional[Tuple[Sequence[float], Sequence[float]]] = None,
    callout_text: Optional[str] = None,
    callout_xy: Optional[Tuple[float, float]] = None,
) -> None:
    """Modern CVPR accuracy–latency bubble frontier (inspired by FMLR Fig. 4a).

    Each point dict:
        {
            "name": str, "x": float, "y": float, "color": str,
            "size": float (opt, default 95), "marker": str (opt),
            "hero": bool (opt), "label_offset": Tuple[float, float] (offset pts),
            "ha": str (opt), "leader": bool (opt),
        }
    """
    style_axes(ax, grid_axis="both")
    ax.grid(True, linestyle=":", alpha=0.55, color=PALETTE["grid"])

    if optimal_box is not None:
        ox, oy, ow, oh = optimal_box
        rect = mpl.patches.Rectangle(
            (ox, oy), ow, oh,
            facecolor=PALETTE["sky_tint"], edgecolor="#BFDBFE",
            lw=0.8, ls="-", alpha=0.75, zorder=0,
        )
        ax.add_patch(rect)

    if curve_xy is not None:
        cx, cy = np.asarray(curve_xy[0], dtype=float), np.asarray(curve_xy[1], dtype=float)
        # Smooth quadratic Bezier trajectory arrow pointing toward the hero optimum
        t = np.linspace(0, 1, 80)
        bx = (1 - t) ** 2 * cx[0] + 2 * (1 - t) * t * cx[1] + t ** 2 * cx[2]
        by = (1 - t) ** 2 * cy[0] + 2 * (1 - t) * t * cy[1] + t ** 2 * cy[2]
        ax.plot(bx[:-3], by[:-3], color=PALETTE["navy"], lw=1.4, alpha=0.88, zorder=2)
        ax.annotate(
            "", xy=(bx[-1], by[-1]), xytext=(bx[-6], by[-6]),
            arrowprops=dict(arrowstyle="-|>", color=PALETTE["navy"], lw=1.2, mutation_scale=11),
            zorder=2,
        )

    for pt in points:
        hero = bool(pt.get("hero", False))
        col = pt.get("color", PALETTE["navy"] if hero else PALETTE["slate"])
        marker = pt.get("marker", "*" if hero else "o")
        size = pt.get("size", 170 if hero else 85)
        ax.scatter(
            [pt["x"]], [pt["y"]], s=size, color=col, marker=marker,
            edgecolor="white", linewidth=0.9, zorder=5 if hero else 4,
        )
        dx, dy = pt.get("label_offset", (8, 0))
        ha = pt.get("ha", "left" if dx >= 0 else "right")
        draw_leader = bool(pt.get("leader", False))
        lbl = ax.annotate(
            pt["name"],
            xy=(pt["x"], pt["y"]),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=mpl.rcParams["font.size"] - (0.3 if hero else 0.7),
            fontweight="bold" if hero else "normal",
            color=PALETTE["navy"] if hero else PALETTE["charcoal"],
            ha=ha, va="center",
            arrowprops=dict(arrowstyle="-", color=PALETTE["slate"], lw=0.75, shrinkA=1, shrinkB=5) if draw_leader else None,
            path_effects=_text_halo(2.2, "white"),
            zorder=6,
        )
        _ = lbl

    if callout_text and callout_xy is not None:
        ax.text(
            callout_xy[0], callout_xy[1], callout_text,
            ha="center", va="center",
            fontsize=mpl.rcParams["font.size"] - 0.8,
            fontweight="bold", color=PALETTE["navy"],
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#DBEAFE", edgecolor="#93C5FD", lw=0.8),
            zorder=6,
        )

    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)


def plot_hero_bars(
    ax: plt.Axes,
    labels: Sequence[str],
    values: Sequence[float],
    hero_idx: int = 0,
    hatched_indices: Sequence[int] = (),
    divider_before: Optional[int] = None,
    callout_text: Optional[str] = None,
    callout_span: Optional[Tuple[int, int]] = None,
    delta_annotations: Optional[Dict[int, str]] = None,
    ylim: Optional[Tuple[float, float]] = None,
    ylabel: str = "Accuracy (%)",
    fmt: str = "{:.2f}",
) -> None:
    """Modern CVPR hero + uniform baseline + hatched ablation bar chart (inspired by FMLR Fig. 4b)."""
    style_axes(ax, grid_axis="y")
    ax.grid(True, axis="y", linestyle=":", alpha=0.55, color=PALETTE["grid"])
    xs = np.arange(len(labels))
    vals = _vector(values, "values", len(labels))
    if not 0 <= hero_idx < len(labels):
        raise ValueError("hero_idx is out of range")
    hatch_set = set(hatched_indices)

    for i, (xi, v) in enumerate(zip(xs, vals)):
        if i == hero_idx:
            ax.bar(xi, v, width=0.56, color=PALETTE["navy"], edgecolor="none", zorder=3)
        elif i in hatch_set:
            ax.bar(
                xi, v, width=0.56, color="#E9B996", edgecolor="#A45E32",
                hatch="///", linewidth=0.9, zorder=3,
            )
        else:
            ax.bar(xi, v, width=0.56, color=PALETTE["sky_bar"], edgecolor="none", zorder=3)

        ax.text(
            xi, v + 0.08 * ((ylim[1] - ylim[0]) if ylim else max(vals) * 0.15),
            fmt.format(v),
            ha="center", va="bottom",
            fontsize=mpl.rcParams["font.size"] - 0.8,
            fontweight="bold" if (i == hero_idx or i in hatch_set) else "normal",
            color=PALETTE["navy"] if i == hero_idx else ("#8C4B24" if i in hatch_set else PALETTE["charcoal"]),
        )

    if delta_annotations:
        y_span = (ylim[1] - ylim[0]) if ylim else max(vals) * 0.2
        for idx, dtxt in delta_annotations.items():
            ax.text(
                xs[idx], vals[idx] + 0.22 * y_span, dtxt,
                ha="center", va="bottom",
                fontsize=mpl.rcParams["font.size"] - 0.9,
                fontweight="bold", color=PALETTE["crimson"],
            )

    if divider_before is not None and 0 < divider_before < len(labels):
        ax.axvline(divider_before - 0.5, color=PALETTE["slate"], ls="--", lw=0.85, alpha=0.75, zorder=2)

    if callout_text and callout_span is not None:
        i0, i1 = callout_span
        y_top = (ylim[1] - 0.095 * (ylim[1] - ylim[0])) if ylim else float(np.max(vals)) * 1.03
        cx = 0.5 * (xs[i0] + xs[i1])
        ax.text(
            cx, y_top, callout_text,
            ha="center", va="center",
            fontsize=mpl.rcParams["font.size"] - 0.8,
            fontweight="bold", color=PALETTE["navy"],
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#DBEAFE", edgecolor="#93C5FD", lw=0.8),
            zorder=5,
        )

    ax.set_xticks(xs)
    ax.set_xticklabels(labels, fontsize=mpl.rcParams["font.size"] - 0.9)
    if ylim is not None:
        ax.set_ylim(*ylim)
    ax.set_ylabel(ylabel)


def plot_cvpr_showcase_demo(save_stem: Optional[Path] = None) -> plt.Figure:
    """3-panel modern CVPR editorial plot showcase (Radar + Bubble Frontier + Hero/Hatched Bars)."""
    apply_kaiming_style(base_font_size=7.9)
    fig = plt.figure(figsize=(10.2, 3.65))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.12, 1.08, 1.05], wspace=0.30, left=0.04, right=0.985, top=0.81, bottom=0.25)

    # (a) Multi-Benchmark Radar Chart (GUIDE Fig. 1 style)
    ax_rad = fig.add_subplot(gs[0, 0], projection="polar")
    cats = ["VSI-Bench", "MMSI", "ViewSpatial", "CV-Bench", "ScanRefer", "Scan2Cap"]
    radar_series = [
        {"name": "Ours (9B)", "values": [64.2, 52.6, 56.6, 84.9, 63.1, 61.2], "color": PALETTE["crimson"], "highlight": True},
        {"name": "Qwen-VL",   "values": [51.0, 41.2, 42.5, 71.3, 47.0, 46.5], "color": PALETTE["blue"]},
        {"name": "VLM-3R",    "values": [44.8, 36.4, 48.2, 64.5, 51.4, 39.2], "color": PALETTE["lavender"]},
        {"name": "Baseline",  "values": [38.2, 31.0, 34.0, 56.2, 35.8, 49.0], "color": PALETTE["amber"]},
    ]
    plot_radar_chart(ax_rad, cats, radar_series, r_min=20, r_max=92, r_ticks=(35, 55, 75, 92), label_pad=1.09)
    ax_rad.set_title("Multi-Benchmark Profile", pad=22, fontweight="bold", color=PALETTE["charcoal"])
    ax_rad.text(-0.14, 1.19, "(a)", transform=ax_rad.transAxes, fontsize=9.2, fontweight="bold", color=PALETTE["charcoal"])
    ax_rad.legend(
        loc="upper center", bbox_to_anchor=(0.5, -0.17),
        ncol=2, frameon=True, facecolor="#F8FAFC", edgecolor=PALETTE["grid"],
        fontsize=6.6, handlelength=1.4, columnspacing=1.0,
    )

    # (b) Accuracy-Latency Bubble Frontier (FMLR Fig. 4a style)
    ax_bub = fig.add_subplot(gs[0, 1])
    bub_pts = [
        {"name": "Ours-8B",    "x": 2.1,  "y": 79.1, "color": PALETTE["navy"], "marker": "*", "size": 195, "hero": True, "label_offset": (9, 1)},
        {"name": "Visual CoT", "x": 5.2,  "y": 76.4, "color": PALETTE["blue"], "size": 80, "label_offset": (-14, -22), "ha": "center", "leader": True},
        {"name": "Refine CoT", "x": 7.5,  "y": 76.4, "color": "#5B9BD5", "size": 75, "label_offset": (12, 16), "ha": "left", "leader": True},
        {"name": "Instruct",   "x": 8.2,  "y": 75.8, "color": PALETTE["amber"], "size": 72, "label_offset": (12, -3), "ha": "left", "leader": True},
        {"name": "Thinking",   "x": 21.8, "y": 74.0, "color": "#94A3B8", "size": 210, "label_offset": (-2, 19), "ha": "center"},
        {"name": "LVR-7B",     "x": 3.0,  "y": 72.1, "color": "#64748B", "marker": "s", "size": 44, "label_offset": (8, 0)},
    ]
    hero, reference = bub_pts[0], bub_pts[4]
    speedup = reference["x"] / hero["x"]
    gain = hero["y"] - reference["y"]
    plot_bubble_frontier(
        ax_bub, bub_pts,
        xlabel="Mean Latency per Query (s)",
        ylabel="Macro4 Accuracy (%)",
        optimal_box=(0.4, 77.5, 4.6, 3.2),
        curve_xy=([20.2, 8.8, 2.55], [73.9, 73.2, 78.35]),
        callout_text=f"{speedup:.1f}× faster, {gain:+.1f} pp",
        callout_xy=(12.2, 72.5),
    )
    ax_bub.set_xlim(0.4, 24.5)
    ax_bub.set_ylim(70.5, 80.7)
    ax_bub.set_xticks([2, 6, 10, 14, 18, 22])
    ax_bub.set_title("Accuracy–Latency Frontier", pad=9)
    add_panel_label(ax_bub, "b", x=-0.16, y=1.06)

    # (c) Hero + Hatched Ablation Bars (FMLR Fig. 4b style)
    ax_bar = fig.add_subplot(gs[0, 2])
    seconds = [0.77, 1.05, 1.04, 1.04]
    bar_labels = [f"{label}\n({sec:.2f}s)" for label, sec in
                  zip(["Learned", "Fix-2", "Fix-4", "Fix-8"], seconds)] + ["K≥0 RL\n(K=0)"]
    bar_vals = [72.34, 72.28, 72.30, 72.33, 69.77]
    plot_hero_bars(
        ax_bar, bar_labels, bar_vals,
        hero_idx=0, hatched_indices=(4,), divider_before=4,
        callout_text=f"{1 - seconds[0]/seconds[1]:.0%} less time vs Fix-2", callout_span=(0, 3),
        delta_annotations={4: f"{bar_vals[4] - bar_vals[0]:+.2f} pp"},
        ylim=(68.8, 73.55), ylabel="Macro8 Accuracy (%)", fmt="{:.2f}",
    )
    ax_bar.set_title("Stopping & Zero-Latent RL", pad=9)
    add_panel_label(ax_bar, "c", x=-0.16, y=1.06)

    fig.text(
        0.5, 0.015,
        "Synthetic illustration. Panel (b) compares Ours-8B with Thinking. Accuracy differences are in percentage points.",
        ha="center", va="bottom", fontsize=6.5, color=PALETTE["slate"], style="italic",
    )
    if save_stem is not None:
        save_figure(fig, save_stem)
    return fig


# =============================================================================
# v4 Academic Paper-Serif Primitives (EBR / ACTUS / AuEmoChat / SADL Style)
# =============================================================================

def _logit_pct_fwd(p: np.ndarray) -> np.ndarray:
    """Smooth monotone logit transform for accuracy (%) in (0, 100)."""
    p = np.asarray(p, dtype=float)
    if not np.all(np.isfinite(p)) or np.any((p <= 0) | (p >= 100)):
        raise ValueError("Logit scale requires percentages and interval ends strictly in (0, 100). Use a linear axis at the boundaries.")
    return np.log(p) - np.log(100.0 - p)


def plot_scaling_speedup(
    ax: plt.Axes,
    series: Sequence[Dict[str, Any]],
    speedup_arrows: Sequence[Dict[str, Any]] = (),
    x_ticks: Optional[Sequence[float]] = None,
    x_log: bool = True,
    logit_y: bool = False,
    y_ticks_pct: Sequence[float] = (90, 95, 98, 99, 99.5, 99.8, 99.9, 99.98),
    xlabel: str = "Iterations",
    ylabel: str = "Exact accuracy (%)",
) -> None:
    """EBR Fig. 4 & 5-style scaling curve with hollow markers, error bars & speedup arrows.

    Each series dict:
        {"name": str, "x": seq, "y": seq, "err": seq (opt), "color": str,
         "marker": str (opt), "ls": str (opt), "lw": float (opt), "fill": bool (opt)}
    Each speedup_arrow dict:
        {"x1": float, "x2": float, "y": float (in %), "label": str, "dy": float (pts, opt)}
    """
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, which="major", color="#E5E9F0", lw=0.55)
    ax.set_axisbelow(True)

    y_fn = _logit_pct_fwd if logit_y else (lambda v: np.asarray(v, dtype=float))

    for s in series:
        xs = _vector(s["x"], "x")
        if x_log and np.any(xs <= 0):
            raise ValueError("Log costs must be positive")
        ys_raw = _vector(s["y"], "y", len(xs))
        ys = y_fn(ys_raw)
        col = s["color"]
        mk = s.get("marker", "o")
        ls = s.get("ls", "-")
        lw = s.get("lw", 1.35)
        mfc = col if s.get("fill", False) else "white"

        if s.get("err") is not None:
            err_raw = _errors(s["err"], len(xs))
            if logit_y:
                lower, upper = (err_raw, err_raw) if err_raw.ndim == 1 else err_raw
                y_lo = ys - y_fn(ys_raw - lower)
                y_hi = y_fn(ys_raw + upper) - ys
                yerr = np.vstack([y_lo, y_hi])
            else:
                yerr = err_raw
            ax.errorbar(
                xs, ys, yerr=yerr, color=col, fmt=mk, ls=ls, lw=lw,
                mfc=mfc, mec=col, mew=1.05, ms=4.3,
                elinewidth=0.72, capsize=2.0, capthick=0.65,
                label=s["name"], zorder=4 if s.get("hero") else 3,
            )
        else:
            ax.plot(
                xs, ys, color=col, marker=mk, ls=ls, lw=lw,
                mfc=mfc, mec=col, mew=1.05, ms=4.3,
                label=s["name"], zorder=4 if s.get("hero") else 3,
            )

    if x_log:
        ax.set_xscale("log")
    if x_ticks is not None:
        ax.set_xticks(x_ticks)
        ax.set_xticklabels([f"{t:g}" for t in x_ticks])
        ax.xaxis.set_minor_locator(mpl.ticker.NullLocator())

    if logit_y:
        yt_vals = y_fn(np.asarray(y_ticks_pct, dtype=float))
        ax.set_yticks(yt_vals)
        ax.set_yticklabels([f"{t:g}" for t in y_ticks_pct])
        lo, hi = ax.get_ylim()
        ax.set_ylim(min(lo, float(yt_vals.min()) - 0.15), max(hi, float(yt_vals.max()) + 0.25))

    for sp in speedup_arrows:
        yp = float(y_fn(np.asarray([sp["y"]]))[0])
        x1, x2 = float(sp["x1"]), float(sp["x2"])
        ax.annotate(
            "", xy=(x2, yp), xytext=(x1, yp),
            arrowprops=dict(arrowstyle="<->", color="#1F2937", lw=0.85, mutation_scale=7.5, shrinkA=0, shrinkB=0),
            zorder=5,
        )
        xm = np.sqrt(x1 * x2) if x_log else 0.5 * (x1 + x2)
        ax.annotate(
            sp["label"], xy=(xm, yp), xytext=(0, sp.get("dy", 4.5)),
            textcoords="offset points", ha="center", va="bottom",
            fontsize=mpl.rcParams["font.size"] - 1.1, fontweight="bold", color="#1F2937",
            path_effects=_text_halo(2.2, "white"), zorder=6,
        )

    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)


def plot_grouped_bars_academic(
    ax: plt.Axes,
    groups: Sequence[str],
    series: Sequence[Dict[str, Any]],
    ylabel: str = "AUROC",
    ylim: Optional[Tuple[float, float]] = None,
) -> None:
    """ACTUS Fig. 4a/5d-style crisp grouped bar chart with steel-navy/sky/slate palette."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, axis="y", color="#E5E9F0", lw=0.55)
    ax.set_axisbelow(True)

    ng = len(groups)
    ns = len(series)
    x = np.arange(ng, dtype=float)
    total_w = 0.76
    if not ns:
        raise ValueError("At least one series is required")
    bw = total_w / ns
    for i, s in enumerate(series):
        offset = -0.5 * total_w + (i + 0.5) * bw
        vals = _vector(s["values"], "values", ng)
        err = _errors(s["err"], ng) if s.get("err") is not None else None
        ec = s.get("edge", "#475569" if s["color"].lower() in ("#ffffff", "white") else "none")
        ax.bar(
            x + offset, vals, width=bw * 0.88,
            color=s["color"], edgecolor=ec, linewidth=0.55 if ec != "none" else 0.0,
            yerr=err, error_kw=dict(ecolor="#334155", elinewidth=0.6, capsize=1.5, capthick=0.55),
            label=s["name"], zorder=3,
        )
    ax.set_xticks(x)
    ax.set_xticklabels(groups)
    if ylim is not None:
        ax.set_ylim(*ylim)
    ax.set_ylabel(ylabel)


def plot_stacked_decomp(
    ax: plt.Axes,
    row_labels: Sequence[str],
    segments: Sequence[Dict[str, Any]],
    xlabel: str = "Share of total shift loss (%)",
) -> None:
    """ACTUS Fig. 5b-style 100% horizontal stacked error-decomposition bar chart."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, axis="x", color="#E5E9F0", lw=0.5)
    ax.set_axisbelow(True)

    y = np.arange(len(row_labels))[::-1]
    left = np.zeros(len(row_labels), dtype=float)
    totals = np.zeros(len(row_labels), dtype=float)
    for seg in segments:
        raw = _vector(seg["values"], "segment", len(row_labels))
        if np.any(raw < 0):
            raise ValueError("Shares require nonnegative components")
        totals += raw
    if np.any(totals <= 0):
        raise ValueError("Cannot normalize a row with zero total")

    for seg in segments:
        raw = np.asarray(seg["values"], dtype=float)
        pct = (raw / totals) * 100.0
        ax.barh(y, pct, left=left, height=0.52, color=seg["color"], edgecolor="white", linewidth=0.8, label=seg["name"], zorder=3)
        tcol = seg.get("text_color", "white" if seg["color"].lower() in ("#1b4f72", "#1f2937", "#1b3b6f") else "#1F2937")
        for yi, li, pi in zip(y, left, pct):
            if pi >= 11.0:
                ax.text(
                    li + 0.5 * pi, yi, f"{pi:.1f}%",
                    ha="center", va="center", fontsize=mpl.rcParams["font.size"] - 1.3,
                    color=tcol, fontweight="bold" if tcol == "white" else "normal", zorder=4,
                )
        left += pct

    ax.set_yticks(y)
    ax.set_yticklabels(row_labels)
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 50, 100])
    ax.set_xlabel(xlabel)


def plot_radial_metric_bars(
    ax: plt.Axes,
    sectors: Sequence[Dict[str, Any]],
    rate_labels: Sequence[str],
    rate_colors: Sequence[str],
    inner_r: float = 0.36,
    outer_r: float = 1.0,
) -> None:
    """AuEmoChat Fig. 3-style circular multi-metric radial bar chart.

    Each sector dict:
        {"name": str, "values": Sequence[float], "vmin": float, "vmax": float,
         "ticks": Tuple[float, float], "best_mode": "max"|"min", "fmt": str (opt)}
    """
    n_sec = len(sectors)
    n_bars = len(rate_labels)
    if not n_sec or not n_bars or len(rate_colors) != n_bars:
        raise ValueError("Provide sectors and one color per rate label")
    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)
    ax.set_ylim(0, outer_r + 0.44)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.spines["polar"].set_visible(False)
    ax.grid(False)

    sec_span = 2 * np.pi / n_sec
    bar_pad = 0.14 * sec_span
    usable = sec_span - 2 * bar_pad
    bw = usable / n_bars

    # Concentric subtle rings
    th_all = np.linspace(0, 2 * np.pi, 240)
    for frac in (0.0, 0.33, 0.67, 1.0):
        rr = inner_r + frac * (outer_r - inner_r)
        ax.plot(th_all, np.full_like(th_all, rr), color="#94A3B8" if frac in (0.0, 1.0) else "#CBD5E1", lw=0.65 if frac in (0.0, 1.0) else 0.45, ls="-" if frac in (0.0, 1.0) else "--", zorder=1)

    for si, sec in enumerate(sectors):
        a0 = si * sec_span
        a_mid = a0 + 0.5 * sec_span
        # Dashed sector divider
        ax.plot([a0, a0], [inner_r - 0.03, outer_r + 0.06], color="#94A3B8", lw=0.65, ls="--", zorder=2)

        vals = _vector(sec["values"], "sector values", n_bars)
        vmin, vmax = float(sec["vmin"]), float(sec["vmax"])
        if not vmin < vmax or np.any((vals < vmin) | (vals > vmax)):
            raise ValueError("Sector limits must include all values")
        fmt = sec.get("fmt", "{:.2f}")
        best_idx = int(np.argmax(vals)) if sec.get("best_mode", "max") == "max" else int(np.argmin(vals))

        for bi, (v, col) in enumerate(zip(vals, rate_colors)):
            ang = a0 + bar_pad + (bi + 0.5) * bw
            norm = (v - vmin) / (vmax - vmin)
            bar_h = norm * (outer_r - inner_r)
            ax.bar(ang, bar_h, width=bw * 0.80, bottom=inner_r, color=col, edgecolor="#334155", linewidth=0.45, zorder=3)

            deg = np.degrees(ang) % 360
            rot = 90 - deg if deg <= 180 else 270 - deg
            ha = "left" if deg <= 180 else "right"
            is_best = (bi == best_idx)
            ax.text(
                ang, inner_r + bar_h + 0.035, fmt.format(v),
                rotation=rot, rotation_mode="anchor", ha=ha, va="center",
                fontsize=mpl.rcParams["font.size"] - 2.2,
                fontweight="bold" if is_best else "normal",
                color="#1D4ED8" if is_best else "#334155",
                zorder=5,
            )

        # Outer metric sector title cleanly outside tallest value readouts
        ax.text(
            a_mid, outer_r + 0.36, sec["name"],
            ha="center", va="center",
            fontsize=mpl.rcParams["font.size"] - 0.85,
            fontweight="bold", color="#1F2937",
        )


def plot_dot_whisker_broken(
    fig: plt.Figure,
    gs_slot: Any,
    rows: Sequence[Dict[str, Any]],
    xlim_left: Tuple[float, float] = (0.0, 15.5),
    xlim_right: Tuple[float, float] = (33.5, 40.5),
    noise_floor: Optional[Tuple[float, float]] = None,
    xlabel: str = "Median paired reach error (mm)",
) -> Tuple[plt.Axes, plt.Axes]:
    """Draw supplied intervals, without inferring the confidence level or noise floor."""
    left_lo, left_hi = _vector(xlim_left, "xlim_left", 2)
    right_lo, right_hi = _vector(xlim_right, "xlim_right", 2)
    if not rows or not left_lo < left_hi < right_lo < right_hi:
        raise ValueError("Provide rows and two disjoint increasing axis ranges")
    def visible(lo, hi):
        return left_lo <= lo <= hi <= left_hi or right_lo <= lo <= hi <= right_hi

    for row in rows:
        med, lo, hi, ref, shift = _vector(
            [row[k] for k in ("ours", "lo", "hi", "frozen", "true_shift")], "row")
        if not (lo <= med <= hi and visible(lo, hi) and visible(ref, ref) and visible(shift, shift)):
            raise ValueError(f"{row['label']}: invalid interval or hidden data. Adjust limits or use a continuous axis.")
    if noise_floor is not None:
        a, b = _vector(noise_floor, "noise_floor", 2)
        if not left_lo <= a < b <= left_hi:
            raise ValueError("The noise floor must lie on the left axis")
    sub = gs_slot.subgridspec(1, 2, width_ratios=[2.55, 1.0], wspace=0.08)
    ax1 = fig.add_subplot(sub[0, 0])
    ax2 = fig.add_subplot(sub[0, 1], sharey=ax1)

    for ax in (ax1, ax2):
        ax.spines["top"].set_visible(False)
        ax.grid(True, axis="x", color="#E5E9F0", lw=0.5)
        ax.set_axisbelow(True)
    ax1.spines["right"].set_visible(False)
    ax2.spines["left"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.tick_params(axis="y", left=False, labelleft=False)

    # Shaded repeat-noise floor on left panel
    if noise_floor is not None:
        ax1.axvspan(a, b, color="#E2E8F0", alpha=0.65, zorder=0)
        ax1.text(0.5 * (a + b), len(rows) - 0.14, "noise\nfloor", ha="center", va="bottom", fontsize=5.6, color="#64748B")

    ys = np.arange(len(rows))[::-1]
    for yi, row in zip(ys, rows):
        # Shaded error band from frozen to nominal
        froz = row["frozen"]
        ours, lo, hi = row["ours"], row["lo"], row["hi"]
        true_s = row["true_shift"]
        for ax in (ax1, ax2):
            # Subtle thick pale baseline span
            ax.plot([ours, froz], [yi, yi], color="#DCE8F3", lw=5.5, solid_capstyle="butt", zorder=1)
            # Supplied interval and point estimate
            ax.plot([lo, hi], [yi, yi], color="#1B4F72", lw=1.25, zorder=3)
            ax.scatter([ours], [yi], s=26, color="#1B4F72", edgecolor="white", linewidth=0.5, zorder=4)
            # True shift hollow diamond
            ax.scatter([true_s], [yi], s=24, marker="D", facecolor="white", edgecolor="#1B4F72", linewidth=0.85, zorder=4)
            # Frozen gray circle
            ax.scatter([froz], [yi], s=24, color="#94A3B8", edgecolor="white", linewidth=0.5, zorder=4)
        # Right-edge reduction %
        delta = f"{(ours - froz) / froz:+.0%}" if froz > 0 else "n/a"
        ax2.text(1.03, yi, delta, transform=ax2.get_yaxis_transform(), ha="left", va="center", fontsize=mpl.rcParams["font.size"] - 1.2, fontweight="bold", color="#1B4F72")

    ax1.set_yticks(ys)
    ax1.set_yticklabels([r["label"] for r in rows], fontsize=mpl.rcParams["font.size"] - 1.1)
    ax1.set_ylim(-0.65, len(rows) - 0.25)
    ax1.set_xlim(*xlim_left)
    ax2.set_xlim(*xlim_right)
    ax1.xaxis.set_major_locator(mpl.ticker.MaxNLocator(4))
    ax2.xaxis.set_major_locator(mpl.ticker.MaxNLocator(2))

    # Crisp diagonal break slashes '//'
    d = 0.025
    kwargs = dict(color="#1F2937", lw=0.75, clip_on=False)
    ax1.plot([1 - d, 1 + d], [-d, d], transform=ax1.transAxes, **kwargs)
    ax2.plot([-d * 2.5, d * 2.5], [-d, d], transform=ax2.transAxes, **kwargs)

    fig.text(0.5 * (ax1.get_position().x0 + ax2.get_position().x1), 0.06, xlabel, ha="center", va="center", fontsize=mpl.rcParams["font.size"] - 0.4, color="#1F2937")
    return ax1, ax2


def plot_pca3d_clean(
    ax: plt.Axes,
    clusters: Sequence[Dict[str, Any]],
    xlabel: str = "PC1",
    ylabel: str = "PC2",
    zlabel: str = "PC3",
    elev: float = 20.0,
    azim: float = -48.0,
) -> None:
    """SADL Fig. 3-style ultra-clean minimal 3D representation geometry scatter."""
    for c in clusters:
        pts = np.asarray(c["points"], dtype=float)
        ax.scatter(
            pts[:, 0], pts[:, 1], pts[:, 2],
            s=8.5, color=c["color"], alpha=0.78, edgecolor="none", label=c["name"], depthshade=True,
        )
    ax.view_init(elev=elev, azim=azim)
    for pane in (ax.xaxis.pane, ax.yaxis.pane, ax.zaxis.pane):
        pane.fill = False
        pane.set_edgecolor("#CBD5E1")
        pane.set_linewidth(0.55)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis._axinfo["grid"]["color"] = (0.86, 0.88, 0.91, 0.85)
        axis._axinfo["grid"]["linewidth"] = 0.45
    ax.set_xticklabels([])
    ax.set_yticklabels([])
    ax.set_zticklabels([])
    ax.tick_params(length=0, pad=0)
    ax.set_xlabel(xlabel, labelpad=-8, fontsize=mpl.rcParams["font.size"] - 1.1)
    ax.set_ylabel(ylabel, labelpad=-8, fontsize=mpl.rcParams["font.size"] - 1.1)
    ax.set_zlabel("")
    ax.text2D(0.03, 0.56, zlabel, transform=ax.transAxes, rotation=90, ha="center", va="center", fontsize=mpl.rcParams["font.size"] - 1.1, color="#1F2937")


def _threshold_arrow(method, reference, target, unit):
    """Compare the least sampled cost reaching a fixed accuracy in each series."""
    def first(series):
        xs = _vector(series["x"], "x")
        ys = _vector(series["y"], "y", len(xs))
        eligible = xs[ys >= target]
        if np.any(xs <= 0) or not eligible.size:
            raise ValueError("Both series need positive costs and a point meeting the target")
        return float(eligible.min())

    x1, x2 = first(method), first(reference)
    return dict(x1=x1, x2=x2, y=target, label=f"{x2/x1:g}× {unit} ratio at ≥{target:g}%")


def plot_exp_scaling_ebr_demo(save_stem: Optional[Path] = None) -> plt.Figure:
    """Flagship 2x2 serif/STIX experimental suite modeled on EBR Fig. 4–5 & ACTUS Fig. 4–5."""
    apply_paper_serif_style(base_font_size=7.9)
    fig = plt.figure(figsize=(7.55, 4.95))
    gs = fig.add_gridspec(2, 2, hspace=0.45, wspace=0.30, left=0.085, right=0.97, top=0.88, bottom=0.115)

    # (a) Test-time iteration scaling
    ax_a = fig.add_subplot(gs[0, 0])
    s_iter = [
        {"name": "Ours (EBR)", "x": [8, 16, 32, 64], "y": [92.1, 96.4, 98.7, 99.4], "err": [0.7, 0.5, 0.3, 0.2], "color": "#1B4F72", "marker": "o", "hero": True},
        {"name": "EqR",        "x": [8, 16, 32, 64], "y": [80.2, 86.2, 90.4, 92.8], "err": [1.8, 1.3, 1.0, 0.8], "color": "#3498DB", "marker": "D", "ls": "-"},
        {"name": "GRAM",       "x": [8, 16, 32],     "y": [80.8, 86.8, 90.9],       "err": [1.6, 1.4, 1.1],      "color": "#5DADE2", "marker": "^", "ls": "--"},
        {"name": "TRM",        "x": [8, 16, 32, 128, 320], "y": [79.2, 83.8, 86.5, 90.2, 92.1], "err": [1.5, 1.2, 1.1, 1.1, 1.0], "color": "#64748B", "marker": "s", "ls": "--"},
    ]
    plot_scaling_speedup(
        ax_a, s_iter,
        speedup_arrows=[_threshold_arrow(s_iter[0], s_iter[1], 92, "cost")],
        x_ticks=[8, 16, 32, 64, 128, 320], xlabel="Iterations", ylabel="Exact accuracy (%)",
    )
    ax_a.set_ylim(75, 101.8)
    ax_a.set_title("(a) Test-time iteration scaling", fontweight="bold", pad=6)
    handles_a, labels_a = ax_a.get_legend_handles_labels()
    fig.legend(handles_a, labels_a, loc="upper center", bbox_to_anchor=(0.292, 0.982), ncol=4, frameon=False, columnspacing=0.95, handletextpad=0.35, fontsize=7.0)

    # (b) Inference compute scaling with nonlinear logit y-axis
    ax_b = fig.add_subplot(gs[0, 1])
    s_comp = [
        {"name": "Ours (stop)", "x": [0.46, 0.50, 0.56, 0.62], "y": [99.66, 99.82, 99.90, 99.90], "err": [0.08, 0.06, 0.05, 0.05], "color": "#1B4F72", "marker": "o", "hero": True},
        {"name": "Ours (fix)",  "x": [0.46, 0.80, 1.5, 2.8, 5.2], "y": [99.64, 99.72, 99.82, 99.88, 99.91], "err": [0.07, 0.06, 0.05, 0.05, 0.05], "color": "#2E86C1", "marker": "o", "ls": "-"},
        {"name": "EqR",         "x": [210.0], "y": [99.78], "color": "#3498DB", "marker": "D"},
        {"name": "GRAM",        "x": [4.6, 9.5, 18.0, 42.0], "y": [92.8, 94.8, 95.3, 95.6], "err": [1.5, 1.3, 1.1, 1.0], "color": "#7FB3D5", "marker": "^", "ls": "--"},
        {"name": "TRM",         "x": [0.9, 3.2, 7.6], "y": [89.4, 90.2, 91.5], "err": [0.8, 0.9, 0.9], "color": "#64748B", "marker": "s", "ls": "--"},
    ]
    plot_scaling_speedup(
        ax_b, s_comp, logit_y=True,
        y_ticks_pct=(90, 95, 98, 99, 99.5, 99.8, 99.9, 99.98),
        speedup_arrows=[dict(_threshold_arrow(s_comp[0], s_comp[2], 99.75, "cost"), dy=-13)],
        x_ticks=[0.5, 1, 2, 5, 10, 20, 50, 200], xlabel="TFLOPs per puzzle", ylabel="Exact accuracy (%)",
    )
    handles_b, labels_b = ax_b.get_legend_handles_labels()
    fig.legend(handles_b, labels_b, loc="upper center", bbox_to_anchor=(0.78, 0.982),
               ncol=5, frameon=False, columnspacing=0.75, handletextpad=0.3, fontsize=6.7)
    ax_b.set_xlim(0.32, 320)
    ax_b.set_title("(b) Inference compute (logit scale)", fontweight="bold", pad=6)

    # (c) ACTUS Fig. 4a: Multi-environment grouped bars
    ax_c = fig.add_subplot(gs[1, 0])
    groups = ["<0.6", "0.6–1.3", "≥1.3", "0.6–1.3 ", "≥1.3 "]
    g_series = [
        {"name": "Shift score (Ours)", "color": "#1B4F72", "values": [0.71, 0.96, 1.00, 0.89, 0.99], "err": [0.05, 0.02, 0.00, 0.03, 0.01]},
        {"name": "Residual energy",    "color": "#94A3B8", "values": [0.49, 0.62, 0.78, 0.56, 0.74], "err": [0.06, 0.05, 0.04, 0.05, 0.04]},
        {"name": "Learned (held-out)", "color": "#5DADE2", "values": [0.64, 0.81, 0.92, 0.71, 0.86], "err": [0.06, 0.04, 0.02, 0.04, 0.03]},
        {"name": "Learned (in-dist.)", "color": "#FFFFFF", "values": [0.69, 0.90, 0.98, 0.84, 0.95], "err": [0.04, 0.03, 0.01, 0.03, 0.02]},
    ]
    plot_grouped_bars_academic(ax_c, groups, g_series, ylabel="AUROC", ylim=(0.35, 1.21))
    ax_c.axvline(2.5, color="#CBD5E1", lw=0.75, ls="--")
    ax_c.text(1.0, -0.155, "PushT", ha="center", va="top", transform=ax_c.get_xaxis_transform(), fontsize=7.0, color="#475569", fontweight="bold")
    ax_c.text(3.5, -0.155, "Cube", ha="center", va="top", transform=ax_c.get_xaxis_transform(), fontsize=7.0, color="#475569", fontweight="bold")
    ax_c.legend(loc="upper center", bbox_to_anchor=(0.5, 1.015), ncol=2, frameon=False, fontsize=6.2, columnspacing=0.9, handletextpad=0.35)
    ax_c.set_title("(c) Detection by shift Fisher norm", fontweight="bold", pad=6)

    # (d) Split right panel: ACTUS Fig. 5b stacked recovery + calibration scatter
    sub_d = gs[1, 1].subgridspec(2, 1, height_ratios=[1.0, 1.38], hspace=0.58)
    ax_d1 = fig.add_subplot(sub_d[0, 0])
    plot_stacked_decomp(
        ax_d1,
        row_labels=["Cube", "PushT"],
        segments=[
            {"name": "Recovered", "values": [5.4, 21.2], "color": "#1B4F72"},
            {"name": r"$L_{\mathrm{est}}$", "values": [2.7, 0.4], "color": "#F5B041"},
            {"name": r"$L_{\mathrm{lat}}$", "values": [5.3, 0.3], "color": "#7F8C8D"},
            {"name": r"$L_{\mathrm{box}}$", "values": [0.8, 0.4], "color": "#1F2937"},
        ],
        xlabel="Share of shift loss (%)",
    )
    ax_d1.legend(loc="lower center", bbox_to_anchor=(0.5, 1.03), ncol=4, frameon=False, fontsize=6.1, columnspacing=0.75, handletextpad=0.3)
    ax_d1.set_title("(d) Loss decomposition & calibration", fontweight="bold", pad=19)

    ax_d2 = fig.add_subplot(sub_d[1, 0])
    rng = np.random.default_rng(11)
    pred = np.linspace(0.54, 0.99, 26)
    meas = np.clip(pred + rng.normal(0, 0.045, size=len(pred)), 0.50, 1.0)
    ax_d2.plot([0.5, 1.0], [0.5, 1.0], color="#475569", lw=0.7, ls="--", zorder=1)
    ax_d2.scatter(pred, meas, s=13, color="#1B4F72", alpha=0.82, edgecolor="white", linewidth=0.35, zorder=3)
    r = np.corrcoef(pred, meas)[0, 1]
    ax_d2.text(0.95, 0.57, f"$r = {r:.2f}$", ha="right", va="bottom", fontsize=7.0, color="#1F2937")
    ax_d2.set_xlim(0.49, 1.02)
    ax_d2.set_ylim(0.49, 1.02)
    ax_d2.set_yticks([0.5, 0.75, 1.0])
    ax_d2.set_xticks([0.5, 0.75, 1.0])
    ax_d2.spines["top"].set_visible(False)
    ax_d2.spines["right"].set_visible(False)
    ax_d2.grid(True, color="#E5E9F0", lw=0.5)
    ax_d2.set_xlabel("Predicted AUROC", labelpad=1.5)
    ax_d2.set_ylabel("Measured", labelpad=2.0)

    fig.text(
        0.5, 0.012,
        "Synthetic data. Ratios use the lowest sampled cost meeting each target for EqR vs EBR (a) or Ours-stop (b).",
        ha="center", va="bottom", fontsize=6.4, color="#64748B", style="italic",
    )
    if save_stem is not None:
        save_figure(fig, save_stem)
    return fig


def plot_exp_radial_multimodal_demo(save_stem: Optional[Path] = None) -> plt.Figure:
    """Flagship 3-panel serif/STIX suite: Radial Metric Bars + 3D PCA + Broken Dot-Whisker."""
    apply_paper_serif_style(base_font_size=7.9)
    fig = plt.figure(figsize=(10.5, 3.65))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.18, 0.92, 1.18], wspace=0.32, left=0.04, right=0.98, top=0.78, bottom=0.17)

    # (a) AuEmoChat Fig. 3: Circular multi-metric radial bar chart
    ax_r = fig.add_subplot(gs[0, 0], projection="polar")
    rate_labels = ["0%", "15%", "30%", "45%", "60%", "75%"]
    rate_colors = ["#CFA5A5", "#D2C3DC", "#B6D2E4", "#C2D8C0", "#DCD9B5", "#E8C99E"]
    sectors = [
        {"name": "EmoACC (↑)",   "values": [58.68, 59.27, 61.04, 60.21, 59.44, 58.93], "vmin": 58.0, "vmax": 61.6, "best_mode": "max", "fmt": "{:.2f}"},
        {"name": "MCD (↓)",      "values": [6.885, 6.893, 6.847, 6.933, 6.947, 6.937], "vmin": 6.80, "vmax": 7.00, "best_mode": "min", "fmt": "{:.3f}"},
        {"name": "SpkSIM (↑)",   "values": [76.51, 76.48, 78.03, 78.53, 77.96, 77.01], "vmin": 75.8, "vmax": 79.0, "best_mode": "max", "fmt": "{:.2f}"},
        {"name": "WER (↓)",      "values": [9.26,  9.31,  9.32,  9.14,  9.45,  9.21],  "vmin": 9.00, "vmax": 9.55, "best_mode": "min", "fmt": "{:.2f}"},
        {"name": "AuEmoACC (↑)", "values": [24.18, 25.17, 27.54, 28.71, 28.14, 26.98], "vmin": 23.5, "vmax": 29.4, "best_mode": "max", "fmt": "{:.2f}"},
    ]
    plot_radial_metric_bars(ax_r, sectors, rate_labels, rate_colors, inner_r=0.34, outer_r=0.88)
    ax_r.set_title("(a) Token merging rate across 5 metrics", fontweight="bold", pad=22)
    swatches = [mpl.patches.Patch(facecolor=c, edgecolor="#334155", linewidth=0.5, label=l) for c, l in zip(rate_colors, rate_labels)]
    ax_r.legend(handles=swatches, loc="lower center", bbox_to_anchor=(0.5, 1.04), ncol=6, frameon=False, fontsize=6.2, handlelength=1.1, columnspacing=0.65, handletextpad=0.3)

    # (b) SADL Fig. 3: Minimal 3D shared PCA representation geometry
    ax_3d = fig.add_subplot(gs[0, 1], projection="3d")
    rng = np.random.default_rng(23)
    cls_specs = [
        ("Dog",       MORANDI_PALETTES["rose_sage"][3], [ 1.1,  0.4,  0.6]),
        ("Cat",       MORANDI_PALETTES["rose_sage"][0], [ 0.7, -0.8,  0.3]),
        ("Zebra",     MORANDI_PALETTES["rose_sage"][2], [-0.9,  0.8,  0.5]),
        ("Airliner",  MORANDI_PALETTES["rose_sage"][1], [-0.8, -0.6, -0.8]),
        ("Submarine", MORANDI_PALETTES["rose_sage"][4], [ 0.2,  0.9, -0.7]),
        ("Daisy",     MORANDI_PALETTES["rose_sage"][5], [ 0.4, -0.2, -0.1]),
    ]
    clusters = [{"name": n, "color": col, "points": rng.normal(loc=mu, scale=0.36, size=(28, 3))} for n, col, mu in cls_specs]
    plot_pca3d_clean(ax_3d, clusters, xlabel="PC1", ylabel="PC2", zlabel="PC3")
    ax_3d.set_title("(b) 3D representation geometry", fontweight="bold", pad=8)
    ax_3d.legend(loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=3, frameon=False, fontsize=6.3, handletextpad=0.2, columnspacing=0.8, markerscale=1.15)

    # (c) ACTUS Fig. 6b: Broken-axis median and illustrative intervals
    dw_rows = [
        {"label": "base 10° · run 1", "ours": 4.2, "lo": 2.9, "hi": 5.8, "true_shift": 3.5, "frozen": 36.2},
        {"label": "base 10° · run 2", "ours": 5.6, "lo": 4.1, "hi": 7.6, "true_shift": 4.8, "frozen": 36.8},
        {"label": "base 10° · run 3", "ours": 2.9, "lo": 2.0, "hi": 4.3, "true_shift": 2.4, "frozen": 35.9},
        {"label": "s 0.88, rot 10°",  "ours": 3.6, "lo": 2.3, "hi": 5.2, "true_shift": 3.1, "frozen": 14.5},
        {"label": "gy 0.81, gx 1.11", "ours": 2.1, "lo": 1.5, "hi": 2.9, "true_shift": 1.8, "frozen": 13.0},
        {"label": "rot −7.2°, s 0.88","ours": 2.4, "lo": 1.7, "hi": 3.4, "true_shift": 2.0, "frozen": 12.6},
    ]
    ax_dw1, ax_dw2 = plot_dot_whisker_broken(fig, gs[0, 2], dw_rows, xlim_left=(0.0, 15.8), xlim_right=(33.5, 41.2), noise_floor=(0.0, 1.8), xlabel="Median paired reach error (mm)")
    dw_leg = [
        mpl.lines.Line2D([], [], color="#94A3B8", marker="o", ls="none", ms=4.2, label="frozen"),
        mpl.lines.Line2D([], [], color="#1B4F72", marker="o", ls="none", ms=4.2, label="Ours (range)"),
        mpl.lines.Line2D([], [], color="#1B4F72", marker="D", mfc="white", ls="none", ms=4.0, label="true shift"),
    ]
    fig.legend(handles=dw_leg, loc="lower center", bbox_to_anchor=(0.825, 0.805), ncol=3, frameon=False, fontsize=6.2, columnspacing=0.9, handletextpad=0.25)
    fig.text(0.825, 0.895, "(c) Real-arm reach error (broken axis)", ha="center", va="bottom", fontsize=8.4, fontweight="bold", color="#1F2937")
    _ = ax_dw1, ax_dw2

    fig.text(
        0.5, 0.012,
        "Synthetic illustrations. Whiskers show supplied example intervals. Percent changes use the frozen reference.",
        ha="center", va="bottom", fontsize=6.4, color="#64748B", style="italic",
    )
    if save_stem is not None:
        save_figure(fig, save_stem)
    return fig


# =============================================================================
# v5 Theory, Streaming Alarm & Consensus Contours (ACTUS / Consensus Entropy)
# =============================================================================

def draw_subspace_projection_diagram(ax: plt.Axes) -> None:
    """ACTUS Fig. 2(a)-style 3D linear-algebra projection schematic with framed equations."""
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 7.2)
    ax.set_aspect("equal")
    ax.axis("off")

    # Framed formula badges at top
    ax.add_patch(mpl.patches.FancyBboxPatch((0.35, 5.55), 3.35, 1.30, boxstyle="round,pad=0,rounding_size=0.14", facecolor="#F4F6F9", edgecolor="#64748B", lw=0.8))
    ax.text(2.02, 6.20, r"$E = \|r_t\|_{\Sigma^{-1}}^2$", ha="center", va="center", fontsize=8.4, color="#1F2937")
    ax.text(6.65, 6.32, r"length: $\propto \|\delta\|^2$", ha="center", va="center", fontsize=7.6, color="#475569")

    ax.add_patch(mpl.patches.FancyBboxPatch((0.35, 4.15), 3.70, 1.05, boxstyle="round,pad=0,rounding_size=0.14", facecolor="#EBF3FC", edgecolor="#1B4F72", lw=0.85))
    ax.text(2.20, 4.68, r"$s_t = J_t^\top \Sigma^{-1} r_t$", ha="center", va="center", fontsize=8.6, color="#1B4F72")
    ax.text(7.05, 4.68, r"projection: $\propto \delta$", ha="center", va="center", fontsize=7.6, color="#1B4F72")

    # Translucent blue parallelogram representing span(J_t)
    plane = np.array([[0.9, 0.9], [6.6, 0.9], [9.2, 2.9], [3.5, 2.9]])
    ax.add_patch(mpl.patches.Polygon(plane, closed=True, facecolor="#DCEEFF", edgecolor="#1B4F72", lw=0.9, alpha=0.65, zorder=1))
    # Subtle grid line inside plane
    ax.plot([2.2, 7.9], [1.9, 1.9], color="#7FB3D5", lw=0.55, ls=":", zorder=1.2)
    ax.plot([3.75, 6.35], [0.9, 2.9], color="#7FB3D5", lw=0.55, ls=":", zorder=1.2)
    ax.text(8.75, 0.56, r"$\mathrm{span}(J_t)$", ha="right", va="center", fontsize=7.8, color="#1B4F72")

    # Origin inside plane
    ox, oy = 3.25, 1.25
    # Basis vectors J_t G_1, J_t G_2
    ax.annotate("", xy=(4.7, 1.25), xytext=(ox, oy), arrowprops=dict(arrowstyle="-|>", color="#1B4F72", lw=1.0, mutation_scale=7.5))
    ax.text(4.32, 1.09, r"$J_t G_1$", fontsize=6.7, color="#1B4F72", ha="center", va="center")
    ax.annotate("", xy=(4.1, 2.08), xytext=(ox, oy), arrowprops=dict(arrowstyle="-|>", color="#1B4F72", lw=1.0, mutation_scale=7.5))
    ax.text(3.26, 2.04, r"$J_t G_2$", fontsize=6.7, color="#1B4F72", ha="right", va="center")

    # In-plane shift vector J_t delta (crimson)
    sx, sy = 6.95, 2.25
    ax.annotate("", xy=(sx, sy), xytext=(ox, oy), arrowprops=dict(arrowstyle="-|>", color="#C0392B", lw=1.55, mutation_scale=9.0), zorder=4)
    ax.text(5.78, 1.56, r"$J_t \delta$", fontsize=8.8, fontweight="bold", color="#C0392B", ha="center")

    # Orthogonal model error epsilon_t rising vertically from tip of J_t delta
    rx, ry = sx, 4.02
    ax.annotate("", xy=(rx, ry), xytext=(sx, sy), arrowprops=dict(arrowstyle="-|>", color="#475569", lw=1.15, ls="--", mutation_scale=7.5), zorder=4)
    ax.text(6.62, 3.16, r"$\varepsilon_t$", fontsize=8.4, color="#334155", ha="right")
    # Crisp right-angle symbol
    ax.plot([sx - 0.28, sx - 0.28, sx], [sy, sy + 0.28, sy + 0.28], color="#475569", lw=0.7, zorder=3)

    # Resultant residual r_t (dark navy)
    ax.annotate("", xy=(rx, ry), xytext=(ox, oy), arrowprops=dict(arrowstyle="-|>", color="#1F2937", lw=1.4, mutation_scale=8.5), zorder=5)
    ax.text(4.82, 3.00, r"$r_t$", fontsize=8.6, fontweight="bold", color="#1F2937", ha="center")


def plot_streaming_alarm(
    fig: plt.Figure,
    gs_slot: Any,
    t: np.ndarray,
    stat: np.ndarray,
    threshold: float,
    shift_t: float,
    alarm_t: float,
    est: np.ndarray,
    est_std: np.ndarray,
    true_val: float,
) -> Tuple[plt.Axes, plt.Axes]:
    """ACTUS Fig. 1(c)-style dual-stacked streaming alarm + Cramér–Rao confidence band."""
    sub = gs_slot.subgridspec(2, 1, height_ratios=[1.05, 1.0], hspace=0.14)
    ax1 = fig.add_subplot(sub[0, 0])
    ax2 = fig.add_subplot(sub[1, 0], sharex=ax1)

    for ax in (ax1, ax2):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(True, color="#E5E9F0", lw=0.5)
        ax.set_axisbelow(True)
        ax.axvline(shift_t, color="#C0392B", lw=0.9, ls=":", zorder=2)

    # Top: test statistic Lambda_t
    ax1.axhline(threshold, color="#475569", lw=0.8, ls="--", zorder=2)
    ax1.plot(t, stat, color="#1B4F72", lw=1.25, zorder=3)
    ai = int(np.argmin(np.abs(t - alarm_t)))
    ax1.scatter([t[ai]], [stat[ai]], s=34, facecolor="white", edgecolor="#C0392B", linewidth=1.25, zorder=5)
    ax1.text(t[ai] + 3.0, stat[ai] + 3.5, "alarm", fontsize=6.8, color="#C0392B", fontweight="bold")
    ax1.text(t[-1] - 2, threshold + 1.8, r"$h$", fontsize=7.0, color="#475569", ha="right")
    ax1.set_ylabel(r"$\Lambda_t$", fontsize=8.4)
    ax1.tick_params(axis="x", labelbottom=False)
    ax1.set_ylim(-2, max(float(np.max(stat)) * 1.18, threshold * 1.6))

    # Bottom: estimated parameter with ±2 sigma CR band
    ax2.axhline(true_val, color="#1F2937", lw=0.75, ls="--", zorder=2)
    ax2.fill_between(t, est - 2 * est_std, est + 2 * est_std, color="#93C5FD", alpha=0.45, linewidth=0, zorder=2)
    ax2.plot(t, est, color="#1B4F72", lw=1.2, zorder=3)
    ax2.text(shift_t - 2.0, true_val * 0.55, "shift", rotation=90, ha="right", va="center", fontsize=6.4, color="#C0392B")
    ax2.text(shift_t + 10.5, true_val + 16.5, r"$\hat{\theta}_{\mathrm{rot}} \pm 2\sigma_{\mathrm{CR}}$", fontsize=6.5, color="#1B4F72", path_effects=_text_halo(2.0, "white"))
    ax2.text(t[-1] - 2, true_val - 12.0, rf"true ${true_val:.0f}^\circ$", fontsize=6.6, color="#1F2937", ha="right")
    ax2.set_ylabel(r"$\hat{\theta}_{\mathrm{rot}}\ (^\circ)$", fontsize=8.2)
    ax2.set_xlabel("Step")
    ax2.set_ylim(-5, true_val * 2.15)
    return ax1, ax2


def plot_entropy_contours(
    ax: plt.Axes,
    clusters: Sequence[Dict[str, Any]],
    gt_pt: Tuple[float, float],
    title: str,
    arrows: bool = False,
) -> None:
    """Consensus Entropy-style 2D output-space concentric Gaussian contours."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, color="#E5E9F0", lw=0.45)
    ax.set_axisbelow(True)

    gx = np.linspace(-0.6, 1.6, 90)
    gy = np.linspace(-0.6, 1.6, 90)
    XX, YY = np.meshgrid(gx, gy)
    for cl in clusters:
        mx, my = cl["mean"]
        sx, sy = cl["std"]
        Z = np.exp(-0.5 * (((XX - mx) / sx) ** 2 + ((YY - my) / sy) ** 2))
        col = cl["color"]
        ax.contour(XX, YY, Z, levels=[0.18, 0.42, 0.68, 0.88], colors=[col], linewidths=0.75, alpha=0.82, zorder=2)
        ax.scatter([mx], [my], s=18, color=col, edgecolor="white", linewidth=0.5, zorder=4)
        if arrows:
            ax.annotate("", xy=(mx, my), xytext=gt_pt, arrowprops=dict(arrowstyle="-|>", color=col, lw=0.85, mutation_scale=7.0, shrinkA=4, shrinkB=4), zorder=3)

    ax.scatter([gt_pt[0]], [gt_pt[1]], s=54, marker="*", color="#2E9B5B", edgecolor="white", linewidth=0.5, zorder=5, label="GT")
    ax.set_xlim(-0.55, 1.55)
    ax.set_ylim(-0.55, 1.55)
    ax.set_xticks([-0.5, 0.0, 0.5, 1.0, 1.5])
    ax.set_yticks([-0.5, 0.0, 0.5, 1.0, 1.5])
    ax.set_aspect("equal")
    ax.set_title(title, fontsize=7.6, fontweight="bold", pad=4)


def plot_exp_theory_geometry_demo(save_stem: Optional[Path] = None) -> plt.Figure:
    """Flagship 2x2 serif/STIX theory-meets-empirical suite modeled on ACTUS Fig. 2."""
    apply_paper_serif_style(base_font_size=7.9)
    fig = plt.figure(figsize=(7.65, 5.0))
    gs = fig.add_gridspec(2, 2, hspace=0.38, wspace=0.28, left=0.085, right=0.97, top=0.91, bottom=0.105)

    # (a) 3D Subspace Projection Schematic
    ax_a = fig.add_subplot(gs[0, 0])
    draw_subspace_projection_diagram(ax_a)
    ax_a.text(0.0, 1.03, "(a)", transform=ax_a.transAxes, fontsize=9.0, fontweight="bold", color="#1F2937")

    # (b) Rotation sensitivity: E ~ delta^2 vs s_t ~ |delta|
    ax_b = fig.add_subplot(gs[0, 1])
    ax_b.spines["top"].set_visible(False)
    ax_b.spines["right"].set_visible(False)
    ax_b.grid(True, color="#E5E9F0", lw=0.5)
    rng = np.random.default_rng(31)
    ang = np.linspace(-15, 15, 15)
    e_emp = 0.0041 * ang ** 2 + rng.normal(0, 0.025, len(ang))
    s_emp = 0.068 * np.abs(ang) + rng.normal(0, 0.028, len(ang))
    ang_f = np.linspace(-15, 15, 120)
    ax_b.plot(ang_f, 0.0041 * ang_f ** 2, color="#64748B", lw=0.9, ls="--", label=r"$\propto \delta^2$")
    ax_b.plot(ang_f, 0.068 * np.abs(ang_f), color="#1B4F72", lw=1.0, ls="--", label=r"$\propto |\delta|$")
    ax_b.plot(ang, e_emp, "o-", color="#64748B", ms=3.2, lw=1.0, mfc="#64748B", label=r"$E$")
    ax_b.plot(ang, s_emp, "o-", color="#1B4F72", ms=3.2, lw=1.0, mfc="#1B4F72", label=r"$s_t$")
    ax_b.axhline(0, color="#94A3B8", lw=0.6)
    ax_b.set_xticks([-15, -5, 0, 5, 15])
    ax_b.set_xlabel(r"Rotation ($^\circ$)")
    ax_b.set_ylabel("Relative change")
    ax_b.legend(loc="upper center", ncol=2, frameon=False, fontsize=6.6, columnspacing=1.0, handletextpad=0.35)
    ax_b.text(-0.15, 1.03, "(b)", transform=ax_b.transAxes, fontsize=9.0, fontweight="bold", color="#1F2937")

    # (c) Theory Law (Prop. 2) vs Empirical AUROC scatter
    ax_c = fig.add_subplot(gs[1, 0])
    ax_c.spines["top"].set_visible(False)
    ax_c.spines["right"].set_visible(False)
    ax_c.grid(True, color="#E5E9F0", lw=0.5)
    lam = np.logspace(-1, 0.9, 120)
    theory = 0.5 + 0.495 * (1.0 - np.exp(-1.55 * lam ** 1.35))
    ax_c.plot(lam, theory, color="#1F2937", lw=1.05, label="Prop. 2", zorder=3)
    s_l = np.logspace(-0.9, 0.8, 36)
    s_a = np.clip(0.5 + 0.495 * (1.0 - np.exp(-1.55 * s_l ** 1.35)) + rng.normal(0, 0.022, 36), 0.48, 1.0)
    e_l = np.logspace(-0.7, 0.85, 36)
    e_a = np.clip(0.5 + 0.47 * (1.0 - np.exp(-0.55 * e_l ** 1.6)) + rng.normal(0, 0.035, 36), 0.47, 1.0)
    le_l = np.logspace(-0.6, 0.85, 28)
    le_a = np.clip(0.5 + 0.45 * (1.0 - np.exp(-0.32 * le_l ** 1.5)) + rng.normal(0, 0.032, 28), 0.46, 0.99)
    ax_c.scatter(s_l, s_a, s=11, color="#1B4F72", alpha=0.82, edgecolor="none", label=r"$s_t$", zorder=4)
    ax_c.scatter(e_l, e_a, s=11, color="#64748B", alpha=0.72, edgecolor="none", label=r"$E$", zorder=2)
    ax_c.scatter(le_l, le_a, s=10, marker="s", color="#94A3B8", alpha=0.68, edgecolor="none", label=r"$\log E$", zorder=2)
    ax_c.set_xscale("log")
    ax_c.set_xticks([0.2, 0.5, 1, 2, 5])
    ax_c.set_xticklabels(["0.2", "0.5", "1", "2", "5"])
    ax_c.xaxis.set_minor_locator(mpl.ticker.NullLocator())
    ax_c.set_ylim(0.45, 1.04)
    ax_c.set_xlabel(r"Shift size $\|\delta\|_F$")
    ax_c.set_ylabel("AUROC")
    ax_c.legend(loc="lower right", frameon=False, fontsize=6.6, handletextpad=0.3)
    ax_c.text(-0.15, 1.03, "(c)", transform=ax_c.transAxes, fontsize=9.0, fontweight="bold", color="#1F2937")

    # (d) Failure-mode diagnostic: shaded rose 'E falls' region
    ax_d = fig.add_subplot(gs[1, 1])
    ax_d.spines["top"].set_visible(False)
    ax_d.spines["right"].set_visible(False)
    ax_d.grid(True, color="#E5E9F0", lw=0.5)
    g = np.linspace(0.79, 1.15, 18)
    e_g = np.where(g < 1.0, -0.35 + 1.35 * ((g - 0.94) / 0.16) ** 2, 0.0 + 36.0 * (g - 1.0) ** 2)
    e_g = np.clip(e_g + rng.normal(0, 0.025, len(g)), -0.42, 1.08)
    s_g = 0.02 + 5.6 * np.abs(g - 1.0) + rng.normal(0, 0.025, len(g))
    ax_d.axhspan(-0.55, 0.0, xmin=0.0, xmax=0.58, facecolor="#FADBD8", alpha=0.52, zorder=0)
    ax_d.axhline(0, color="#94A3B8", lw=0.6)
    ax_d.plot(g, e_g, "o-", color="#64748B", ms=3.0, lw=1.0)
    ax_d.plot(g, s_g, "o-", color="#1B4F72", ms=3.0, lw=1.0)
    ax_d.text(0.842, -0.34, "E falls", ha="center", va="center", fontsize=7.6, fontweight="bold", color="#B03A2E")
    ax_d.set_xlim(0.77, 1.17)
    ax_d.set_ylim(-0.55, max(e_g.max(), s_g.max()) + 0.08)
    ax_d.set_xticks([0.8, 0.9, 1.0, 1.1])
    ax_d.set_xlabel(r"Isotropic gain $g$")
    ax_d.set_ylabel("Relative change")
    ax_d.text(-0.15, 1.03, "(d)", transform=ax_d.transAxes, fontsize=9.0, fontweight="bold", color="#1F2937")

    fig.text(
        0.5, 0.012,
        "Illustrative synthetic curves and geometry modeled on ACTUS Fig. 2.",
        ha="center", va="bottom", fontsize=6.4, color="#64748B", style="italic",
    )
    if save_stem is not None:
        save_figure(fig, save_stem)
    return fig


def plot_exp_streaming_diagnostics_demo(save_stem: Optional[Path] = None) -> plt.Figure:
    """Flagship 3-panel diagnostic suite: Streaming Alarm + Entropy Contours + Online Validation."""
    apply_paper_serif_style(base_font_size=7.9)
    fig = plt.figure(figsize=(10.6, 3.45))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.12, 1.24, 1.04], wspace=0.28, left=0.055, right=0.985, top=0.83, bottom=0.20)
    rng = np.random.default_rng(42)

    # (a) Dual-stack streaming alarm + CR band
    t = np.linspace(0, 140, 140)
    stat = np.where(t < 12, 1.0 + np.abs(rng.normal(0, 1.2, 140)), 2.5 + 32.0 * np.exp(-((t - 18) / 3.8) ** 2) + np.abs(rng.normal(0, 1.5, 140)))
    est = np.where(t < 18, 0.0, 29.8 + rng.normal(0, 1.6, 140) * np.exp(-(t - 18) / 60.0))
    est_std = np.where(t < 18, 0.0, 7.5 * np.exp(-(t - 18) / 30.0) + 2.2)
    plot_streaming_alarm(fig, gs[0, 0], t, stat, threshold=14.0, shift_t=12.0, alarm_t=17.0, est=est, est_std=est_std, true_val=30.0)
    fig.text(0.185, 0.885, "(a) Streaming alarm & CR band", ha="center", va="bottom", fontsize=8.4, fontweight="bold", color="#1F2937")

    # (b) Dual Consensus Entropy 2D contours
    sub_b = gs[0, 1].subgridspec(1, 2, wspace=0.26)
    ax_b1 = fig.add_subplot(sub_b[0, 0])
    plot_entropy_contours(
        ax_b1,
        clusters=[
            {"mean": (0.48, 0.52), "std": (0.16, 0.14), "color": "#2B6CB0"},
            {"mean": (0.58, 0.44), "std": (0.18, 0.15), "color": "#D97706"},
            {"mean": (0.44, 0.40), "std": (0.14, 0.16), "color": "#6B46C1"},
        ],
        gt_pt=(0.50, 0.46), title="Low Entropy (Converge)",
    )
    ax_b1.set_xlabel("Dim 1", fontsize=7.0, labelpad=1)
    ax_b1.set_ylabel("Dim 2", fontsize=7.0, labelpad=1)
    ax_b2 = fig.add_subplot(sub_b[0, 1])
    plot_entropy_contours(
        ax_b2,
        clusters=[
            {"mean": (0.10, 1.05), "std": (0.28, 0.24), "color": "#2B6CB0"},
            {"mean": (1.12, 0.92), "std": (0.30, 0.22), "color": "#C44E52"},
            {"mean": (0.85, -0.08), "std": (0.26, 0.28), "color": "#D97706"},
        ],
        gt_pt=(0.45, 0.45), title="High Entropy (Diverge)", arrows=True,
    )
    ax_b2.set_xlabel("Dim 1", fontsize=7.0, labelpad=1)
    fig.text(0.51, 0.885, "(b) Consensus entropy output space", ha="center", va="bottom", fontsize=8.4, fontweight="bold", color="#1F2937")

    # (c) Paired Online Validation Curves + bottom metric delta readout (SADL Fig. 3 style)
    ax_c = fig.add_subplot(gs[0, 2])
    ax_c.spines["top"].set_visible(False)
    ax_c.spines["right"].set_visible(False)
    ax_c.grid(True, color="#E5E9F0", lw=0.5)
    ep = np.arange(1, 101)
    base_m = 22.8 * (1.0 - np.exp(-ep / 30.0)) + rng.normal(0, 0.22, 100)
    ours_m = 23.6 * (1.0 - np.exp(-ep / 25.0)) + rng.normal(0, 0.20, 100)
    ax_c.fill_between(ep, base_m - 0.65, base_m + 0.65, color="#4A90C2", alpha=0.14, lw=0)
    ax_c.fill_between(ep, ours_m - 0.55, ours_m + 0.55, color="#CF4B65", alpha=0.14, lw=0)
    ax_c.plot(ep, base_m, color="#4A90C2", lw=1.1, label="Baseline")
    ax_c.plot(ep, ours_m, color="#CF4B65", lw=1.15, label="Ours + Reg.")
    ax_c.axhline(1.2, color="#475569", lw=0.75, ls="--", label="Collapse ref.")
    ax_c.set_xlim(1, 100)
    ax_c.set_ylim(0, 26.5)
    ax_c.set_xticks([1, 25, 50, 75, 100])
    ax_c.set_xlabel("Training epoch")
    ax_c.set_ylabel("Online-probe top-1 (%)")
    ax_c.legend(loc="lower right", bbox_to_anchor=(1.0, 0.08), frameon=False, fontsize=6.4)
    ax_c.set_title("(c) Validation during training", fontweight="bold", pad=11)
    readouts = [
        f"Ep. {epoch}: {b:.2f}% → {o:.2f}% ({o-b:+.2f} pp)"
        for epoch, b, o in zip(ep, base_m, ours_m) if epoch in (20, 100)
    ]
    fig.text(0.84, 0.068, "   |   ".join(readouts), ha="center", va="center", fontsize=6.4, fontweight="bold", color="#1F2937")

    fig.text(
        0.5, 0.012,
        "Synthetic diagnostics. Panel (c) uses illustrative fixed-width bands.",
        ha="center", va="bottom", fontsize=6.4, color="#64748B", style="italic",
    )
    if save_stem is not None:
        save_figure(fig, save_stem)
    return fig


def _draw_corner_axes(
    ax: plt.Axes,
    xlabel: str,
    ylabel: str,
    color: str = "#334155",
    origin: Tuple[float, float] = (0.035, 0.045),
    dx: float = 0.145,
    dy: float = 0.19,
) -> None:
    """Draw Nature/NeurIPS-style miniature L-shaped arrow axes in the lower-left corner."""
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_edgecolor("#CBD5E1")
        sp.set_linewidth(0.55)

    x0, y0 = origin
    arrow_kw = dict(
        arrowstyle="-|>,head_length=0.28,head_width=0.16",
        color=color,
        lw=0.85,
        mutation_scale=9.0,
        clip_on=False,
        zorder=7,
    )
    ax.add_patch(FancyArrowPatch((x0, y0), (x0 + dx, y0), transform=ax.transAxes, **arrow_kw))
    ax.add_patch(FancyArrowPatch((x0, y0), (x0, y0 + dy), transform=ax.transAxes, **arrow_kw))

    tx = ax.text(
        x0 + dx + 0.015, y0, xlabel, transform=ax.transAxes,
        ha="left", va="center", fontsize=mpl.rcParams["font.size"] - 1.3,
        color=color, zorder=7,
    )
    ty = ax.text(
        x0, y0 + dy + 0.022, ylabel, transform=ax.transAxes,
        ha="left", va="bottom", fontsize=mpl.rcParams["font.size"] - 1.3,
        color=color, zorder=7,
    )
    tx.set_path_effects(_text_halo(1.8, "white"))
    ty.set_path_effects(_text_halo(1.8, "white"))


def _place_metric_badge(ax: plt.Axes, text: str, loc: str = "upper right") -> None:
    """Draw a compact hairline-bordered metric summary badge clear of corner L-axes."""
    if loc == "lower right":
        x, y, ha, va = 0.965, 0.045, "right", "bottom"
    elif loc == "upper left":
        x, y, ha, va = 0.035, 0.955, "left", "top"
    else:
        x, y, ha, va = 0.965, 0.955, "right", "top"
    ax.text(
        x, y, text, transform=ax.transAxes, ha=ha, va=va,
        fontsize=mpl.rcParams["font.size"] - 1.45, color="#1F2937",
        bbox=dict(
            boxstyle="round,pad=0.28,rounding_size=0.14",
            facecolor="white", edgecolor="#CBD5E1", linewidth=0.6, alpha=0.94,
        ),
        zorder=6,
    )


# Morandi / pastel editorial palettes inspired by PCA biplots & PMST figures (v7)
MORANDI_PALETTES: Dict[str, List[str]] = {
    "rose_sage": ["#C96868", "#7D9372", "#D4BE7A", "#7D9EB2", "#9E89B4", "#B39883"],
    "sage_mist": ["#7F9882", "#C8B37C", "#94A5B8", "#D18670", "#9F93B0", "#A9A8A2"],
    "pastel_editorial": ["#7FA8D2", "#D9939B", "#8BBF9F", "#DEC07C", "#B094C9", "#B8A394"],
}


def get_density_wash_cmap(tint: str = "rose") -> LinearSegmentedColormap:
    """Soft radial KDE density wash colormap (rose / sage / ochre / slate)."""
    stops = {
        "rose":  ["#FFFFFF", "#F9E9EB", "#ECC4C9", "#D5949A"],
        "sage":  ["#FFFFFF", "#ECF3EC", "#C8DBC9", "#8EA991"],
        "ochre": ["#FFFFFF", "#FBF6E8", "#EFE0B8", "#D1B67B"],
        "slate": ["#FFFFFF", "#EFF4F8", "#D2E0EA", "#96B0C2"],
    }
    colors = stops.get(tint, stops["rose"])
    return LinearSegmentedColormap.from_list(f"kaiming_wash_{tint}", colors)


def plot_embedding_projection(
    ax: plt.Axes,
    clusters: Sequence[Dict[str, Any]],
    xlabel: str = "t-SNE 1",
    ylabel: str = "t-SNE 2",
    show_contours: bool = True,
    contour_levels: Tuple[float, ...] = (0.28, 0.62),
    show_centroids: bool = False,
    direct_labels: bool = False,
    metric_badge: Optional[str] = None,
    badge_loc: str = "upper right",
    corner_axes: bool = True,
    density_wash: Optional[str] = None,
    bg_tint: Optional[str] = None,
    xlim: Optional[Tuple[float, float]] = None,
    ylim: Optional[Tuple[float, float]] = None,
    bins: int = 44,
    smooth_sigma: float = 1.9,
) -> None:
    """Publication-grade 2D t-SNE / UMAP cluster scatter with pure-NumPy KDE contours."""
    ax.set_facecolor(bg_tint or "white")
    all_pts = np.vstack([np.asarray(c["points"], dtype=float) for c in clusters])
    if xlim is None:
        span_x = float(np.max(all_pts[:, 0]) - np.min(all_pts[:, 0]) + 1e-6)
        xlim = (float(np.min(all_pts[:, 0]) - 0.14 * span_x), float(np.max(all_pts[:, 0]) + 0.14 * span_x))
    if ylim is None:
        span_y = float(np.max(all_pts[:, 1]) - np.min(all_pts[:, 1]) + 1e-6)
        ylim = (float(np.min(all_pts[:, 1]) - 0.18 * span_y), float(np.max(all_pts[:, 1]) + 0.15 * span_y))

    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)

    # Optional misty global radial KDE wash (Morandi biplot style)
    if density_wash is not None:
        H_g, xe_g, ye_g = np.histogram2d(all_pts[:, 0], all_pts[:, 1], bins=56, range=[xlim, ylim])
        Hs_g = _gaussian_smooth_2d(H_g.T, sigma=3.0)
        gmax = float(Hs_g.max())
        if gmax > 0:
            Hs_g = Hs_g / gmax
            xc_g = 0.5 * (xe_g[:-1] + xe_g[1:])
            yc_g = 0.5 * (ye_g[:-1] + ye_g[1:])
            ax.contourf(
                xc_g, yc_g, Hs_g, levels=np.linspace(0.05, 1.0, 16),
                cmap=get_density_wash_cmap(density_wash), alpha=0.58, zorder=0,
            )
            ax.contour(
                xc_g, yc_g, Hs_g, levels=np.linspace(0.14, 0.88, 7),
                colors=["#94A3B8"], linewidths=0.38, alpha=0.34, zorder=1,
            )

    # Optional per-cluster translucent density envelopes (drawn behind points)
    if show_contours:
        for c in clusters:
            if not c.get("draw_contour", True):
                continue
            pts = np.asarray(c["points"], dtype=float)
            if len(pts) < 12:
                continue
            H, xe, ye = np.histogram2d(pts[:, 0], pts[:, 1], bins=bins, range=[xlim, ylim])
            Hs = _gaussian_smooth_2d(H.T, sigma=smooth_sigma)
            hmax = float(Hs.max())
            if hmax <= 0:
                continue
            xc = 0.5 * (xe[:-1] + xe[1:])
            yc = 0.5 * (ye[:-1] + ye[1:])
            lvls = [lv * hmax for lv in sorted(contour_levels)]
            col = c["color"]
            ax.contourf(xc, yc, Hs, levels=[lvls[0], hmax * 1.05], colors=[col], alpha=0.10, zorder=1)
            for idx, lv in enumerate(lvls):
                ls = "--" if idx == 0 and len(lvls) > 1 else "-"
                ax.contour(xc, yc, Hs, levels=[lv], colors=[col], linewidths=0.68, linestyles=ls, alpha=0.55, zorder=2)

    # Scatter points
    for c in clusters:
        pts = np.asarray(c["points"], dtype=float)
        col = c["color"]
        marker = c.get("marker", "o")
        size = c.get("size", 11.5)
        alpha = c.get("alpha", 0.78)
        hollow = c.get("hollow", False)
        if hollow:
            ax.scatter(
                pts[:, 0], pts[:, 1], s=size, marker=marker,
                facecolors="white", edgecolors=col, linewidths=0.82,
                alpha=alpha, label=c.get("name"), zorder=4,
            )
        else:
            ax.scatter(
                pts[:, 0], pts[:, 1], s=size, marker=marker,
                color=col, edgecolors="white", linewidths=0.25,
                alpha=alpha, label=c.get("name"), zorder=3,
            )

        if show_centroids and not hollow:
            cx, cy = float(np.median(pts[:, 0])), float(np.median(pts[:, 1]))
            ax.scatter(
                [cx], [cy], s=32, marker="D",
                facecolors=col, edgecolors="white", linewidths=0.9, zorder=5,
            )

        if direct_labels and c.get("name"):
            cx, cy = float(np.median(pts[:, 0])), float(np.median(pts[:, 1]))
            off = c.get("label_offset", (0.0, 0.0))
            tl = ax.text(
                cx + off[0], cy + off[1], c["name"],
                ha="center", va="center",
                fontsize=mpl.rcParams["font.size"] - 1.25,
                fontweight="bold", color=col, zorder=6,
            )
            tl.set_path_effects(_text_halo(2.1, "white"))

    if metric_badge:
        _place_metric_badge(ax, metric_badge, loc=badge_loc)

    if corner_axes:
        _draw_corner_axes(ax, xlabel, ylabel)
    else:
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)


def plot_umap_manifold(
    fig: plt.Figure,
    ax: plt.Axes,
    x: np.ndarray,
    y: np.ndarray,
    values: np.ndarray,
    cmap: Any = None,
    colorbar_label: str = r"Predictive entropy $H$",
    vmin: Optional[float] = None,
    vmax: Optional[float] = None,
    show_density: bool = True,
    trajectory_xy: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    trajectory_label: Optional[str] = None,
    trajectory_label_xy: Optional[Tuple[float, float]] = None,
    xlabel: str = "UMAP 1",
    ylabel: str = "UMAP 2",
    metric_badge: Optional[str] = None,
    badge_loc: str = "upper right",
    corner_axes: bool = True,
    xlim: Optional[Tuple[float, float]] = None,
    ylim: Optional[Tuple[float, float]] = None,
    point_size: float = 10.5,
    point_alpha: float = 0.84,
) -> mpl.collections.PathCollection:
    """Continuous UMAP latent manifold colored by scalar uncertainty/attribute with colorbar."""
    ax.set_facecolor("white")
    x_arr = np.asarray(x, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    v_arr = np.asarray(values, dtype=float)

    if xlim is None:
        sx = float(np.max(x_arr) - np.min(x_arr) + 1e-6)
        xlim = (float(np.min(x_arr) - 0.14 * sx), float(np.max(x_arr) + 0.14 * sx))
    if ylim is None:
        sy = float(np.max(y_arr) - np.min(y_arr) + 1e-6)
        ylim = (float(np.min(y_arr) - 0.19 * sy), float(np.max(y_arr) + 0.15 * sy))

    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)

    if cmap is None:
        cmap = LinearSegmentedColormap.from_list(
            "kaiming_manifold",
            ["#5B7B95", "#7D9B84", "#D9C37E", "#C96868"],
        )

    if show_density:
        H, xe, ye = np.histogram2d(x_arr, y_arr, bins=50, range=[xlim, ylim])
        Hs = _gaussian_smooth_2d(H.T, sigma=2.2)
        hmax = float(Hs.max())
        if hmax > 0:
            xc = 0.5 * (xe[:-1] + xe[1:])
            yc = 0.5 * (ye[:-1] + ye[1:])
            lvls = np.linspace(0.16 * hmax, 0.85 * hmax, 5)
            ax.contour(xc, yc, Hs, levels=lvls, colors=["#94A3B8"], linewidths=0.45, alpha=0.42, zorder=1)

    # Sort softly by value so high-entropy tips stay crisp
    order = np.argsort(v_arr)
    sc = ax.scatter(
        x_arr[order], y_arr[order], c=v_arr[order],
        cmap=cmap, vmin=vmin, vmax=vmax,
        s=point_size, alpha=point_alpha, edgecolors="white", linewidths=0.18, zorder=3,
    )

    if trajectory_xy is not None:
        tx, ty = np.asarray(trajectory_xy[0], dtype=float), np.asarray(trajectory_xy[1], dtype=float)
        ax.plot(tx, ty, color="#1F2937", lw=1.1, ls="--", alpha=0.88, zorder=4)
        ax.annotate(
            "", xy=(tx[-1], ty[-1]), xytext=(tx[-2], ty[-2]),
            arrowprops=dict(arrowstyle="-|>,head_length=0.38,head_width=0.22", color="#1F2937", lw=1.1),
            zorder=5,
        )
        if trajectory_label:
            lx, ly = trajectory_label_xy if trajectory_label_xy is not None else (float(tx[len(tx) // 2]), float(ty[len(ty) // 2]) + 0.55)
            tl = ax.text(
                lx, ly, trajectory_label, ha="center", va="center",
                fontsize=mpl.rcParams["font.size"] - 1.35, fontweight="bold",
                color="#1F2937", zorder=6,
            )
            tl.set_path_effects(_text_halo(2.2, "white"))

    if metric_badge:
        _place_metric_badge(ax, metric_badge, loc=badge_loc)

    if corner_axes:
        _draw_corner_axes(ax, xlabel, ylabel)
    else:
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)

    add_matched_colorbar(fig, ax, sc, label=colorbar_label, width="4.5%", pad=0.04)
    return sc


def plot_pca_biplot(
    fig: plt.Figure,
    ax: plt.Axes,
    clusters: Sequence[Dict[str, Any]],
    loadings: Sequence[Tuple[Any, ...]],
    pc_var: Optional[Tuple[float, float]] = None,
    density_tint: str = "rose",
    bg_tint: Optional[str] = None,
    xlim: Optional[Tuple[float, float]] = None,
    ylim: Optional[Tuple[float, float]] = None,
    point_size: float = 15.0,
    point_alpha: float = 0.88,
    show_right_panel: bool = True,
) -> None:
    """Morandi PCA biplot with misty KDE density wash, radiating loadings & side legend."""
    ax.set_facecolor(bg_tint or "white")
    all_pts = np.vstack([np.asarray(c["points"], dtype=float) for c in clusters])
    if xlim is None:
        sx = float(np.max(all_pts[:, 0]) - np.min(all_pts[:, 0]) + 1e-6)
        xlim = (float(np.min(all_pts[:, 0]) - 0.14 * sx), float(np.max(all_pts[:, 0]) + 0.14 * sx))
    if ylim is None:
        sy = float(np.max(all_pts[:, 1]) - np.min(all_pts[:, 1]) + 1e-6)
        ylim = (float(np.min(all_pts[:, 1]) - 0.14 * sy), float(np.max(all_pts[:, 1]) + 0.14 * sy))

    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)

    # Misty radial global KDE wash + fine topographic contour hairlines
    wash_cmap = get_density_wash_cmap(density_tint)
    H, xe, ye = np.histogram2d(all_pts[:, 0], all_pts[:, 1], bins=64, range=[xlim, ylim])
    Hs = _gaussian_smooth_2d(H.T, sigma=3.2)
    hmax = float(Hs.max())
    if hmax > 0:
        Hs_n = Hs / hmax
        xc = 0.5 * (xe[:-1] + xe[1:])
        yc = 0.5 * (ye[:-1] + ye[1:])
        ax.contourf(xc, yc, Hs_n, levels=np.linspace(0.0, 1.0, 19), cmap=wash_cmap, alpha=0.72, zorder=1)
        ax.contour(xc, yc, Hs_n, levels=np.linspace(0.08, 0.92, 9), colors=["#94A3B8"], linewidths=0.38, alpha=0.40, zorder=2)

    # Subtle gridlines & crisp zero crosshairs
    ax.grid(True, color="#CBD5E1", lw=0.45, ls="--", alpha=0.65, zorder=0)
    ax.axvline(0.0, color="#94A3B8", lw=0.65, ls="--", zorder=2)
    ax.axhline(0.0, color="#94A3B8", lw=0.65, ls="--", zorder=2)

    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_edgecolor("#334155")
        sp.set_linewidth(0.72)
    ax.tick_params(labelsize=mpl.rcParams["font.size"] - 1.2, colors="#334155", width=0.6, length=2.8)
    # Truncated scores cannot recover total variance in the original space.
    x_label, y_label = "PC1", "PC2"
    if pc_var is not None:
        variance = _vector(pc_var, "pc_var", 2)
        if np.any(variance < 0) or variance.sum() > 100.0 + 1e-8:
            raise ValueError("pc_var must be percentages with sum at most 100")
        x_label += f" ({variance[0]:.1f}%)"
        y_label += f" ({variance[1]:.1f}%)"
    ax.set_xlabel(x_label, fontweight="bold", labelpad=3)
    ax.set_ylabel(y_label, fontweight="bold", labelpad=3)

    # Scatter points per cluster
    for c in clusters:
        pts = np.asarray(c["points"], dtype=float)
        ax.scatter(
            pts[:, 0], pts[:, 1], s=point_size, color=c["color"],
            alpha=point_alpha, edgecolors="white", linewidths=0.25,
            label=c["name"], zorder=3,
        )

    # Radiating loading vectors from (0, 0)
    for item in loadings:
        if len(item) == 4:
            name, vx, vy, (ox, oy) = item
        else:
            name, vx, vy = item
            nrm = float(np.hypot(vx, vy)) + 1e-9
            ox, oy = 0.42 * (vx / nrm), 0.34 * (vy / nrm)
        ax.add_patch(FancyArrowPatch(
            (0.0, 0.0), (vx, vy),
            arrowstyle="-|>,head_length=0.30,head_width=0.16",
            color="#1F2937", lw=0.72, mutation_scale=8.5, zorder=5,
        ))
        ha = "left" if (vx + ox) > 0.25 else ("right" if (vx + ox) < -0.25 else "center")
        t = ax.text(
            vx + ox, vy + oy, name,
            ha=ha, va="center", fontsize=5.8, color="#1F2937", zorder=6,
        )
        t.set_path_effects(_text_halo(1.8, "white"))

    if show_right_panel:
        pos = ax.get_position()
        cax = fig.add_axes([pos.x1 + 0.015, pos.y0 + 0.50 * pos.height, 0.011, 0.43 * pos.height])
        sm = mpl.cm.ScalarMappable(cmap=wash_cmap, norm=mpl.colors.Normalize(vmin=0.0, vmax=1.0))
        sm.set_array([])
        cb = fig.colorbar(sm, cax=cax, ticks=[0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
        cb.outline.set_edgecolor("#CBD5E1")
        cb.outline.set_linewidth(0.5)
        cb.ax.tick_params(labelsize=5.4, length=1.8, width=0.5, pad=2, colors="#475569")
        cax.set_title("Density", fontsize=6.0, pad=5, color="#334155", fontweight="bold")

        handles = [
            mpl.lines.Line2D([], [], color=c["color"], marker="o", ls="none", ms=4.1, mec="white", mew=0.3, label=c["name"])
            for c in clusters
        ]
        fig.legend(
            handles=handles, loc="upper left",
            bbox_to_anchor=(pos.x1 + 0.008, pos.y0 + 0.41 * pos.height),
            frameon=False, fontsize=5.8, handletextpad=0.3, labelspacing=0.38,
        )


def plot_neural_geometry_3d(
    ax: plt.Axes,
    points: np.ndarray,
    colors: Any = None,
    values: Optional[np.ndarray] = None,
    cmap: Any = "plasma",
    vmin: Optional[float] = None,
    vmax: Optional[float] = None,
    floor_plane: bool = True,
    shadow: bool = True,
    connect_segments: Any = None,
    caption: Optional[str] = None,
    elev: float = 23.0,
    azim: float = -46.0,
    point_size: float = 9.0,
    point_alpha: float = 0.90,
) -> None:
    """Frameless floating 3D neural geometry manifold with soft floor & ground shadow."""
    pts = np.asarray(points, dtype=float)
    ax.set_facecolor("white")
    ax.set_axis_off()
    ax.view_init(elev=elev, azim=azim)

    xmin, ymin, zmin = pts.min(axis=0)
    xmax, ymax, zmax = pts.max(axis=0)
    cx, cy = 0.5 * (xmin + xmax), 0.5 * (ymin + ymax)
    span_xy = max(float(xmax - xmin), float(ymax - ymin), 1e-3)
    zspan = max(float(zmax - zmin), 1e-3)
    half = 0.62 * span_xy
    z_floor = float(zmin) - 0.34 * zspan

    if floor_plane:
        verts = [[
            (cx - half, cy - half, z_floor),
            (cx + half, cy - half, z_floor),
            (cx + half, cy + half, z_floor),
            (cx - half, cy + half, z_floor),
        ]]
        poly = Poly3DCollection(
            verts, facecolor="#F1F3F6", edgecolor="#E2E8F0",
            linewidth=0.45, alpha=0.88, zorder=0,
        )
        ax.add_collection3d(poly)

    if shadow:
        zs = np.full(len(pts), z_floor + 0.015 * zspan)
        ax.scatter(
            pts[:, 0], pts[:, 1], zs,
            s=point_size * 2.8, color="#64748B", alpha=0.045,
            edgecolors="none", depthshade=False, zorder=1,
        )
        ax.scatter(
            pts[:, 0], pts[:, 1], zs,
            s=point_size * 1.15, color="#475569", alpha=0.11,
            edgecolors="none", depthshade=False, zorder=1,
        )

    if connect_segments == "sequential":
        ax.plot(
            pts[:, 0], pts[:, 1], pts[:, 2],
            color="#94A3B8", lw=0.45, alpha=0.45, zorder=2,
        )
    elif connect_segments is not None:
        for p0, p1 in connect_segments:
            ax.plot(
                [p0[0], p1[0]], [p0[1], p1[1]], [p0[2], p1[2]],
                color="#94A3B8", lw=0.40, alpha=0.38, zorder=2,
            )

    if values is not None:
        ax.scatter(
            pts[:, 0], pts[:, 1], pts[:, 2],
            c=values, cmap=cmap, vmin=vmin, vmax=vmax,
            s=point_size, alpha=point_alpha, edgecolors="none",
            depthshade=False, zorder=4,
        )
    else:
        ax.scatter(
            pts[:, 0], pts[:, 1], pts[:, 2],
            c=colors, s=point_size, alpha=point_alpha,
            edgecolors="none", depthshade=False, zorder=4,
        )

    ax.set_xlim(cx - half * 1.04, cx + half * 1.04)
    ax.set_ylim(cy - half * 1.04, cy + half * 1.04)
    ax.set_zlim(z_floor - 0.04 * zspan, float(zmax) + 0.14 * zspan)

    if caption:
        spaced = " ".join(caption.upper())
        ax.text2D(
            0.5, 0.015, spaced, transform=ax.transAxes,
            ha="center", va="bottom", fontsize=5.8, color="#64748B", fontweight="bold",
        )


def plot_exp_tsne_umap_demo(save_stem: Optional[Path] = None) -> plt.Figure:
    """Flagship 2x2 serif/STIX t-SNE & UMAP embedding showcase (Morandi v7 palette)."""
    apply_paper_serif_style(base_font_size=7.9)
    fig = plt.figure(figsize=(7.6, 5.55))
    gs = fig.add_gridspec(
        2, 2, left=0.035, right=0.925, top=0.925, bottom=0.075, wspace=0.14, hspace=0.34,
    )
    rng = np.random.default_rng(2026)

    pal_rs = MORANDI_PALETTES["rose_sage"]
    classes = [
        ("Dog",       pal_rs[3]),
        ("Cat",       pal_rs[0]),
        ("Zebra",     pal_rs[1]),
        ("Airliner",  pal_rs[2]),
        ("Submarine", pal_rs[4]),
        ("Daisy",     pal_rs[5]),
    ]

    def _aniso_blob(center: Tuple[float, float], sx: float, sy: float, angle_deg: float, n: int) -> np.ndarray:
        th = np.deg2rad(angle_deg)
        rot = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
        raw = rng.normal(0.0, 1.0, (n, 2)) * np.array([sx, sy])
        return raw @ rot.T + np.array(center)

    # (a) t-SNE: Frozen Baseline (Entangled) with soft slate misty density wash
    ax_a = fig.add_subplot(gs[0, 0])
    ent_specs = [
        ((-1.2, 0.9), 2.1, 1.35, 22),
        ((0.4, 0.5), 1.95, 1.3, -18),
        ((1.3, -0.6), 2.0, 1.35, 30),
        ((-1.5, -1.0), 1.85, 1.25, -26),
        ((0.2, -1.2), 2.0, 1.4, 10),
        ((1.5, 1.1), 1.85, 1.35, -35),
    ]
    ent_clusters = [
        {"name": nm, "color": col, "points": _aniso_blob(ctr, sx, sy, ang, 72), "size": 11.0, "alpha": 0.78}
        for (nm, col), (ctr, sx, sy, ang) in zip(classes, ent_specs)
    ]
    plot_embedding_projection(
        ax_a, ent_clusters, xlabel="t-SNE 1", ylabel="t-SNE 2",
        show_contours=False, density_wash="slate",
        xlim=(-6.8, 6.8), ylim=(-5.8, 6.0),
    )
    ax_a.set_title("(a) t-SNE: Frozen Baseline (Entangled)", fontweight="bold", pad=7)

    # (b) t-SNE: Ours (Aligned) with silky rose radial wash + crisp Morandi islands
    ax_b = fig.add_subplot(gs[0, 1])
    sep_specs = [
        ((-3.6, 2.3), 0.78, 0.56, 18),
        ((0.1, 2.7), 0.72, 0.54, -22),
        ((3.7, 1.9), 0.76, 0.58, 28),
        ((-3.4, -2.0), 0.78, 0.55, -20),
        ((0.4, -2.3), 0.74, 0.56, 14),
        ((3.6, -1.9), 0.72, 0.58, -30),
    ]
    sep_clusters = [
        {"name": nm, "color": col, "points": _aniso_blob(ctr, sx, sy, ang, 72), "size": 11.0, "alpha": 0.86}
        for (nm, col), (ctr, sx, sy, ang) in zip(classes, sep_specs)
    ]
    plot_embedding_projection(
        ax_b, sep_clusters, xlabel="t-SNE 1", ylabel="t-SNE 2",
        show_contours=True, contour_levels=(0.35,), show_centroids=True,
        density_wash="rose",
        xlim=(-6.8, 6.8), ylim=(-5.8, 6.0),
    )
    ax_b.set_title("(b) t-SNE: Ours (Aligned)", fontweight="bold", pad=7)

    # Shared 6-class horizontal legend neatly centered between row 1 and row 2
    ax_c = fig.add_subplot(gs[1, 0])
    ax_d = fig.add_subplot(gs[1, 1])
    y_mid = 0.5 * (ax_a.get_position().y0 + ax_c.get_position().y1) + 0.017
    class_handles = [
        mpl.lines.Line2D([], [], color=col, marker="o", ls="none", ms=4.8, mec="white", mew=0.4, label=nm)
        for nm, col in classes
    ]
    fig.legend(
        handles=class_handles, loc="center", bbox_to_anchor=(0.48, y_mid),
        ncol=6, frameon=False, fontsize=7.0, columnspacing=1.25, handletextpad=0.35,
    )

    # (c) UMAP: Cross-Domain Alignment (Source vs. Target) — sage mist Morandi palette
    pal_sm = MORANDI_PALETTES["sage_mist"]
    dom_classes = [
        ("Dog",       pal_sm[2], (-2.0, 1.85),  (0.85, 0.54, 22)),
        ("Zebra",     pal_sm[0], (2.6, 1.95),   (0.82, 0.56, -16)),
        ("Airliner",  pal_sm[1], (-1.55, -1.35),(0.80, 0.52, -24)),
        ("Submarine", pal_sm[4], (2.7, -1.55),  (0.86, 0.54, 18)),
    ]
    dom_clusters: List[Dict[str, Any]] = []
    for nm, col, ctr, (sx, sy, ang) in dom_classes:
        src_pts = _aniso_blob(ctr, sx, sy, ang, 54)
        tgt_ctr = (ctr[0] + float(rng.uniform(-0.24, 0.24)), ctr[1] + float(rng.uniform(-0.20, 0.20)))
        tgt_pts = _aniso_blob(tgt_ctr, sx * 1.04, sy * 1.02, ang + 8.0, 34)
        dom_clusters.append({
            "name": nm, "color": col, "points": src_pts,
            "marker": "o", "hollow": False, "size": 12.0, "alpha": 0.86, "draw_contour": True,
        })
        dom_clusters.append({
            "name": f"{nm} (T)", "color": col, "points": tgt_pts,
            "marker": "^", "hollow": True, "size": 16.0, "alpha": 0.92, "draw_contour": False,
        })
    plot_embedding_projection(
        ax_c, dom_clusters, xlabel="UMAP 1", ylabel="UMAP 2",
        show_contours=True, contour_levels=(0.30,),
        density_wash="sage", bg_tint="#F5F8FB",
        xlim=(-6.4, 5.9), ylim=(-5.2, 5.4),
    )
    # Direct class labels positioned cleanly outside each cluster's KDE envelope
    dom_label_offsets = [(-0.05, 1.58), (0.05, 1.62), (0.20, -1.72), (0.05, -1.62)]
    for (nm, col, ctr, _), (ox, oy) in zip(dom_classes, dom_label_offsets):
        tl = ax_c.text(
            ctr[0] + ox, ctr[1] + oy, nm, ha="center", va="center",
            fontsize=6.5, fontweight="bold", color=col, zorder=6,
        )
        tl.set_path_effects(_text_halo(2.0, "white"))

    dom_handles = [
        mpl.lines.Line2D([], [], color="#334155", marker="o", ls="none", ms=4.2, label="Source"),
        mpl.lines.Line2D([], [], color="#334155", marker="^", mfc="white", mew=0.85, ls="none", ms=4.5, label="Target"),
    ]
    ax_c.legend(
        handles=dom_handles, loc="upper left", bbox_to_anchor=(0.015, 0.985),
        frameon=True, facecolor="white", edgecolor="#CBD5E1", framealpha=0.92,
        fontsize=6.25, handletextpad=0.35, borderpad=0.35,
    )
    ax_c.set_title("(c) UMAP: Cross-Domain Alignment (Source vs. Target)", fontweight="bold", pad=7)

    # (d) UMAP: Continuous Latent Manifold (curved S-ribbon colored by Morandi editorial ramp)
    n_m = 460
    t = rng.uniform(-1.0, 1.0, n_m)
    mx = 4.2 * t + rng.normal(0.0, 0.42, n_m)
    my = 2.1 * np.sin(1.45 * np.pi * t) * 0.82 + 0.55 * t + rng.normal(0.0, 0.46, n_m)
    entropy = np.clip(1.0 + 0.78 * t + 0.14 * np.cos(2.0 * np.pi * t) + rng.normal(0.0, 0.13, n_m), 0.0, 2.0)

    t_curve = np.linspace(-0.88, 0.88, 45)
    traj_x = 4.2 * t_curve
    traj_y = 2.1 * np.sin(1.45 * np.pi * t_curve) * 0.82 + 0.55 * t_curve
    plot_umap_manifold(
        fig, ax_d, mx, my, entropy,
        colorbar_label=r"Predictive entropy $H(y\mid x)$",
        vmin=0.0, vmax=2.0, show_density=True,
        trajectory_xy=(traj_x, traj_y),
        trajectory_label="Manifold drift",
        trajectory_label_xy=(-0.35, 1.85),
        xlabel="UMAP 1", ylabel="UMAP 2",
        xlim=(-6.4, 5.9), ylim=(-4.3, 4.4),
        point_size=11.0, point_alpha=0.86,
    )
    ax_d.set_title("(d) UMAP: Continuous Latent Manifold", fontweight="bold", pad=7)

    fig.text(
        0.5, 0.014,
        "Illustrative synthetic embeddings generated with scripts/kaiming_plot_kit.py (v7) — Morandi paper-serif / STIX style.",
        ha="center", va="bottom", fontsize=6.4, color="#64748B", style="italic",
    )
    if save_stem is not None:
        save_figure(fig, save_stem)
    return fig


def plot_exp_pca_neural_geometry_demo(save_stem: Optional[Path] = None) -> plt.Figure:
    """Flagship Morandi PCA Biplots + 4 Floating 3D Neural Geometry Manifolds (v7)."""
    apply_paper_serif_style(base_font_size=7.9)
    fig = plt.figure(figsize=(8.0, 5.85))
    rng = np.random.default_rng(707)

    # Top row: 2 wide PCA biplots with dedicated right margin for Density colorbar + legend
    gs_top = fig.add_gridspec(1, 2, left=0.070, right=0.895, top=0.925, bottom=0.520, wspace=0.42)

    def _pca_groups(palette: List[str], names: List[str]) -> List[Dict[str, Any]]:
        specs = [
            ((0.0, 0.1),  2.05, 1.25, 12, 46),
            ((-0.9, 0.6), 2.35, 1.45, -18, 34),
            ((1.1, -0.3), 2.25, 1.35, 24, 30),
            ((0.2, -0.9), 2.55, 1.50, -8, 26),
        ]
        out = []
        for nm, col, (ctr, sx, sy, ang, n) in zip(names, palette, specs):
            th = np.deg2rad(ang)
            rot = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
            pts = (rng.normal(0.0, 1.0, (n, 2)) * np.array([sx, sy])) @ rot.T + np.array(ctr)
            out.append({"name": nm, "color": col, "points": pts})
        return out

    loadings = [
        ("Rank",    -0.55,  2.85, (0.00,  0.34)),
        ("Norm",    -1.65,  2.65, (-0.18, 0.30)),
        ("Entropy", -2.55,  1.85, (-0.30, 0.24)),
        ("Margin",  -2.95,  0.75, (-0.36, 0.12)),
        ("Curv",    -2.95, -0.68, (-0.36, -0.14)),
        ("EffD",    -1.85, -1.65, (-0.22, -0.28)),
        ("Iso",      1.55, -2.05, (0.20, -0.28)),
        ("Cos",      2.75, -1.10, (0.30, -0.16)),
        ("Align",    3.05,  0.08, (0.34,  0.02)),
        ("Unif",     2.85,  1.15, (0.32,  0.14)),
        ("Spec",     2.15,  2.15, (0.26,  0.22)),
        ("Grad",     0.95,  2.55, (0.14,  0.30)),
    ]

    ax_p1 = fig.add_subplot(gs_top[0, 0])
    plot_pca_biplot(
        fig, ax_p1,
        _pca_groups(MORANDI_PALETTES["rose_sage"][:4], ["Small", "Medium", "Large", "Mega"]),
        loadings, density_tint="rose", bg_tint="white",
        xlim=(-6.8, 7.2), ylim=(-4.9, 4.6), point_size=14.5, point_alpha=0.86,
        show_right_panel=True,
    )
    ax_p1.set_title("(a) PCA Biplot — Feature Loadings (Rose–Sage)", fontweight="bold", pad=8)

    ax_p2 = fig.add_subplot(gs_top[0, 1])
    plot_pca_biplot(
        fig, ax_p2,
        _pca_groups(MORANDI_PALETTES["sage_mist"][:4], ["Domain A", "Domain B", "Domain C", "Domain D"]),
        loadings, density_tint="sage", bg_tint="#F4F7FA",
        xlim=(-6.8, 7.2), ylim=(-4.9, 4.6), point_size=14.5, point_alpha=0.86,
        show_right_panel=True,
    )
    ax_p2.set_title("(b) PCA Biplot — Domain Geometry (Sage–Mist)", fontweight="bold", pad=8)

    # Bottom row heading
    fig.text(
        0.5, 0.415,
        "(c) Floating 3D Neural Geometry Manifolds (Projected Ground Shadows)",
        ha="center", va="bottom", fontsize=8.4, fontweight="bold", color="#1F2937",
    )

    gs_bot = fig.add_gridspec(1, 4, left=0.015, right=0.985, top=0.395, bottom=0.065, wspace=0.02)

    # (c1) SEMANTIC CLUSTERS
    ax_g1 = fig.add_subplot(gs_bot[0, 0], projection="3d", computed_zorder=False)
    sem_specs = [
        ("#6D28D9", [-0.9, -0.5,  0.55], 0.34, 72),
        ("#2A9D8F", [ 0.9,  0.5,  0.35], 0.38, 72),
        ("#84CC16", [ 0.5, -0.7,  0.85], 0.30, 58),
        ("#C96868", [-0.3,  0.7, -0.25], 0.34, 62),
    ]
    p1_list, c1_list = [], []
    for col, mu, sc, n in sem_specs:
        p1_list.append(rng.normal(mu, sc, (n, 3)))
        c1_list.extend([col] * n)
    plot_neural_geometry_3d(
        ax_g1, np.vstack(p1_list), colors=c1_list,
        floor_plane=True, shadow=True, caption="Semantic Clusters",
        elev=24.0, azim=-44.0, point_size=7.5, point_alpha=0.82,
    )

    # (c2) PERIODIC CYCLES (7 discrete ring clusters)
    ax_g2 = fig.add_subplot(gs_bot[0, 1], projection="3d", computed_zorder=False)
    cyc_cols = ["#1E3A8A", "#0284C7", "#10B981", "#EAB308", "#F97316", "#DC2626", "#7F1D1D"]
    p2_list, c2_list = [], []
    for i, col in enumerate(cyc_cols):
        ang = 2.0 * np.pi * i / 7.0
        mu = np.array([1.25 * np.cos(ang), 1.25 * np.sin(ang), 0.55 * np.sin(ang) + 0.35])
        p2_list.append(rng.normal(mu, 0.13, (14, 3)))
        c2_list.extend([col] * 14)
    plot_neural_geometry_3d(
        ax_g2, np.vstack(p2_list), colors=c2_list,
        floor_plane=True, shadow=True, caption="Periodic Cycles",
        elev=24.0, azim=-50.0, point_size=8.5, point_alpha=0.92,
    )

    # (c3) CONTINUOUS CURVE (smooth 1D trajectory colored by plasma)
    ax_g3 = fig.add_subplot(gs_bot[0, 2], projection="3d", computed_zorder=False)
    s = np.linspace(-1.0, 1.0, 72)
    c3_pts = np.column_stack([
        1.45 * s + rng.normal(0.0, 0.04, len(s)),
        0.95 * (s ** 2 - 0.35) + 0.35 * np.sin(2.5 * s) + rng.normal(0.0, 0.04, len(s)),
        0.75 * np.cos(1.4 * np.pi * s) * 0.55 + 0.35 * s + rng.normal(0.0, 0.03, len(s)),
    ])
    plot_neural_geometry_3d(
        ax_g3, c3_pts, values=np.linspace(0.0, 1.0, len(s)), cmap="plasma",
        floor_plane=True, shadow=True, connect_segments="sequential",
        caption="Continuous Curve", elev=22.0, azim=-46.0, point_size=9.0, point_alpha=0.92,
    )

    # (c4) TEMPORAL HELIX (3D spiral lattice with vertical drop threads)
    ax_g4 = fig.add_subplot(gs_bot[0, 3], projection="3d", computed_zorder=False)
    u = np.linspace(0.0, 3.6 * np.pi, 64)
    h_pts = np.column_stack([
        1.15 * np.cos(u),
        1.15 * np.sin(u),
        0.19 * u - 0.6,
    ])
    # Add light vertical drop threads every 4th node toward the floor
    zmin_h = float(h_pts[:, 2].min())
    zspan_h = float(h_pts[:, 2].max() - zmin_h)
    zfloor_h = zmin_h - 0.34 * zspan_h
    drops = [(h_pts[i], np.array([h_pts[i, 0], h_pts[i, 1], zfloor_h])) for i in range(0, len(h_pts), 4)]
    seq_segs = [(h_pts[i], h_pts[i + 1]) for i in range(len(h_pts) - 1)]
    plot_neural_geometry_3d(
        ax_g4, h_pts, values=np.linspace(0.0, 1.0, len(h_pts)), cmap="viridis",
        floor_plane=True, shadow=True, connect_segments=seq_segs + drops,
        caption="Temporal Helix", elev=23.0, azim=-42.0, point_size=9.5, point_alpha=0.94,
    )

    fig.text(
        0.5, 0.015,
        "Illustrative synthetic geometry modeled on Morandi PCA Biplots & Neural Geometry 3D Manifolds (scripts/kaiming_plot_kit.py v7).",
        ha="center", va="bottom", fontsize=6.4, color="#64748B", style="italic",
    )
    if save_stem is not None:
        save_figure(fig, save_stem)
    return fig


def main() -> None:
    parser = argparse.ArgumentParser(description="Kaiming-style academic plotting engine (v7).")
    parser.add_argument("--demo", action="store_true", help="Generate Myth-Killer & Sweet-Spot demos.")
    parser.add_argument("--gallery", action="store_true", help="Generate 2x2 showcase data gallery.")
    parser.add_argument("--cvpr", action="store_true", help="Generate 3-panel CVPR radar/frontier/bar showcase.")
    parser.add_argument("--academic", action="store_true", help="Generate serif/STIX EBR/ACTUS/AuEmoChat suites.")
    parser.add_argument("--more-academic", action="store_true", help="Generate theory geometry & streaming diagnostic suites.")
    parser.add_argument("--embeddings", action="store_true", help="Generate t-SNE/UMAP & Morandi PCA/3D Neural Geometry suites.")
    parser.add_argument("--neural-geometry", action="store_true", help="Generate Morandi PCA biplots & floating 3D neural geometry suite.")
    parser.add_argument("--all", action="store_true", help="Generate all demo, gallery, CVPR, academic, embedding, and geometry figures.")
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
    if args.cvpr or args.all:
        fig4 = plot_cvpr_showcase_demo(args.outdir / "showcase_cvpr_plots")
        plt.close(fig4)
        ran = True
    if args.academic or args.all:
        fig5 = plot_exp_scaling_ebr_demo(args.outdir / "showcase_exp_scaling_ebr")
        plt.close(fig5)
        fig6 = plot_exp_radial_multimodal_demo(args.outdir / "showcase_exp_radial_multimodal")
        plt.close(fig6)
        ran = True
    if args.more_academic or args.all:
        fig7 = plot_exp_theory_geometry_demo(args.outdir / "showcase_exp_theory_geometry")
        plt.close(fig7)
        fig8 = plot_exp_streaming_diagnostics_demo(args.outdir / "showcase_exp_streaming_diagnostics")
        plt.close(fig8)
        ran = True
    if args.embeddings or args.all:
        fig9 = plot_exp_tsne_umap_demo(args.outdir / "showcase_exp_tsne_umap")
        plt.close(fig9)
        ran = True
    if args.neural_geometry or args.embeddings or args.all:
        fig10 = plot_exp_pca_neural_geometry_demo(args.outdir / "showcase_exp_pca_neural_geometry")
        plt.close(fig10)
        ran = True
    if not ran:
        parser.print_help()


if __name__ == "__main__":
    main()
