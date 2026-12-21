#!/usr/bin/env python3
"""
kaiming_plot_kit.py — Publication-grade Matplotlib plotting utilities
inspired by Kaiming He's visual aesthetic (ResNet, GroupNorm, MoCo, MAE, JiT).

Single Source of Truth for visual design tokens across researcher-taste:
- High data-ink ratio: no top/right spines, subtle dashed horizontal gridlines.
- Muted, high-contrast academic color palette (colorblind-conscious).
- Direct inline curve labels instead of cluttered boxed legends when possible.
- Clean CVPR/NeurIPS column widths (single: 3.25 in, double: 6.875 in).
- Exports vector PDF + SVG + 300-DPI PNG by default via save_figure().

Usage:
    # As a module (works even when skill is installed globally):
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path("<skill_dir>/scripts")))
    from kaiming_plot_kit import (
        PALETTE, COL_WIDTH_SINGLE, COL_WIDTH_DOUBLE,
        apply_kaiming_style, style_axes, direct_label,
        annotate_gap, mark_default_point, save_figure,
    )

    # Generate demo archetypes (Myth-Killer + Sweet-Spot):
    uv run --with matplotlib --with numpy kaiming_plot_kit.py --demo --outdir ./demo_figs
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

__all__ = [
    "PALETTE",
    "COL_WIDTH_SINGLE",
    "COL_WIDTH_DOUBLE",
    "GRID_ALPHA",
    "apply_kaiming_style",
    "style_axes",
    "direct_label",
    "annotate_gap",
    "mark_default_point",
    "save_figure",
    "plot_myth_killer_demo",
    "plot_sweet_spot_demo",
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

COL_WIDTH_SINGLE = 3.25   # inches (CVPR/ICCV/ECCV/NeurIPS single column)
COL_WIDTH_DOUBLE = 6.875  # inches (CVPR/ICCV/ECCV/NeurIPS double column)
GRID_ALPHA = 0.45         # Subtle dashed horizontal grid opacity


def apply_kaiming_style(base_font_size: float = 8.5) -> None:
    """Configure Matplotlib rcParams for crisp, minimalist ML conference plots."""
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
        "font.size": base_font_size,
        "axes.titlesize": base_font_size + 0.5,
        "axes.titleweight": "bold",
        "axes.labelsize": base_font_size,
        "axes.edgecolor": PALETTE["charcoal"],
        "axes.linewidth": 0.8,
        "axes.labelcolor": PALETTE["charcoal"],
        "xtick.labelsize": base_font_size - 0.5,
        "ytick.labelsize": base_font_size - 0.5,
        "xtick.color": PALETTE["charcoal"],
        "ytick.color": PALETTE["charcoal"],
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.major.width": 0.75,
        "ytick.major.width": 0.75,
        "xtick.major.size": 3.0,
        "ytick.major.size": 3.0,
        "legend.frameon": False,
        "legend.fontsize": base_font_size - 0.5,
        "lines.linewidth": 1.6,
        "lines.markersize": 4.5,
        "grid.color": PALETTE["grid"],
        "grid.linestyle": "--",
        "grid.linewidth": 0.65,
        "grid.alpha": GRID_ALPHA,
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.04,
        "pdf.fonttype": 42,   # Embed editable TrueType fonts in PDF/PS
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    })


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
) -> None:
    """Place a clean direct label next to a curve (in offset points)."""
    ax.annotate(
        text,
        xy=(x, y),
        xytext=(dx, dy),
        textcoords="offset points",
        color=color,
        fontsize=mpl.rcParams["font.size"] - 0.3,
        fontweight=weight,
        ha=ha,
        va=va,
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
        fontsize=fontsize if fontsize is not None else mpl.rcParams["font.size"] - 1.0,
        color=PALETTE["charcoal"],
        arrowprops=dict(
            arrowstyle="->",
            color=PALETTE["slate"],
            lw=0.85,
            mutation_scale=8.0,
            connectionstyle=f"arc3,rad={rad}",
        ),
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
            fontsize=mpl.rcParams["font.size"] - 1.0,
            color=PALETTE["slate"],
            ha=label_ha,
            va="center",
        )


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
    """
    Archetype 1: Myth-Killer Diagnostic Plot (inspired by ResNet Fig. 1).
    Two side-by-side panels (Training Error vs. Test Error) showing that a
    deeper plain model has *higher training error*, ruling out overfitting.
    """
    apply_kaiming_style()
    fig, axes = plt.subplots(1, 2, figsize=(COL_WIDTH_DOUBLE, 2.55), sharey=True)

    iters = np.linspace(0, 64, 120)
    # Synthetic illustrative curves mimicking optimization degradation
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
        ax.plot(iters, y_shallow, color=PALETTE["blue"], lw=1.6, label="20-layer")
        ax.plot(iters, y_deep, color=PALETTE["crimson"], lw=1.8, label="56-layer")
        ax.set_title(title, pad=6)
        ax.set_xlabel(r"Iterations ($\times 10^3$)")
        if is_left:
            ax.set_ylabel("Error (%)")
        ax.set_xlim(0, 76)
        ax.set_ylim(0, 25)
        ax.set_yticks([0, 5, 10, 15, 20, 25])

        # Direct inline labels at the curve tails
        direct_label(ax, iters[-1], y_shallow[-1], "20-layer", PALETTE["blue"], dx=4)
        direct_label(ax, iters[-1], y_deep[-1], "56-layer", PALETTE["crimson"], dx=4, weight="bold")

    # Annotate the myth-killing gap cleanly without crossing curves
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
    """
    Archetype 5: Sweet-Spot / Dual-Probe Sweep (inspired by MAE masking ratio).
    Plots fine-tuning vs. linear probing across a continuous control knob,
    marking the chosen default operating point cleanly.
    """
    apply_kaiming_style()
    fig, ax = plt.subplots(figsize=(COL_WIDTH_SINGLE, 2.45))
    style_axes(ax, grid_axis="y")

    ratios = np.array([10, 25, 40, 60, 75, 85, 90])
    ft_acc = np.array([83.4, 83.9, 84.3, 84.7, 84.9, 84.5, 83.6])
    lin_acc = np.array([62.0, 66.4, 69.2, 72.1, 73.5, 71.0, 66.2])

    ax.plot(ratios, ft_acc, "-o", color=PALETTE["crimson"], lw=1.7, ms=4.5, label="Fine-tuning")
    ax.plot(ratios, lin_acc, "--s", color=PALETTE["blue"], lw=1.6, ms=4.2, label="Linear probing")

    # Highlight default operating point (75%)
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Kaiming-style academic plotting kit.")
    parser.add_argument("--demo", action="store_true", help="Generate sample archetype figures.")
    parser.add_argument("--outdir", type=Path, default=Path("./demo_figs"), help="Output directory.")
    args = parser.parse_args()

    if args.demo:
        fig1 = plot_myth_killer_demo(args.outdir / "archetype1_myth_killer")
        plt.close(fig1)
        fig2 = plot_sweet_spot_demo(args.outdir / "archetype5_sweet_spot")
        plt.close(fig2)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
