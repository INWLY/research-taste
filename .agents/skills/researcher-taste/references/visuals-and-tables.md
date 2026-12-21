# Visuals, Figures, Tables & Pseudocode (Kaiming Aesthetic — Multi-Engine v2)

> **Core Thesis**: Figures and tables are not last-minute decorations. They are **primary cognitive instruments** engineered with publication typography, geometric symmetry, high signal-to-ink ratio, and **mandatory visual self-critique**.

---

## 1. Visual Style Presets & Multi-Engine Selection

`researcher-taste` now supports **two first-class publication aesthetics**:

| Preset | Aesthetic Signature | Best For |
| :--- | :--- | :--- |
| **`cvpr-pastel`** *(Modern CVPR/ICLR/NeurIPS Oral)* | Soft Macaron/Morandi pastel containers (sage `#EDF6E8`, lavender `#F1EDF8`, peach `#FEF6E4`, sky `#EBF3FC`, rose `#FBEAEA`), deterministic subtle drop shadows, vertical gradient layer bars, pure-vector 🔥/❄️/✓/✗/💡/🤖 icons, rounded orthogonal & S-curve arrows, soft ribbon arrows, zoomed micro-circuit insets, radar charts, shaded-corner bubble frontiers, and deep-navy hero + hatched ablation bars. | Main architecture pipelines (Fig. 2), multi-stage training diagrams, multi-benchmark comparisons, posters & teasers. |
| **`kaiming-minimal`** *(Classic ResNet/GroupNorm/MAE)* | Flat white canvas, zero shadows, crimson `#C44E52` vs. academic blue `#2B6CB0` high-contrast curves, direct inline labels, and clean 3D isometric tensor cubes. | Page-1 myth-killer diagnostics, controlled scaling curves, ablation matrices, ultra-clean conceptual comparisons. |

### Multi-Engine Selection Matrix

| Visual Need | Best Engine in This Skill | Output Formats |
| :--- | :--- | :--- |
| **Quantitative data plots** (curves, error bands, Pareto/bubble frontiers, radar charts, hero+hatched bars, ablation deltas, distance matrices, density scatter, zoom insets) | [scripts/kaiming_plot_kit.py](../scripts/kaiming_plot_kit.py) (v3 Matplotlib engine) | `.pdf` + `.svg` + 300-DPI `.png` |
| **ML/AI architecture, multi-stage & 3D tensor diagrams** (Macaron containers, gradient layer bars, token rows, feature slabs, ribbon arrows, vector icons, zoomed gate insets, GroupNorm 3D cubes, MAE patch grids & trapezoids) | [scripts/kaiming_diagram_kit.py](../scripts/kaiming_diagram_kit.py) (v2 SVG engine) + `resvg_py` | Editable `.svg` + crisp 2× `.png` |
| **Hybrid Teasers / Posters with real photos or mascots** | Generate isolated clean illustration (or crop real dataset thumbnails) → embed directly inside vector SVG via `DiagramCanvas.add_embedded_image()` (base64 rounded `<clipPath>`) — **never** ask an image model to draw text, formulas, or axes | Editable `.svg` + high-res `.png` |
| **Static side-by-side paradigm template** | [templates/conceptual_side_by_side.svg](../templates/conceptual_side_by_side.svg) | Editable `.svg` |
| **LaTeX-native math/geometry diagrams** | [templates/tikz_diagram.tex](../templates/tikz_diagram.tex) | Vector PDF via `pdflatex` |
| **Multi-subtable ablation grids & PyTorch pseudocode** | [templates/ablation_subtable.tex](../templates/ablation_subtable.tex), [templates/algorithm_pytorch.tex](../templates/algorithm_pytorch.tex) | `booktabs` + `colortbl` / highlighted `lstlisting` LaTeX |

---

## 2. The Five Visual Archetypes

### Archetype 1: The Myth-Killer Diagnostic Plot (Page 1–2)
- **Examples**: ResNet Fig. 1 (20 vs. 56 layers train/test error); GroupNorm Fig. 1 (error vs. batch size); Focal Loss Fig. 1.
- **Rules**: 2–4 curves maximum; semantic line pairings (thin/dashed vs. thick/solid); direct inline curve labels with `halo=True` (via `place_tail_labels()` to prevent collisions); clean dashed horizontal gridlines (`GRID_ALPHA = 0.45`); **no top/right spines**; crisp `<->` gap callout via `annotate_gap()`.

### Archetype 2: Method Architecture & 3D Tensor Diagrams
- **Examples**: GroupNorm Fig. 2 (4 isometric `(N, C, H, W)` cubes); MAE Fig. 1 (patchified grid + visible tokens + asymmetric encoder/decoder trapezoids); MoCo Fig. 2 (parallel paradigm comparison).
- **Rules**: Build programmatically with `kaiming_diagram_kit.py` so every node shares exact anchor coordinates (`.n/.s/.e/.w/.port`). Distinguish **gradient flow** (solid colored arrow) from **`stop-grad` / detached flow** (dashed slate arrow + white-masked `//`). Zero clip-art, zero 3D drop shadows, zero full-sentence text boxes.

### Archetype 3: Minimalist PyTorch-Style Pseudocode (`Algorithm 1`)
- **Examples**: MoCo Algorithm 1 (~15 lines); MeanFlow Algorithm 1.
- **Rules**: Target **10–22 lines** of clean Python/PyTorch notation; right-aligned muted teal comments; highlight **only 1–3 pivotal lines** with font-size-matched `\codehl{...}` (`escapeinside={(*@}{@*)}`, escaping underscores as `\_` inside `\codehl`).

### Archetype 4: Compact Multi-Subtable Ablation Grid
- **Examples**: MAE Table 1 (2×3 six subtables); Mask R-CNN Table 2 (five subtables).
- **Rules**: Use `booktabs` — **strictly zero vertical lines**; scope `\setlength{\aboverulesep}{0pt}\setlength{\belowrulesep}{0pt}\setlength{\extrarowheight}{1.5pt}` inside `table*` so `\rowcolor{baselinecolor}` meets rules cleanly without clipping descenders; use `\usepackage{colortbl}` when `xcolor` is preloaded; state *"Default settings are marked in \colorbox{baselinecolor}{gray}."* in the main caption; bold tied optima consistently.

### Archetype 5: Multi-Panel Data Showcase (v3 Primitives)
- **Classic v2 primitives in `kaiming_plot_kit.py`**:
  - `plot_error_band(ax, x, mean, std, color)` — multi-seed mean ± 1σ shaded bands.
  - `plot_pareto_frontier(ax, families, ...)` — log-FLOPs/latency vs. accuracy trajectories with scale markers (`S/B/L/H`).
  - `plot_ablation_delta(ax, labels, deltas, ...)` — horizontal lollipop/bar delta chart anchored at `x=0`.
  - `plot_distance_matrix(fig, ax, mat, block_splits=...)` — block-structured heatmap with `add_matched_colorbar()`.
  - `plot_density_scatter(ax, x, y, ...)` — pure-NumPy Gaussian-smoothed contour scatter.
- **Modern CVPR editorial v3 primitives in `kaiming_plot_kit.py`**:
  - `plot_radar_chart(ax, categories, series, ...)` — polar multi-benchmark comparison with crimson `Ours` polygon and best vertex callouts.
  - `plot_bubble_frontier(ax, points, optimal_box=..., curve_xy=..., callout_text=...)` — shaded optimal corner box, deep-navy star `★`, curved improvement arrow, rounded callout pill, and thin leader lines.
  - `plot_hero_bars(ax, labels, values, hero_idx=0, hatched_indices=..., divider_before=..., callout_text=...)` — deep-navy hero bar, soft sky-blue baselines, dashed group separator, diagonally hatched terracotta ablation bar with delta label, and floating latency-reduction pill.
- **CVPR pastel architecture v2 primitives in `kaiming_diagram_kit.py`**:
  - `add_stage_box()`, `add_layer_bar()` (soft vertical gradients), `add_token_row()`, `add_feature_slabs()`, `add_ribbon_arrow()`, `add_callout_pill()`, `add_icon()` (`flame`, `snowflake`, `check`, `cross`, `bulb`, `robot`, `image`), `add_embedded_image()` (base64 rounded clips), and `connect(..., route="s_curve", corner_radius=6.0)`.
- **Layout helpers**: `place_tail_labels()`, `add_panel_label()`, `add_shared_legend()`, `add_zoom_inset()`, `get_sequential_cmap()`, `get_diverging_cmap()`.

---

## 3. Visual Design Tokens (Single Source of Truth)

All scripts and templates share one palette:

| Role | Hex | Usage |
| :--- | :--- | :--- |
| **Primary Highlight (Ours)** | `#C44E52` (Muted Crimson) | Main proposed method / focal curve / active slice |
| **Primary Baseline** | `#2B6CB0` (Academic Blue) | Strongest contemporaneous comparator |
| **Secondary Accent** | `#2A9D8F` (Teal) | Positive ablation deltas / transfer metric / loss block |
| **Tertiary Accent** | `#D97706` (Muted Amber) / `#6B46C1` (Purple) | Additional reference series |
| **Neutral / Detached** | `#718096` (Slate Gray) | Weak baseline, `stop-grad` arrows, secondary labels |
| **Ink & Spines** | `#2D3748` (Charcoal) | Axis text, spines, primary headings |
| **Grid & Dividers** | `#CBD5E0` | Subtle dashed grid (`alpha=0.45`) and SVG dividers |
| **Table Default Row Fill** | `#EBEBEB` (`gray!10` / `[gray]{0.9}`) | Default anchor configuration in ablation tables |

### Hard Visual Anti-Patterns
- Never use `jet`/`rainbow` colormaps or saturated neon RGB (`#FF0000`, `#00FF00`).
- Never leave top and right box spines on line, scatter, or delta plots.
- Never place unscaled micro-text (<6.5 pt at target CVPR/NeurIPS width: `3.25 in` single column, `6.875 in` double column).
- Never use vertical rules (`|`) or double horizontal rules (`\hline\hline`) in LaTeX tables.
- Never ship an SVG or Matplotlib figure **without rendering and visually inspecting the PNG first**.

---

## 4. Mandatory 5-Point Visual Self-Critique Loop

After generating **any** Matplotlib plot or SVG diagram, execute this loop before presenting it to the user:

1. **Generate & Rasterize**:
   - Matplotlib: call `save_figure(fig, stem)` → emits `.pdf`, `.svg`, `.png`.
   - SVG diagram: run via `uv run --with resvg-py <script.py>` so `DiagramCanvas.save()` automatically rasterizes a crisp `2×` `.png` alongside the `.svg`.
2. **Inspect Visually**: Call `read_file` on the rendered **`.png`** (never trust raw SVG XML alone when `resvg_py` is available!).
3. **Audit 5 Criteria**:
   - **Collision-Free**: Zero text touching curves, arrow shafts, borders, tick labels, or other text.
   - **Alignment & Symmetry**: Panel labels `(a)/(b)/(c)/(d)`, baselines, box widths, and colorbar heights align sharply.
   - **Hierarchy & Restraint**: One focal accent color (`Ours`); baselines stay visually quieter; balanced whitespace (~25–35% breathing room).
   - **Legibility at Print Width**: Every label stays readable at exact column width (`3.25 in` single / `6.875 in` double).
   - **Scientific Fidelity**: Units, log scales, error bands, `stop-grad` `//` directions, and captions match the exact claim & numbers (mark illustrative curves explicitly!).
4. **Fix & Re-render**: If **any** criterion fails, adjust coordinates/offsets/figsize and re-inspect the new `.png` until clean.

---

## 5. Caption Craft (3-Part Rule)

1. **Bold Lead-in Summary**: `\textbf{Masking ratio.}` or `\textbf{Compute–accuracy scaling frontier.}`
2. **Immediate Takeaway (1–2 sentences)**: State the key trend or conclusion readers should extract at a glance.
3. **Reading Key**: Define line styles, error bands (`mean ± 1σ`), `//` stop-grad arrows, or gray-highlighted default rows.

---

## 6. Output Contract

- **Data Plots**: Runnable Python script importing `kaiming_plot_kit.py` (resolved via skill `scripts/` path), exported `.pdf` + `.svg` + `.png`, visually verified `.png`, plus a 3-part caption.
- **Architecture / Tensor Diagrams**: Runnable Python script importing `kaiming_diagram_kit.py` (or standalone `tikz_diagram.tex`), rasterized with `resvg_py`, visually verified `.png`, plus a 3-part caption.
- **LaTeX Tables & Pseudocode**: Adapted from `ablation_subtable.tex` / `algorithm_pytorch.tex`, zero vertical lines (`|`), zero invented numbers (`XX.X` placeholders), and required preamble packages listed.
