# Visuals, Figures, Tables & Pseudocode (Kaiming Aesthetic — Multi-Engine v2)

> **Core Thesis**: Figures and tables are not last-minute decorations. They are **primary cognitive instruments** engineered with publication typography, geometric symmetry, high signal-to-ink ratio, and **mandatory visual self-critique**.

---

## 1. Multi-Engine Selection Matrix (Pick the Right Tool!)

Never force every figure into a crude Matplotlib box plot or hand-typed raw XML. Choose the best engine for the job:

| Visual Need | Best Engine in This Skill | Output Formats |
| :--- | :--- | :--- |
| **Quantitative data plots** (curves, error bands, scaling/Pareto frontiers, ablation deltas, distance matrices, density scatter, zoom insets) | [scripts/kaiming_plot_kit.py](../scripts/kaiming_plot_kit.py) (v2 Matplotlib engine) | `.pdf` + `.svg` + 300-DPI `.png` |
| **ML/AI architecture, mechanism & 3D tensor diagrams** (GroupNorm 3D cubes, MAE patch grids & trapezoids, ViT stacks, token sequences, stop-grad pipelines) | [scripts/kaiming_diagram_kit.py](../scripts/kaiming_diagram_kit.py) + `resvg_py` | Editable `.svg` + crisp 2× `.png` |
| **Static side-by-side paradigm template** (fast manual tweak) | [templates/conceptual_side_by_side.svg](../templates/conceptual_side_by_side.svg) | Editable `.svg` |
| **LaTeX-native math/geometry diagrams** (exact paper font & equations) | [templates/tikz_diagram.tex](../templates/tikz_diagram.tex) | Vector PDF via `pdflatex` |
| **Multi-subtable ablation grids** | [templates/ablation_subtable.tex](../templates/ablation_subtable.tex) | `booktabs` + `colortbl` LaTeX |
| **Minimalist PyTorch-style pseudocode (`Algorithm 1`)** | [templates/algorithm_pytorch.tex](../templates/algorithm_pytorch.tex) | Highlighted `lstlisting` LaTeX |
| **Photorealistic / 3D qualitative teaser illustrations** | AI image generation tool (for real-world/conceptual imagery only), then overlay vector labels with SVG/Matplotlib — **never** ask an image model to render numbers, axes, or exact equations | High-res `.png` + vector overlay |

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

### Archetype 5: Multi-Panel Data Showcase (Scaling / Error Bands / Delta / Matrix)
- **Built-in v2 primitives in `kaiming_plot_kit.py`**:
  - `plot_error_band(ax, x, mean, std, color)` — multi-seed mean ± 1σ shaded bands.
  - `plot_pareto_frontier(ax, families, ...)` — log-FLOPs/latency vs. accuracy trajectories with scale markers (`S/B/L/H`) and subtle Pareto guide.
  - `plot_ablation_delta(ax, labels, deltas, ...)` — horizontal lollipop/bar delta chart anchored at `x=0` (teal/blue positive, crimson negative).
  - `plot_distance_matrix(fig, ax, mat, block_splits=...)` — block-structured heatmap with `add_matched_colorbar()`.
  - `plot_density_scatter(ax, x, y, ...)` — pure-NumPy Gaussian-smoothed contour scatter (no SciPy needed).
  - Layout helpers: `place_tail_labels()`, `add_panel_label()`, `add_shared_legend()`, `add_zoom_inset()`, `get_sequential_cmap()`, `get_diverging_cmap()`.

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
