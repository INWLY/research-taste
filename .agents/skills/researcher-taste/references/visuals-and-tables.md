# Visuals, Figures, Tables & Pseudocode (Kaiming Aesthetic — Multi-Engine v2)

> **Core Thesis**: Figures and tables are not last-minute decorations. They are **primary cognitive instruments** engineered with publication typography, geometric symmetry, high signal-to-ink ratio, and **mandatory visual self-critique**.

---

## 1. Visual Style Presets & Multi-Engine Selection

`researcher-taste` now supports **three first-class publication aesthetics** — defaulting to **`paper-serif`** when true LaTeX/STIX mathematical typography and hairline print craftsmanship are desired:

| Preset | Aesthetic Signature | Best For |
| :--- | :--- | :--- |
| **`paper-serif`** *(Flagship NeurIPS/ICML/CVPR PDF — default for math-heavy papers)* | True **Times/STIX serif + native LaTeX `mathtext`**, hairline `0.65pt` spines, borderless/hairline pastel blocks (`#B9E3FB` ice blue, `#FCD3DD` rose pink, `#DFF2E4` sage, `#F7F1D5` cream, `#1B4F72` steel navy), stacked translucent feature slabs (`H`, `Z`), evolving matrix grids, gradient recurrent bars, dual stop-grad glyphs (`--×-- sg` / `⊘`), **live embedded 2D phase plots**, hollow white-filled markers, logit accuracy axes, horizontal speedup arrows (`7× fewer iterations`, `345× fewer FLOPs`), radial metric bars, 3D PCA geometry, and broken-axis dot-whisker plots. | Mathematical mechanism diagrams, unrolled flow/diffusion figures, rigorous scaling laws, error decomposition & calibration suites, real-world robotics/multimodal evaluations. |
| **`cvpr-pastel`** *(Modern CVPR/ICLR Oral Teasers & Pipelines)* | Soft Macaron/Morandi pastel containers, deterministic subtle drop shadows, vertical gradient layer bars, pure-vector trainable/frozen/bulb/robot icons, smooth S-curve cross-layer injection arrows, ribbon arrows, zoomed gate insets, radar charts, shaded-corner bubble frontiers, and deep-navy hero + hatched ablation bars. | High-level system pipelines, multi-stage training frameworks, posters & teasers. |
| **`kaiming-minimal`** *(Classic ResNet/GroupNorm/MAE)* | Flat white canvas, zero shadows, crimson `#C44E52` vs. academic blue `#2B6CB0` high-contrast curves, direct inline labels, and clean 3D isometric tensor cubes. | Page-1 myth-killer diagnostics, controlled scaling sweeps, ablation matrices, minimal conceptual comparisons. |

### Multi-Engine Selection Matrix

| Visual Need | Best Engine in This Skill | Output Formats |
| :--- | :--- | :--- |
| **LaTeX-math architecture & mechanism diagrams** (SADL demand–supply & overview, Looped Flows unrolling, Wavelet Video multi-stage pipelines, feature slabs, gradient latent bars, evolving heatmaps, waveforms, distribution circles, live embedded phase diagrams) | [scripts/paper_arch_kit.py](../scripts/paper_arch_kit.py) (v2 STIX Serif Matplotlib vector engine: `--demo`, `--more`, `--all`) | `.pdf` + `.svg` + 300-DPI `.png` |
| **Quantitative data plots & multi-panel suites** (EBR hollow-marker/logit speedup curves, ACTUS grouped bars/stacked decomposition/broken-axis CI dot-whisker, AuEmoChat circular radial metric bars, SADL 3D PCA, Morandi PCA biplots with misty KDE wash & radiating loadings, floating 3D neural geometry manifolds with ground shadows, theory subspace projections, streaming alarms, entropy contours, Morandi t-SNE & UMAP embedding distributions, plus error bands, Pareto/bubble frontiers, radar, hero bars, diverging ablation bars, heatmaps) | [scripts/kaiming_plot_kit.py](../scripts/kaiming_plot_kit.py) (v7 Matplotlib engine: `apply_paper_serif_style()`, `MORANDI_PALETTES`, `--academic`, `--more-academic`, `--embeddings`, `--neural-geometry`, `--all`) | `.pdf` + `.svg` + 300-DPI `.png` |
| **Modern pastel SVG pipelines & 3D tensor cubes** (Macaron containers, gradient layer bars, vector icons, ribbon arrows, zoomed insets, GroupNorm 3D cubes, MAE patch grids) | [scripts/kaiming_diagram_kit.py](../scripts/kaiming_diagram_kit.py) (v2 SVG engine) + `resvg_py` | Editable `.svg` + crisp 2× `.png` |
| **Hybrid Teasers / Posters with real photos or mascots** | Generate isolated clean illustration (or crop real dataset thumbnails) → embed directly inside vector SVG via `DiagramCanvas.add_embedded_image()` (base64 rounded `<clipPath>`) — **never** ask an image model to draw text, formulas, or axes | Editable `.svg` + high-res `.png` |
| **Static side-by-side paradigm template** | [templates/conceptual_side_by_side.svg](../templates/conceptual_side_by_side.svg) | Editable `.svg` |
| **LaTeX-native math/geometry diagrams** | [templates/tikz_diagram.tex](../templates/tikz_diagram.tex) | Vector PDF via `pdflatex` |
| **Multi-subtable ablation grids, color-coded delta tables & PyTorch pseudocode** | [templates/ablation_subtable.tex](../templates/ablation_subtable.tex), [templates/results_delta_table.tex](../templates/results_delta_table.tex), [templates/algorithm_pytorch.tex](../templates/algorithm_pytorch.tex) | `booktabs` + `colortbl` (+ `multirow`/`graphicx`/`array`) / highlighted `lstlisting` LaTeX |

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
- **Color-coded delta comparison variant (`results_delta_table.tex`)**: For main benchmark tables comparing against a Frozen baseline and **Ours**, adapt [templates/results_delta_table.tex](../templates/results_delta_table.tex) (`\poscell` soft blue, `\negcell` soft rose, `\ci{...}` muted gray 95% bootstrap CI, rotated vertical group headers via `multirow` + `graphicx`, and highlighted `\rowcolor{ourrow}` for Ours — still strictly zero vertical lines).

### Archetype 5: Multi-Panel Data Showcase (v7 Primitives)
- **Paper-serif v7 academic primitives in `kaiming_plot_kit.py`** (`--academic` / `--more-academic` / `--embeddings` / `--neural-geometry` / `--all`):
  - `apply_paper_serif_style()` — Times/STIX serif + native LaTeX `mathtext` + hairline `0.65pt` print styling.
  - `plot_scaling_speedup(ax, series, speedup_arrows=..., logit_y=True)` — hollow white-filled markers, capped error bars, non-linear logit accuracy axis (`90..99.98%`), and horizontal double-headed speedup arrows (`7× fewer iterations`, `345× fewer FLOPs`).
  - `plot_grouped_bars_academic(ax, groups, series)` & `plot_stacked_decomp(ax, row_labels, segments)` — ACTUS-style steel-navy/sky/slate/white grouped bars & 100% horizontal error decomposition.
  - `plot_radial_metric_bars(ax, sectors, rate_labels, rate_colors)` — AuEmoChat-style circular multi-metric radial bar chart with bold blue optima.
  - `plot_dot_whisker_broken(fig, gs_slot, rows, noise_floor=...)` — broken-axis median + 95% bootstrap CI plot with shaded `noise floor` and right-edge reduction labels.
  - `plot_pca3d_clean(ax, clusters)` — minimal white-pane 3D representation geometry scatter.
  - `draw_subspace_projection_diagram(ax)` — geometric tangent/subspace projection diagram illustrating Jacobian & residual components (`J_t G_1`, `J_t G_2`, `J_t \delta`).
  - `plot_streaming_alarm(ax, ...)` — online shift-detection & Cramér–Rao bound tracking chart (`\hat{\theta}_{\mathrm{rot}} \pm 2\sigma_{\mathrm{CR}}`, alarm/shift markers).
  - `plot_entropy_contours(ax, ...)` — 2D Gaussian-mixture / consensus-entropy contour diagnostic panels with epoch readouts.
  - `plot_embedding_projection(ax, clusters, ...)` — 2D t-SNE / UMAP cluster scatter with optional Morandi misty radial `density_wash` (`"rose"`/`"sage"`/`"ochre"`/`"slate"`), pure-NumPy KDE density contours, centroid diamonds, hollow target-domain markers, Nature/NeurIPS-style corner L-axes, and hairline metric badge (`Sil.` / `kNN` / `MMD`).
  - `plot_umap_manifold(fig, ax, x, y, values, ...)` — continuous UMAP latent manifold colored by the Morandi editorial ramp (`#5B7B95 → #7D9B84 → #D9C37E → #C96868`) with subtle global density contours, dashed geodesic drift arrow, corner L-axes, and matched-height colorbar.
  - `MORANDI_PALETTES` & `get_density_wash_cmap(tint)` — curated `"rose_sage"`, `"sage_mist"`, and `"pastel_editorial"` palettes plus soft misty KDE density wash colormaps (`"rose"`, `"sage"`, `"ochre"`, `"slate"`).
  - `plot_pca_biplot(fig, ax, clusters, loadings, ...)` — Morandi PCA biplot with misty radial KDE wash, ultra-fine topographic contour hairlines, dashed zero crosshairs, radiating loading vectors with white-haloed feature names, and slender right-side `Density` colorbar + dot legend.
  - `plot_neural_geometry_3d(ax, points, ...)` — frameless floating 3D neural geometry manifold (`computed_zorder=False`) with soft tilted floor plane, two-layer projected ambient-occlusion ground shadow, optional sequential/drop connecting threads, and tracked uppercase caption.
- **Paper-serif v2 architecture primitives in `paper_arch_kit.py`** (`--demo` / `--more` / `--all`):
  - `ArchCanvas`, `add_math_box()`, `add_tensor_slabs()`, `add_gradient_state_bar()`, `add_matrix_grid()`, `add_stop_grad_circle()`, and `add_arrow(..., stop_grad="cross"|"circle")` with seamless embedded live Matplotlib phase plots.
  - v2 additions: `add_dashed_column()`, `add_eq_pill()`, `add_mini_waveform()`, `add_distribution_circle()`, and `add_chevron_connector()` for multi-stage pipelines and overview diagrams.
- **Classic v2 primitives in `kaiming_plot_kit.py`**:
  - `plot_error_band(ax, x, mean, std, color)` — multi-seed mean ± 1σ shaded bands.
  - `plot_pareto_frontier(ax, families, ...)` — log-FLOPs/latency vs. accuracy trajectories with scale markers (`S/B/L/H`).
  - `plot_ablation_delta(ax, labels, deltas, ...)` — horizontal diverging bar chart anchored at `x=0` (`style="bar"` default for crisp readability without lollipop dot clutter).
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
- **LaTeX Tables & Pseudocode**: Adapted from `ablation_subtable.tex` / `results_delta_table.tex` / `algorithm_pytorch.tex`, zero vertical lines (`|`), zero invented numbers (`XX.X` placeholders), and required preamble packages listed.
