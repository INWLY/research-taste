---
name: researcher-taste
description: >-
  Apply Kaiming He's first-principles ML/AI research methodology (ResNet, Mask R-CNN,
  MoCo, MAE, MeanFlow, JiT) across problem framing, controlled ablations, publication
  visuals, and zero-hype scientific writing. Use when critiquing or reframing research
  ideas, positioning work against contemporaneous papers, designing Page-1 diagnostic or
  single-default ablation matrices, generating publication-grade Matplotlib plots
  (error bands, Pareto frontiers, ablation deltas, heatmaps) / programmatic 3D tensor
  & architecture SVG diagrams / TikZ / booktabs multi-subtable LaTeX / 15-line PyTorch
  pseudocode, de-hyping drafts, or running a Kaiming-style adversarial review. Do not
  use for routine grammar copyediting, general software engineering, or non-scientific
  business charts.
---

# Researcher Taste (Kaiming He Methodology)

## Core Philosophy

Distilled from 17 years of Kaiming He's landmark papers across four paradigms (Dark Channel Prior, ResNet, Mask R-CNN, Focal Loss, GroupNorm, MoCo, MAE, Deconstructing DDM, MeanFlow, JiT):

1. **First-Principles Problem Reframing**: Do not chase +0.5% on crowded pipelines. Expose a false consensus, unify scattered tricks under one clean abstraction, or strip complexity back to basics.
2. **Occam's Razor in Method**: Prefer the single cleanest intervention (1 equation or ~15 lines of PyTorch) over "Module A + B + C" soups. Explicitly state what complexity you *omitted*.
3. **Experiments as Laboratory Physics**: Anchor to one gray-highlighted default baseline, vary one factor at a time, probe mechanisms across regimes/scales/transfer, and report failures honestly.
4. **High Signal-to-Ink Visuals**: Every figure or table is a cognitive instrument—zero decorative fluff, strict geometric symmetry, direct curve labels, `booktabs` + gray-highlighted default rows.
5. **Zero-Hype Scientific Prose**: Write like an experimental physicist (`Observation → Hypothesis → Controlled Design → Evidence → Takeaway`). Ban marketing adjectives in both English and Chinese.

### Scope & Calibration (Anti-Dogmatism)
- **Best fit**: Empirical ML, CV, representation learning, and generative modeling research.
- **Systems / Theory / Data-Engineering papers**: Keep first-principles diagnostics, fair controls, and zero-hype prose, but do **not** dogmatically demand a 15-line algorithm or plain baseline when system architecture, hardware kernels, or mathematical machinery is itself the core contribution.
- **Complementary writing skills**: If the user only asks for sentence-level English grammar/flow polishing on an already-solid paper, stay lightweight or defer routine copyediting rather than forcing a full paradigm rewrite.

---

## Mode Routing (Progressive Disclosure)

Load **only** the reference file(s) needed for the user's current task:

| User Need | Load Reference / Asset | Primary Deliverable |
| :--- | :--- | :--- |
| **1. Problem Discovery, Idea Critique, Positioning** | [references/problem-formulation.md](./references/problem-formulation.md) | 6-Line Idea Worksheet, Contemporaneous 2-Axis Map, Minimal Diagnostic (Fig 1) design, Taste Audit |
| **2. Experiment & Ablation Planning / Analysis** | [references/ablation-and-experiments.md](./references/ablation-and-experiments.md) | Single-Default Control Matrix, Mechanism/Scaling/Transfer plan, 3-beat ablation takeaways |
| **3. Scientific Plotting, Architecture / 3D Diagrams, TikZ, LaTeX Tables, Pseudocode** | [references/visuals-and-tables.md](./references/visuals-and-tables.md), [scripts/paper_arch_kit.py](./scripts/paper_arch_kit.py), [scripts/kaiming_plot_kit.py](./scripts/kaiming_plot_kit.py), [scripts/kaiming_diagram_kit.py](./scripts/kaiming_diagram_kit.py), [templates/conceptual_side_by_side.svg](./templates/conceptual_side_by_side.svg), [templates/tikz_diagram.tex](./templates/tikz_diagram.tex), [templates/ablation_subtable.tex](./templates/ablation_subtable.tex), [templates/results_delta_table.tex](./templates/results_delta_table.tex), [templates/algorithm_pytorch.tex](./templates/algorithm_pytorch.tex) | LaTeX-serif/STIX mechanism & pipeline diagrams (`paper_arch_kit.py` v2), multi-panel Matplotlib suites (`kaiming_plot_kit.py` v7: scaling/logit speedup, radial bars, broken-axis CI, 3D PCA, Morandi PCA biplots & floating 3D neural geometry manifolds, subspace geometry, streaming alarms, entropy contours, Morandi t-SNE/UMAP distributions, radar, Pareto, hero & diverging ablation bars), pastel/3D SVGs (`kaiming_diagram_kit.py` + `resvg_py`), TikZ, `booktabs` ablation & color-coded delta LaTeX tables, or highlighted PyTorch `Algorithm 1` |
| **4. Paper Drafting, De-Hyping, Adversarial Review** | [references/paper-writing.md](./references/paper-writing.md) | Section blueprint, de-hyped prose rewrite (EN/ZH), reverse outline, claim-evidence map, 8-point Kaiming Referee Audit |

---

## Standard End-to-End Research Workflow

When guiding a project from raw idea to submission, execute in order:

1. **Diagnose & Reframe (Mode 1)**:
   - Run the idea through the **Six Kaiming Moves** (*Myth-Killing Diagnostic, Conceptual Unification, Cross-Domain Gap Decomposition, Peeling the Onion, Surgical Decoupling, Deliberately Plain Baseline*).
   - Position the idea against 3–5 **contemporaneous** works on a 2-axis plane to verify a genuine structural gap.
   - Design the **Page-1 Diagnostic Experiment** before building the full method.
2. **Design Controlled Proof (Mode 2)**:
   - Lock a single **Default Anchor** configuration.
   - Plan mechanism/curve ablations (one variable changed per subtable), scaling checks, and cross-task transfer tests.
3. **Engineer Visual Proof (Mode 3)**:
   - Pick the best style preset (`paper-serif` for authentic NeurIPS/ICML/CVPR LaTeX-serif + STIX math craftsmanship, `cvpr-pastel` for modern Macaron poster/pipeline teasers, or `kaiming-minimal` for flat Page-1 diagnostics & 3D tensors) and engine from [references/visuals-and-tables.md](./references/visuals-and-tables.md):
     - **LaTeX-math architecture & mechanism diagrams**: build with [scripts/paper_arch_kit.py](./scripts/paper_arch_kit.py) (v2: native STIX equations, borderless pastel math blocks, stacked feature slabs, gradient latent bars, evolving matrix heatmaps, dashed columns, equation pills, mini waveforms, distribution circles, chevron connectors, `--×-- sg` / `⊘` stop-grad glyphs, and live embedded phase plots; `--demo`, `--more`, `--all`) → `.pdf`/`.svg`/`.png`.
     - **Data plots & experimental suites**: resolve [scripts/kaiming_plot_kit.py](./scripts/kaiming_plot_kit.py) (v7: `MORANDI_PALETTES`, hollow-marker scaling with logit axis & speedup arrows, grouped bars, stacked loss decomposition, circular radial metric bars, 3D PCA geometry, Morandi PCA biplots with misty KDE wash & radiating loadings, floating 3D neural geometry manifolds with ground shadows, broken-axis bootstrap CI, subspace projection geometry, streaming shift alarms, entropy contours, Morandi t-SNE/UMAP embedding distributions & continuous latent manifolds, plus radar, bubble/Pareto frontiers, hero+hatched bars, diverging ablation bars, error bands, heatmaps; `--academic`, `--more-academic`, `--embeddings`, `--neural-geometry`, `--all`), run via `uv run --with matplotlib --with numpy`, and export `.pdf`/`.svg`/`.png`.
     - **Pastel SVG pipelines & 3D tensor cubes**: build programmatically with [scripts/kaiming_diagram_kit.py](./scripts/kaiming_diagram_kit.py) (v2) and run via `uv run --with resvg-py` so a `2×` `.png` is rasterized automatically alongside the `.svg`.
     - **LaTeX-native TikZ, tables & pseudocode**: adapt [templates/tikz_diagram.tex](./templates/tikz_diagram.tex), [templates/ablation_subtable.tex](./templates/ablation_subtable.tex), [templates/results_delta_table.tex](./templates/results_delta_table.tex), and [templates/algorithm_pytorch.tex](./templates/algorithm_pytorch.tex).
   - Run the **Mandatory 5-Point Visual Self-Critique Loop** (inspect the rendered `.png` via `read_file`, fix collisions/alignment/hierarchy, and re-render until crisp).
4. **Write & Audit (Mode 4)**:
   - Draft with the 4-beat Introduction cadence and 5-sentence Abstract rule.
   - Run the **De-Hyping Dictionary** pass (English or Chinese) to strip marketing fluff.
   - Run the **8-Point Kaiming Adversarial Review** and verify every claim maps to controlled evidence.

---

## Hard Quality Guardrails

- **Never invent experimental numbers** when drafting tables, plots, or claims; clearly mark placeholders (`XX.X`) or label synthetic illustrative curves explicitly when real data is not yet provided.
- **Clarify or flag `[TBD]` instead of guessing**: If essential context (strongest contemporaneous baseline, observed failure mode, or compute budget) is missing, either ask 2–3 targeted questions upfront or deliver a structured first pass with explicit `[TBD]` slots.
- **Never endorse "Module A + B + C" incremental patching** without first challenging the user to simplify to the single highest-leverage mechanism (calibrated by Scope & Calibration above).
- **Never output vertical lines (`|`) in LaTeX tables**, default Matplotlib rainbow colormaps, or top/right plot spines.
- **Always run the Visual Self-Critique Loop**: rasterize every generated SVG to PNG (`uv run --with resvg-py`) and visually inspect every `.png` plot/diagram via `read_file` to verify zero label overlaps, crisp alignment, balanced whitespace, and print-width legibility before finishing.
