<div align="center">

<img src="./assets/hero-banner.svg" alt="researcher-taste — First-Principles ML/AI Research Skill inspired by Kaiming He" width="100%" />

<p>
  <a href="./LICENSE"><img src="https://img.shields.io/badge/License-MIT-2D3748.svg?style=flat-square" alt="License: MIT" /></a>
  <img src="https://img.shields.io/badge/Agent_Skill-SKILL.md-C44E52.svg?style=flat-square" alt="Agent Skill" />
  <img src="https://img.shields.io/badge/Research_Modes-4_On--Demand-2B6CB0.svg?style=flat-square" alt="4 Research Modes" />
  <img src="https://img.shields.io/badge/Python-3.9%2B-2A9D8F.svg?style=flat-square" alt="Python 3.9+" />
  <img src="https://img.shields.io/badge/Methodology-Kaiming_He_(2009–2026)-B45309.svg?style=flat-square" alt="Methodology: Kaiming He" />
</p>

<p>
  <b>English</b> · <a href="./README_zh.md">简体中文</a>
</p>

<p>
  An agent skill that teaches AI coding &amp; research assistants to think, ablate, visualize, and write like a first-principles ML researcher — modeled on 17 years of <b>Kaiming He</b>’s landmark papers.
</p>

</div>

---

## Why `researcher-taste`?

Most AI research assistants default to incremental patching: proposing *"Module A + Module B + Module C"*, filling drafts with marketing fluff (*"novel, unprecedented, seamlessly integrates"*), and producing cluttered rainbow plots.

`researcher-taste` replaces those defaults with disciplined scientific habits:

- **Problem reframing before architecture.** Expose a false consensus with a 2-curve diagnostic or map contemporaneous peers onto a 2-axis trade-off plane before writing a single extra module.
- **Experiments as laboratory physics.** Lock one gray-highlighted default anchor, vary one factor per subtable, sweep continuous regimes and scaling axes, and report failures honestly.
- **High signal-to-ink visuals & zero-hype prose.** Ship publication-grade Matplotlib primitives, symmetric vector diagrams, `booktabs` ablation grids, ~15-line PyTorch pseudocode, and a bilingual de-hyping dictionary.

> **Scope & Calibration (Anti-Dogmatism):** Built primarily for empirical ML, CV, representation learning, and generative modeling. For systems, hardware-kernel, or theory papers, it preserves first-principles diagnostics, fair controls, and zero-hype prose without dogmatically forcing a 15-line algorithm. For routine sentence-level grammar edits, use a lightweight copyeditor instead.

---

## The Six Kaiming Moves (2009–2026)

Every operator in Mode 1 is grounded in how Kaiming He framed problems **relative to contemporaneous work** (see the full Chinese deep-dive dossier in [`research/kaiming-he-analysis.md`](./research/kaiming-he-analysis.md)):

| Move | Core Operator | Classic Example vs. Contemporaneous Peers | Minimal Intervention |
| :--- | :--- | :--- | :--- |
| **1. Myth-Killing Diagnostic** | Falsify a widely repeated explanation with 1 plot before proposing a fix. | **ResNet** *(2015)* vs. Highway Networks (added LSTM-like gates without diagnosing why deep plain nets fail). | Plot train vs. test error (20 vs. 56 layers) to rule out overfitting → parameter-free `F(x) + x`. |
| **2. Conceptual Unification** | Map scattered tricks onto a 2-axis trade-off plane to expose the empty quadrant. | **MoCo** *(2019)* vs. SimCLR (large TPU batches) & Memory Bank (stale dataset features). | Reframe as *Dynamic Dictionary Look-up* (**Large × Consistent**) → Queue + Momentum Encoder. |
| **3. Cross-Domain Gap Decomposition** | Refuse literal translation; list 2–3 physical/signal gaps between domains. | **MAE** *(2021)* vs. BEiT (ported BERT’s discrete dVAE tokenizer directly to images). | Address spatial redundancy & pixel semantics → **75%** masking + asymmetric visible-only encoder (3×+ faster). |
| **4. Peeling the Onion** | Strip a bloated SOTA pipeline back layer by layer until performance breaks. | **Deconstructing DDM / JiT** *(2024–2025)* vs. latent VAE + noise-prediction dogma. | Return to classical DAE & manifold hypothesis → plain ViT predicting clean `x` on raw pixels. |
| **5. Surgical Decoupling** | Separate two sub-problems accidentally entangled by legacy design choices. | **Mask R-CNN** *(2017)* vs. FCIS (coupled classification/mask competition & quantized RoIPool). | Per-class binary sigmoid FCN + quantization-free bilinear **RoIAlign**. |
| **6. Deliberately Plain Baseline** | Keep the carrier simple so gains are indisputably attributed to the insight. | **Focal Loss / RetinaNet** *(2017)* vs. complex two-stage detectors. | Simple one-stage baseline + `(1 - p_t)^γ` modulation proves **class imbalance** was the bottleneck. |

---

## Visual & Template Showcase (Two Presets: `cvpr-pastel` + `kaiming-minimal`)

Mode 3 ships a **multi-engine visual stack** supporting both **modern CVPR 2025–2026 editorial pastel pipelines** and **classic Kaiming ultra-minimalist diagnostics**, backed by a **mandatory 5-point visual self-critique loop** (`Generate → Rasterize SVG via resvg_py → Inspect PNG → Fix & Re-render`):

<p align="center">
  <img src="./assets/showcase_cvpr_architecture.png" alt="CVPR Pastel Preset — Layer-Wise Geometric Injection Architecture generated by kaiming_diagram_kit.py v2" width="100%" /><br/>
  <sub><b><code>cvpr-pastel</code> Architecture Engine (<code>kaiming_diagram_kit.py --cvpr</code>)</b> — Macaron pastel containers with deterministic soft shadows, gradient layer bars, pure-vector trainable/frozen/bulb/robot icons, smooth S-curve cross-layer injection arrows, ribbon transition arrow, and zoomed gate micro-circuit inset.</sub>
</p>

<p align="center">
  <img src="./assets/showcase_cvpr_plots.png" alt="CVPR Editorial 3-Panel Plot Showcase — Radar, Bubble Frontier, and Hero/Hatched Bars generated by kaiming_plot_kit.py v3" width="100%" /><br/>
  <sub><b><code>cvpr-pastel</code> Data Plots (<code>kaiming_plot_kit.py --cvpr</code>)</b> — (a) multi-benchmark radar chart with best-value callouts, (b) accuracy–latency bubble frontier with shaded optimal corner &amp; curved trajectory arrow, and (c) deep-navy hero bar + sky-blue baselines + hatched terracotta ablation bar. <i>(Illustrative data.)</i></sub>
</p>

<p align="center">
  <img src="./assets/showcase_data_gallery.png" alt="2x2 Publication-Grade Data Visualization Gallery generated by kaiming_plot_kit.py" width="100%" /><br/>
  <sub><b>2×2 Data Visualization Gallery (<code>kaiming_plot_kit.py --gallery</code>)</b> — (a) multi-seed error bands + zoom inset + auto tail labels, (b) log-FLOPs vs. accuracy scaling frontier, (c) single-factor ablation delta lollipop chart, and (d) block-structured cosine distance matrix with matched-height colorbar. <i>(Illustrative synthetic data.)</i></sub>
</p>

<p align="center">
  <img src="./assets/showcase_groupnorm_cubes.png" alt="GroupNorm 4-Cube 3D Isometric Tensor Slicing Diagram generated by kaiming_diagram_kit.py" width="100%" /><br/>
  <sub><b>3D Isometric Tensor Slicing (<code>kaiming_diagram_kit.py --demo</code>)</b> — GroupNorm Fig. 2-inspired 4-cube <code>(N, C, H, W)</code> diagram rendered from pure Python with painter’s-order shading and selective voxel slicing.</sub>
</p>

<p align="center">
  <img src="./assets/showcase_mae_architecture.png" alt="MAE Asymmetric Encoder-Decoder Architecture Diagram generated by kaiming_diagram_kit.py" width="100%" /><br/>
  <sub><b>Asymmetric Method Pipeline (<code>kaiming_diagram_kit.py --demo</code>)</b> — MAE Fig. 1-inspired architecture with hatched masked patches, visible-only token strips, symmetric encoder/decoder trapezoids, and detached pixel target routing.</sub>
</p>

<table>
  <tr>
    <th width="50%">Archetype 1 · Myth-Killer Diagnostic Plot</th>
    <th width="50%">Move 2 · 2-Axis Contemporaneous Positioning</th>
  </tr>
  <tr>
    <td align="center">
      <img src="./assets/archetype1_myth_killer.png" alt="Myth-Killer Diagnostic Plot — synthetic illustrative curves inspired by ResNet Fig. 1" width="100%" /><br/>
      <sub><code>kaiming_plot_kit.py --demo</code> (illustrative curves). No top/right spines, white-halo labels, crisp double-headed gap arrow.</sub>
    </td>
    <td align="center">
      <img src="./assets/positioning_2axis.png" alt="Move 2 Example: 2-Axis Contemporaneous Positioning Map for MoCo" width="100%" /><br/>
      <sub>Maps contemporaneous peers onto two orthogonal axes so the structurally empty target quadrant is self-evident.</sub>
    </td>
  </tr>
</table>

<details>
<summary><b>More Built-in Templates (<code>conceptual_side_by_side.svg</code>, <code>tikz_diagram.tex</code>, <code>ablation_subtable.tex</code>, <code>algorithm_pytorch.tex</code>)</b></summary>

- **[`templates/conceptual_side_by_side.svg`](./.agents/skills/researcher-taste/templates/conceptual_side_by_side.svg)** — Editable side-by-side paradigm comparison template with symmetric geometry and explicit `//` stop-grad arrows.
- **[`templates/tikz_diagram.tex`](./.agents/skills/researcher-taste/templates/tikz_diagram.tex)** — Standalone LaTeX/TikZ template (Residual Block + Stop-Grad Target) matching the exact skill color tokens.
- **[`templates/ablation_subtable.tex`](./.agents/skills/researcher-taste/templates/ablation_subtable.tex)** — `booktabs` + `subcaption` + `colortbl` compact 3-column ablation grid with zero vertical rules, scoped `\aboverulesep=0pt` / `\extrarowheight=1.5pt`, consistent tie-bolding, and `gray!10` (`[gray]{0.9}`) default anchor rows.
- **[`templates/algorithm_pytorch.tex`](./.agents/skills/researcher-taste/templates/algorithm_pytorch.tex)** — ~15-line MoCo-style PyTorch pseudocode with right-aligned comments and font-size-matched `\codehl{...}` highlighting for the 1–3 pivotal lines:

```python
q = f_q.forward(x_q)        # queries: NxC
k = f_k.forward(x_k)        # keys: NxC
k = k.detach()              # ← highlighted: no gradient to keys
...
f_k.params = m * f_k.params + (1 - m) * f_q.params  # ← momentum update
```

</details>

---

## Before & After: Generic LLM Output vs. `researcher-taste`

| Stage | Generic LLM Default | With `researcher-taste` |
| :--- | :--- | :--- |
| **Idea Framing** | *"We propose a novel X-Net combining 3 synergistic modules: adaptive attention, multi-scale fusion, and contrastive regularization."* | **Single bottleneck first:** *"Standard pooling silently quantizes coordinates twice (diagnostic Fig. 1). Decoupling classification from masks and replacing RoIPool with bilinear RoIAlign resolves the alignment loss with zero extra branches."* |
| **Ablation Table** | Binary `w/o A`, `w/o B`, `w/o C` rows on different training schedules. | **Single gray-highlighted default anchor**; continuous sweeps (ratio, depth, scale) with dual probes (`ft` vs. `lin`) + 3-beat takeaways (*Question → Pattern → Mechanism*). |
| **Introduction Prose** | *"With the booming success of deep learning, our pioneering, revolutionary method seamlessly outperforms all SOTA baselines by a remarkable margin!"* | *"Masked autoencoders have reshaped NLP, yet lag in vision. We identify three structural gaps—architecture, information density, and decoder role—and show that masking 75% of raw patches yields a 3× speedup and +X.X% under matched compute (Table 2)."* |
| **Visual Design** | Rainbow colormap, boxed legend covering curves, Excel-style gridlines, vertical table borders. | Muted academic palette, no top/right spines, direct curve labels, `booktabs` zero-vertical-rule grids, vector `.pdf` + `.svg` + 300-DPI `.png`. |

---

## Architecture (Progressive Disclosure)

Instead of dumping a giant wall of prompt text into context, `SKILL.md` loads **only** the reference guide, script, or template required for the current request:

<p align="center">
  <img src="./assets/workflow-architecture.svg" alt="researcher-taste Progressive Disclosure Architecture" width="100%" />
</p>

---

## Quick Start & Installation

### 1. Use directly in this repository
The skill lives at `.agents/skills/researcher-taste/`, which Antigravity and `.agents/skills`-compatible coding agents discover automatically when opening this workspace.

### 2. Install globally (available across all projects)

**macOS / Linux (`bash`):**
```bash
git clone https://github.com/INWLY/researcher-taste-skill.git
cd researcher-taste-skill

# Antigravity global skills directory
mkdir -p ~/.gemini/config/skills
rm -rf ~/.gemini/config/skills/researcher-taste
cp -r .agents/skills/researcher-taste ~/.gemini/config/skills/researcher-taste

# Universal ~/.agents/skills directory (Codex / Claude Code / Cursor-compatible)
mkdir -p ~/.agents/skills
rm -rf ~/.agents/skills/researcher-taste
cp -r .agents/skills/researcher-taste ~/.agents/skills/researcher-taste
```

**Windows (`PowerShell`):** *(clears any previous copy first to avoid `Copy-Item -Recurse` folder nesting)*
```powershell
git clone https://github.com/INWLY/researcher-taste-skill.git
cd researcher-taste-skill

# Antigravity global skills directory
$dest = "$env:USERPROFILE\.gemini\config\skills\researcher-taste"
New-Item -ItemType Directory -Force (Split-Path $dest) | Out-Null
Remove-Item -Recurse -Force $dest -ErrorAction SilentlyContinue
Copy-Item -Recurse .\.agents\skills\researcher-taste $dest

# Universal ~/.agents/skills directory
$dest2 = "$env:USERPROFILE\.agents\skills\researcher-taste"
New-Item -ItemType Directory -Force (Split-Path $dest2) | Out-Null
Remove-Item -Recurse -Force $dest2 -ErrorAction SilentlyContinue
Copy-Item -Recurse .\.agents\skills\researcher-taste $dest2
```

> Tip: You do **not** need to copy `research/` into your global skills directory — it is a human-readable background analysis kept separate to keep runtime context lightweight.

### 3. Run the plotting & diagram engines
```bash
# Data plots (v3: Myth-Killer + Sweet-Spot + 2x2 Data Gallery + 3-Panel CVPR Showcase):
uv run --with matplotlib --with numpy .agents/skills/researcher-taste/scripts/kaiming_plot_kit.py --all --outdir ./demo_figs

# Programmatic SVG diagram engine (v2: GroupNorm 3D cubes + MAE + CVPR Pastel Architecture -> SVG + 2x PNG):
uv run --with resvg-py .agents/skills/researcher-taste/scripts/kaiming_diagram_kit.py --demo --outdir ./demo_figs
```

---

## Example Prompts

- **Mode 1 · Problem Framing:** *"Use `researcher-taste` to critique this research idea, map it against 4 contemporaneous papers on a 2-axis plane, and design a Page-1 diagnostic plot."*
- **Mode 2 · Ablations:** *"Design a single-default ablation matrix (`E0`–`E5`) for this vision transformer pre-training setup, focusing on mechanism sweeps rather than binary toggles."*
- **Mode 3 · Visuals & LaTeX:** *"Plot these CSV results with `kaiming_plot_kit.py` (single-column CVPR width, direct labels, `.pdf` + `.png`) and write a matching 3-part caption."*
- **Mode 4 · Writing & Audit:** *"De-hype my Introduction using `researcher-taste`, output a reverse outline and claim-evidence map, then run the 8-point Kaiming adversarial review."*

---

## Repository Structure

```text
researcher-taste-skill/
├── README.md                                  # English overview & visual showcase
├── README_zh.md                               # Chinese overview & visual showcase
├── LICENSE                                    # MIT License
├── assets/                                    # README banners, architecture SVG & rendered showcase gallery
│   ├── hero-banner.svg
│   ├── workflow-architecture.svg
│   ├── showcase_cvpr_architecture.png / .svg  # CVPR pastel architecture (soft shadows, icons, S-curves, zoom inset)
│   ├── showcase_cvpr_plots.png                # 3-panel CVPR editorial plots (radar, bubble frontier, hero/hatched bars)
│   ├── showcase_data_gallery.png              # 2×2 data visualization gallery (error bands, Pareto, delta, matrix)
│   ├── showcase_groupnorm_cubes.png / .svg    # 3D isometric (N, C, H, W) tensor slicing showcase
│   ├── showcase_mae_architecture.png / .svg   # Asymmetric encoder–decoder architecture showcase
│   ├── archetype1_myth_killer.png
│   ├── archetype5_sweet_spot.png
│   └── positioning_2axis.png
├── research/
│   └── kaiming-he-analysis.md                 # Deep-dive analysis (8 landmark papers vs. peers, ZH)
└── .agents/skills/researcher-taste/           # Installable Agent Skill package
    ├── SKILL.md                               # Entry point, scope calibration & 4-mode router
    ├── references/
    │   ├── problem-formulation.md             # Six Kaiming Moves, 6-Line Worksheet & Taste Audit
    │   ├── ablation-and-experiments.md        # Single-default controls, scaling/transfer & 3-beat takeaways
    │   ├── visuals-and-tables.md              # Multi-engine matrix, design tokens & 5-point visual critique loop
    │   └── paper-writing.md                   # Section templates, EN/ZH de-hyping & 8-point referee audit
    ├── scripts/
    │   ├── kaiming_plot_kit.py                # v2 Matplotlib data plotting engine (PDF / SVG / 300-DPI PNG)
    │   └── kaiming_diagram_kit.py             # Programmatic SVG diagram engine (3D cubes, grids, trapezoids)
    └── templates/
        ├── conceptual_side_by_side.svg        # Archetype 2 symmetric paradigm-comparison diagram
        ├── tikz_diagram.tex                   # Standalone LaTeX/TikZ residual + stop-grad template
        ├── ablation_subtable.tex              # Archetype 4 booktabs + colortbl subtable grid
        └── algorithm_pytorch.tex              # Archetype 3 highlighted ~15-line PyTorch pseudocode
```

---

## Customization

Want to adapt `researcher-taste` to your own subfield (LLM Agents, 3D Vision, Robotics, AI for Science)? Add domain-specific contemporaneous case studies under `references/` and link them from the Mode 1 router in `SKILL.md`. Pull requests and issues are welcome.

---

## License

Released under the [MIT License](./LICENSE).
