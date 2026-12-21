# Visuals, Figures, Tables & Pseudocode (Kaiming Aesthetic)

> **Core Thesis**: Figures and tables are not decorations added the night before a deadline. They are **primary cognitive instruments** engineered for maximum signal-to-ink ratio, architectural symmetry, and instant comprehension.

---

## 1. The Five Visual Archetypes

Every figure or table you design should deliberately map to one of these five proven archetypes:

### Archetype 1: The Myth-Killer Diagnostic Plot (Page 1–2)
- **Examples**: ResNet Fig 1 (20 vs. 56 layers train/test error); GroupNorm Fig 1 (error vs. batch size); Focal Loss Fig 1 (loss vs. $p_t$).
- **Purpose**: Convince the reader of the core problem in 3 seconds, before they read Section 2.
- **Design Rules**:
  - 2 to 4 curves maximum.
  - Pair semantic styles cleanly: e.g., **thin/dashed** for training error, **thick/solid** for validation error, matching colors per model.
  - **Direct inline curve labels** placed right next to the curves (avoid clunky boxed legends covering data).
  - Clean horizontal gridlines (`alpha=0.45`, dashed, `#CBD5E0`), **no top or right spines**.
  - Annotate the key gap with a subtle double-headed arrow and concise delta (e.g., `+10.6%` or `higher training error`).

### Archetype 2: Side-by-Side Conceptual Diagram
- **Examples**: GroupNorm Fig 2 (4 cubes comparing BN/LN/IN/GN); MoCo Fig 2 (3 contrastive mechanisms side-by-side); MAE Fig 1 (asymmetric encoder-decoder).
- **Purpose**: Show *structural* difference at a glance using geometric symmetry.
- **Design Rules**:
  - Put competing paradigms and yours **side by side in the same visual grammar** (identical block widths, arrow weights, and color meanings).
  - Explicitly distinguish **gradient flow** (solid colored arrow) from **`stop-grad` / detached flow** (dashed gray arrow or `//` break symbol).
  - Use **zero decorative flair**: no 3D shadows, no glossy gradients, no clip-art icons, no full-sentence text boxes. Every rectangle, shade, and arrow must carry mathematical meaning.
  - Prefer vector formats (**SVG / PDF / TikZ**).
  - Use template: [conceptual_side_by_side.svg](../templates/conceptual_side_by_side.svg).

### Archetype 3: Minimalist PyTorch-Style Pseudocode (`Algorithm 1`)
- **Examples**: MoCo Algorithm 1 (~15 lines); MeanFlow Algorithm 1.
- **Purpose**: Let the brevity of the algorithm act as irrefutable proof of conceptual simplicity.
- **Design Rules**:
  - Target **10–22 lines** of clean, idiomatic Python/PyTorch notation (`#` comments aligned neatly on the right in muted green/teal).
  - Bold keywords (`for`, `in`, `def`), monospace font, and highlight the 1–3 pivotal lines using the template's `escapeinside={(*@}{@*)}` + `\codehl{...}` helper (e.g., `stop_gradient`, momentum update, or loss modulation).
  - Use template: [algorithm_pytorch.tex](../templates/algorithm_pytorch.tex).

### Archetype 4: Compact Multi-Subtable Ablation Grid
- **Examples**: MAE Table 1 (6 subtables in a 2×3 grid); Mask R-CNN Table 2 (5 subtables).
- **Purpose**: Pack 4–6 tightly controlled single-variable experiments into half a page with effortless scannability.
- **Design Rules**:
  - Use `booktabs` (`\toprule`, `\midrule`, `\bottomrule`) — **strictly zero vertical lines** — with `\setlength{\aboverulesep}{0pt}\setlength{\belowrulesep}{0pt}` scoped inside `table*` so `\rowcolor` meets rules without white gaps.
  - Highlight the **default setting** row in soft gray (`\definecolor{baselinecolor}{gray}{.9}`) consistently across all subtables; use `\usepackage{colortbl}` if the conference template already loads `xcolor`.
  - State explicitly in the main caption: *"Default settings are marked in \colorbox{baselinecolor}{gray}."*
  - Bold the best number(s) or key highlighted column consistently; avoid bolding everything.
  - Align subtables on a neat grid using standard `subcaption` (`\begin{subtable}[t]{0.31\linewidth}` + `\hfill`) with short bold lead-in sub-captions.
  - Use template: [ablation_subtable.tex](../templates/ablation_subtable.tex).

### Archetype 5: Scaling Law / Sweet-Spot / Pareto Curve
- **Examples**: MAE masking-ratio U-curve (FT vs. Lin); RetinaNet speed-vs-AP Pareto frontier; JiT scaling curves.
- **Purpose**: Demonstrate predictable behavior across hyperparameters, scale, or compute-accuracy trade-offs.
- **Design Rules**:
  - Mark the default operating point with a distinct filled marker or star.
  - Use logarithmic x-axes cleanly when sweeping orders of magnitude (compute, queue size, batch size).
  - Keep aspect ratio compact (~4:3 or ~1.4:1 for single-column; ~2.5:1 for two-panel wide figures).

---

## 2. Visual Design Tokens (Single Source of Truth)

[kaiming_plot_kit.py](../scripts/kaiming_plot_kit.py) is the **Single Source of Truth** for all Matplotlib charts (palette, typography, `COL_WIDTH_SINGLE = 3.25`, `COL_WIDTH_DOUBLE = 6.875`, `GRID_ALPHA = 0.45`).

### Reusable Plotting Primitives & Invocation
- **Exported helpers**: `apply_kaiming_style()`, `style_axes()`, `direct_label()`, `annotate_gap()`, `mark_default_point()`, and `save_figure()` (outputs vector `.pdf` + `.svg` + 300-DPI `.png` by default).
- **Global-skill-safe import**: Resolve the skill's `scripts/` directory dynamically (`sys.path.insert(0, str(Path("<skill_dir>/scripts")))`) rather than assuming `kaiming_plot_kit.py` is in the project's working directory.
- **Recommended runner**: Use `uv run --with matplotlib --with numpy <script.py>` when the system `python` lacks dependencies or hits OS store aliases.

### Color Palette (Muted Academic, Colorblind-Conscious)
| Role | Hex | Usage |
| :--- | :--- | :--- |
| **Primary Highlight (Ours)** | `#C44E52` (Muted Crimson) or `#2B6CB0` (Deep Academic Blue) | Main proposed method or focal curve |
| **Primary Baseline** | `#2B6CB0` (if Ours is Crimson) or `#2A9D8F` (Teal) | Strongest contemporaneous competitor |
| **Secondary Baseline** | `#D97706` (Muted Amber) / `#6B46C1` (Muted Purple) | Additional reference lines |
| **Neutral / Weak Baseline** | `#718096` (Slate Gray) | Standard baseline, dashed reference, train curve |
| **Grid & Axes** | `#CBD5E0` (Grid), `#2D3748` (Axis text & spines) | Subtle structure that never competes with data |
| **Table Default Row Fill** | `#EBEBEB` (`gray!10` / `[gray]{0.9}`) | Default anchor configuration in all ablation tables |

### Hard Visual Anti-Patterns (Never Do These)
- Never use default Matplotlib `jet` / `rainbow` colormaps or saturated neon colors (`#FF0000`, `#00FF00`).
- Never leave top and right box spines on line/scatter plots.
- Never place tiny 5pt text that becomes illegible when scaled to a 2-column CVPR/NeurIPS PDF (`3.25 in` single column, `6.875 in` double column).
- Never draw a giant "pipeline diagram" with 40 boxes and arrows just to make a simple method look complicated—if your method is simple, **celebrate its simplicity visually**.
- Never use vertical rules (`|`) or double horizontal rules (`\hline\hline`) in LaTeX tables.

---

## 3. Caption Craft (Self-Contained Storytelling)

A busy reviewer reads **Title → Abstract → Figures & Captions** before reading body prose. Every caption should follow the 3-part rule:
1. **Bold Lead-in Summary**: `\textbf{Masking ratio.}` or `\textbf{Training and test error on CIFAR-10 with 20-layer and 56-layer plain networks.}`
2. **Key Takeaway in 1–2 Sentences**: State what the reader should notice immediately (*"A high masking ratio (75%) works well for both fine-tuning and linear probing."*).
3. **Reading Key**: Define line styles, shaded regions, or gray highlights cleanly (*"Default settings are marked in gray."*).

---

## 4. Output Contract (Visual Verification Required)

- **Matplotlib Plots**: Provide the runnable Python script importing `kaiming_plot_kit.py`, generate `.pdf`, `.svg`, and `.png` via `save_figure()`, **visually inspect the rendered `.png`** to verify zero label overlaps/truncation, and supply a 3-part LaTeX caption.
- **Conceptual Diagrams**: Generate a clean vector `.svg` (or TikZ) adapted from [conceptual_side_by_side.svg](../templates/conceptual_side_by_side.svg) and verify solid gradient arrows vs. dashed `stop-grad` (`//`) arrows are unambiguous. Because file-reading tools inspect raster images (`.png`) rather than rendered `.svg` markup, rasterize the SVG to PNG or preview it in a browser when a renderer is available; if no SVG rasterizer is installed, explicitly audit every `<rect>`/`<text>` coordinate and bounding box in the XML to ensure zero overlaps.
- **LaTeX Tables & Pseudocode**: Adapt [ablation_subtable.tex](../templates/ablation_subtable.tex) or [algorithm_pytorch.tex](../templates/algorithm_pytorch.tex), verify zero vertical lines (`|`) and zero invented numbers (`XX.X` for missing data), and list required preamble packages clearly.
