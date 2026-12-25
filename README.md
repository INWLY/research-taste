<div align="center">

<img src="./assets/hero-banner.svg" width="100%" alt="research-taste — First-principles empirical ML/AI research skill" />

<p>
  <b>English</b> · <a href="./README_zh.md">简体中文</a>
  · <a href="#quick-start">Quick start</a>
  · <a href="https://github.com/INWLY/research-figure">Companion: research-figure</a>
  · <a href="./LICENSE">MIT</a>
</p>

</div>

Spot an anomaly, design a controlled experiment, audit raw CSV/JSONL runs, and write clear, zero-hype empirical papers.

**`research-taste`** fuses **Kaiming He's first-principles research methodology** with **Zhuang Liu Lab @ Princeton's [`writing-guide`](https://github.com/zlab-princeton-internal/writing-guide)** (CC BY 4.0).

> **Looking for publication figures, complex model diagrams, Matplotlib kits, or zero-vertical-rule LaTeX tables?** Plotting, diagrams, and table templates now live in our standalone companion repository **[`INWLY/research-figure`](https://github.com/INWLY/research-figure)** — both skills work independently or co-activate automatically when drafting an illustrated paper.

---

## Modes & Entry Points

Use [`research-taste`](./.agents/skills/research-taste/SKILL.md) for empirical ML, computer vision, representation learning, and generative modeling. Ask in English or Chinese and start at whichever mode matches your current decision:

| Mode | Starting point | Decision or artifact |
| :--- | :--- | :--- |
| **0 · Exploration** | Logs, surprises, or negative results | A falsifiable question, competing predictions, cheap test, and stopping rule |
| **1 · Problem framing** | A proposed contribution | Closest prior work, strongest counterexample, and remaining gap |
| **2 · Experiments** | A limited experiment budget | Matched controls, crossed interactions, core evidence, and failure cases |
| **D · Data analysis** | CSV or JSONL records | Standalone unit checks, exclusions, paired differences, uncertainty, and plots |
| **4 · Writing & review** | Draft, citations, appendix, or conflicting results | Reader-first prose, citation/layout hygiene, or prioritized adversarial review |
| **3 · Figures & tables** | Companion [`INWLY/research-figure`](https://github.com/INWLY/research-figure) | Vector PDFs, model architecture diagrams, LaTeX tables, and print checks |

**A synthetic example.** A branch gains 7 percentage points over the original baseline. Widening the baseline at equal FLOPs cuts that margin to 1 point. The branch gains 4 points by day and loses 11 at night. Under fixed within-group rates, the ranking reverses above 26.7% night traffic. Investigate the mix and validate on new cameras before claiming camera invariance.

---

## The Six Kaiming Moves (2009–2026)

Every operator in Mode 1 is grounded in how Kaiming He framed problems **relative to contemporaneous work** (see the full Chinese dossier in [`research/kaiming-he-analysis.md`](./research/kaiming-he-analysis.md)):

| Move | Core Operator | Classic Example vs. Contemporaneous Peers | Minimal Intervention |
| :--- | :--- | :--- | :--- |
| **1. Diagnostic** | Find a measurement on which explanations disagree. | **ResNet** and deeper plain networks | Higher training error challenges a generalization-gap-only account. |
| **2. Conceptual unification** | Propose axes and look for counterexamples. | **MoCo**, large batches, and memory banks | Compare dictionary size, feature consistency, and maintenance cost. |
| **3. Cross-Domain Gap Decomposition** | Refuse literal translation; list physical/signal gaps between domains. | **MAE** *(2021)* vs. BEiT | Spatial redundancy & pixel semantics → **75%** masking + asymmetric encoder. |
| **4. Peeling the Onion** | Strip a bloated pipeline layer by layer until performance breaks. | **Deconstructing DDM / JiT** *(2024–2025)* | Return to classical DAE & manifold hypothesis → predict clean `x` directly. |
| **5. Surgical Decoupling** | Separate two sub-problems accidentally entangled by legacy choices. | **Mask R-CNN** *(2017)* vs. FCIS | Per-class binary sigmoid FCN + quantization-free bilinear **RoIAlign**. |
| **6. Plain baseline** | Isolate the focal change on the simplest reasonable carrier. | **Focal Loss / RetinaNet** | Test downweighting easy examples in dense detection. |

<table>
  <tr>
    <th width="50%">Move 1 · Myth-Killer Diagnostic</th>
    <th width="50%">Move 2 · 2-Axis Contemporaneous Positioning</th>
  </tr>
  <tr>
    <td align="center">
      <img src="./assets/archetype1_myth_killer.png" alt="Myth-Killer Diagnostic Plot — synthetic illustrative curves inspired by ResNet Fig. 1" width="100%" /><br/>
      <sub>Illustrative curves: train vs. test error challenges an overfitting-only story.</sub>
    </td>
    <td align="center">
      <img src="./assets/positioning_2axis.png" alt="Move 2 Example: 2-Axis Contemporaneous Positioning Map for MoCo" width="100%" /><br/>
      <sub>Orthogonal axes expose candidate gaps — always verify against primary sources.</sub>
    </td>
  </tr>
</table>

---

## Writing Discipline (Kaiming Prose + Princeton zlab `writing-guide`)

Mode 4 (`references/writing-prose.md`, `review-checklist.md`, `latex-and-submission.md`) combines Kaiming He's zero-hype empirical voice with practical discipline from Zhuang Liu Lab @ Princeton's `writing-guide`:

- **Reader-first clarity**: Build a real conflict in the motivation; introduce at most one new term unless strictly necessary; state core contributions explicitly in 2–3 sentences; never overclaim.
- **Structure & length**: One point per paragraph (5–8 lines single-column / ≤14 lines double-column); Abstract <18 lines; no method details in Introduction; Related Work before Conclusion by default (2–4 `\paragraph{}` blocks); no `\subsubsection` or lone subsections; Conclusion goes beyond the Abstract; show concrete failure cases and explicit limitations.
- **Language & formatting**: Cut filler, ban hype (`novel`, `pivotal`, `delve`, `underscore`) and contractions, consistent simple present tense, sentence-case headings/labels, minimal dashes, sensible precision (`81.2%` not `81.23%`), and bilingual EN/ZH de-hyping tables.
- **Layout, citations & appendix**: Remove widow lines (`microtype`), verify every reference (prefer published `@inproceedings` with 4-letter venues, drop page/volume clutter, `\citet` vs. `\citep`), keep Appendix at main-body quality (`\section*{\Large Appendix}`), and include ready-to-use LaTeX preamble macros (`\method`, soft MAE `hyperref` colors, `\commentsfalse`).

| Stage | Generic LLM Default | With `research-taste` |
| :--- | :--- | :--- |
| **Idea Framing** | *"We propose a novel X-Net combining 3 synergistic modules."* | **Single bottleneck first:** isolate the failure with a controlled diagnostic before adding structure. |
| **Ablation** | Changing training recipes between variants. | Match recipes for local contrasts; cross all four cells for interactions; keep core evidence dominant. |
| **Writing** | *"Sample selection speeds up learning."* | *"Training took 7 h instead of 10 h in this run. Scoring took a further 5 h (12 h total). Reuse remains untested."* |

---

## Architecture

Each request loads only the guide needed, while handing off figure/diagram/table creation to the standalone companion repository **[`INWLY/research-figure`](https://github.com/INWLY/research-figure)**:

<p align="center">
  <img src="./assets/workflow-architecture.svg" alt="Two-skill architecture: research-taste and research-figure" width="100%" />
</p>

---

## Quick start

### 1. Install `research-taste` (and optionally `research-figure`)

**macOS / Linux (`bash`):**
```bash
git clone https://github.com/INWLY/research-taste.git
cd research-taste

mkdir -p ~/.gemini/config/skills ~/.agents/skills
rm -rf ~/.gemini/config/skills/research-taste ~/.agents/skills/research-taste
cp -r .agents/skills/research-taste ~/.gemini/config/skills/research-taste
cp -r .agents/skills/research-taste ~/.agents/skills/research-taste
```

**Windows (`PowerShell`):**
```powershell
git clone https://github.com/INWLY/research-taste.git
cd research-taste

foreach ($base in @("$env:USERPROFILE\.gemini\config\skills", "$env:USERPROFILE\.agents\skills")) {
  $dest = Join-Path $base "research-taste"
  New-Item -ItemType Directory -Force $base | Out-Null
  Remove-Item -Recurse -Force $dest -ErrorAction SilentlyContinue
  Copy-Item -Recurse .\.agents\skills\research-taste $dest
}
```

For publication figures, complex architecture diagrams, and LaTeX tables, also install **[`INWLY/research-figure`](https://github.com/INWLY/research-figure)**.

> Tip: `research/` is a human-readable background dossier — you do not need to copy it into global skill directories.

### 2. Audit runs and reproduce a paired figure (100% standalone)

Run from the repository root with a fresh output directory. The [synthetic fixture](./tests/fixtures/runs.csv) has three complete pairs (+2, −1, +1 pp; mean +0.67 pp, sample SD 1.53 pp), one failure, and two unpaired records.

```sh
uv run --with matplotlib --with numpy .agents/skills/research-taste/scripts/paired_runs.py tests/fixtures/runs.csv --baseline Base --method Ours --metric acc --step 100 --split test --direction higher --plot --outdir demo_figs/paired
uv run --with matplotlib --with numpy python -m unittest discover -s tests -v
```

Omit `--plot` to run strictly on the Python standard library. Inspect `audit.csv`, `pairs.csv`, and `summary.json` for full traceability. See [`references/data-analysis.md`](./.agents/skills/research-taste/references/data-analysis.md) and [`tests/behavior.md`](./tests/behavior.md).

---

## Example Prompts

- **Mode 0 · Discovery:** *"Use these failure logs to find one question worth pursuing. Give a no-training check and a reason to stop."*
- **Mode 1 · Problem framing:** *"Find the closest prior answer and the remaining testable difference."*
- **Mode 2 · Ablations:** *"Design a matched single-default ablation matrix (`E0`–`E5`) focused on mechanism sweeps and failure cases."*
- **Mode D · Data audit:** *"Compare methods within dataset and seed. Flag duplicates, failures, and missing partners, then plot the paired differences."*
- **Mode 4 · Writing & audit:** *"Review my paper against `research-taste`: de-hype claims, check paragraph structure, citations, and appendix rules, and flag anything missing."*

---

## Repository Structure

```text
research-taste/
├── README.md                                  # English overview
├── README_zh.md                               # Chinese overview
├── LICENSE                                    # MIT License
├── assets/
│   ├── hero-banner.svg
│   ├── workflow-architecture.svg
│   ├── archetype1_myth_killer.png
│   └── positioning_2axis.png
├── tests/
│   ├── fixtures/runs.csv
│   ├── behavior.md                            # Manual research judgment evaluation cases
│   └── test_evidence.py                       # Standalone paired_runs.py regression tests
├── research/
│   └── kaiming-he-analysis.md                 # Deep-dive dossier (8 landmark papers vs. peers, ZH)
└── .agents/skills/research-taste/           # Installable Agent Skill package
    ├── SKILL.md                               # Slim router (Modes 0, 1, 2, D, 4a–4c) + research-figure handoff
    ├── references/
    │   ├── exploration.md                     # From anomalies to falsifiable questions
    │   ├── problem-formulation.md             # Prior work, counterexamples & Six Kaiming Moves
    │   ├── ablation-and-experiments.md        # Controls, interactions, budget & failure cases
    │   ├── data-analysis.md                   # Analysis design & paired_runs.py schema
    │   ├── writing-prose.md                   # Story selection, structure & EN/ZH de-hyping
    │   ├── review-checklist.md                # 8 Kaiming referee checks & claim alignment
    │   └── latex-and-submission.md            # BibTeX, appendix, layout & preamble snippet
    └── scripts/
        └── paired_runs.py                     # Standalone CSV/JSONL audit & paired plots
```

---

## Acknowledgements & Attribution

- Research methodology inspired by **Kaiming He**'s landmark papers (2009–2026); see [`research/kaiming-he-analysis.md`](./research/kaiming-he-analysis.md).
- Paper writing, structure, citation, appendix, layout, and submission standards adapted in part from **Zhuang Liu Lab @ Princeton University**: [`zlab-princeton-internal/writing-guide`](https://github.com/zlab-princeton-internal/writing-guide) (CC BY 4.0).
- Companion figure, architecture diagram, and LaTeX table skill: **[`INWLY/research-figure`](https://github.com/INWLY/research-figure)**.

## License

Released under the [MIT License](./LICENSE).
