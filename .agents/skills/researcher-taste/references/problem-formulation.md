# Problem Discovery & Formulation (Kaiming Moves)

> **Core Thesis**: Great research rarely wins by adding +0.5% to an existing crowded pipeline. It wins by looking at the exact same public facts as everyone else, exposing a hidden false assumption, and reframing the problem with minimal, first-principles abstraction.

---

## 1. The Six Kaiming Moves (Cognitive Operators)

When starting a new project, diagnosing a stuck direction, or evaluating an idea, run the candidate through these six operators. Strong papers usually execute **1–2 moves cleanly**, not all six at once.

### Move 1: Myth-Killing Diagnostic (证伪归因)
- **Trigger**: The field accepts a folk explanation for a failure mode ("deep nets overfit", "one-stage detectors are architecturally weaker", "diffusion needs noise conditioning", "pixel-space prediction can't scale").
- **Action**: Design the smallest possible controlled experiment (1 plot, 2–4 curves) that isolates and falsifies the popular explanation.
- **Classic Case — ResNet (2015) vs. Highway Networks**:
  - *Contemporaneous work*: Highway Networks added LSTM-like learned gates $T(x)$ without diagnosing why deep plain nets fail.
  - *Kaiming's Move*: Plot 20-layer vs. 56-layer plain networks on CIFAR-10 showing **higher training error** (Figure 1). Overfitting is ruled out in 3 seconds; BN rules out vanishing gradients. The true enemy is **optimization degradation**. Once correctly named, the fix becomes obvious: parameter-free identity shortcut $\mathcal{F}(x) + x$.
- **Prompt to ask yourself**: *"What widely repeated belief in my subfield has never been cleanly isolated by a 2-curve diagnostic?"*

### Move 2: Conceptual Unification (统一抽象与建坐标系)
- **Trigger**: A subfield is fragmented into incompatible tricks, heuristics, or compute-heavy brute force.
- **Action**: Find a domain-general, physical, or computer-science abstraction (e.g., *dynamic dictionary look-up*, *average velocity field*) and place all prior works onto a 2-axis trade-off plane.
- **Classic Case — MoCo (2019) vs. SimCLR & Memory Bank**:
  - *Contemporaneous work*: SimCLR relied on massive TPU batch sizes (4096–8192) for negatives; Memory Bank stored the whole dataset but suffered from stale keys.
  - *Kaiming's Move*: Reframe contrastive learning as **Dictionary Look-up** requiring two properties: **Large** and **Consistent**.
    - End-to-end (SimCLR): Consistent, small (bound by batch size).
    - Memory Bank: Large, inconsistent (stale encoders).
    - **MoCo**: Queue (Large) + Momentum Encoder (Consistent) — occupies the structurally empty quadrant.
- **Prompt to ask yourself**: *"Can I map all 5 competing SOTA papers into a 2×2 table of fundamental properties where my method is the inevitable missing quadrant?"*

### Move 3: Cross-Domain Gap Decomposition (跨范式鸿沟拆解)
- **Trigger**: A paradigm dominates Domain A (e.g., BERT/LLM in NLP), and people try to mechanically port its components to Domain B (CV, 3D, Robotics, Bio).
- **Action**: **Refuse literal translation.** List the 2–3 first-principles differences in signal physics, information density, architecture, or supervision between A and B. Let each difference dictate one structural change.
- **Classic Case — MAE (2021) vs. BEiT**:
  - *Contemporaneous work*: BEiT copied BERT piece-by-piece (discrete dVAE tokenizer + ~40% block masking).
  - *Kaiming's Move*: Identify 3 first-principles gaps between text and images:
    1. *Architecture*: ViT removes CNN grid constraints, enabling masked tokens to be dropped entirely.
    2. *Information density*: Language is high-density human signal; images have massive spatial redundancy → mask **75%**, not 15%.
    3. *Decoder semantics*: Predicting words is semantic; predicting pixels is low-level → decouple heavy visible-only encoder from lightweight pixel decoder.
  - *Result*: No tokenizer, 3×+ faster pre-training, stronger scaling.

### Move 4: Peeling the Onion / Deconstruction (剥洋葱解构)
- **Trigger**: Modern SOTA pipelines have accumulated 10+ historical bells and whistles, and nobody knows what actually matters anymore.
- **Action**: Start from the complex SOTA and systematically **strip away components one by one** until performance collapses. Document the exact trajectory.
- **Classic Case — Deconstructing DDM (2024) & JiT / Back to Basics (2025)**:
  - Stripped modern Denoising Diffusion Models step-by-step back toward classical Denoising Autoencoders (DAE) to reveal what drives representation learning.
  - Questioned latent VAEs + noise prediction ($\epsilon$-prediction) via the **Manifold Hypothesis**: clean data lies on a low-dimensional manifold while noise fills the high-dimensional ambient space → predicting clean $x$ directly on raw pixel patches works with a plain ViT (*Just image Transformers*).

### Move 5: Surgical Decoupling (外科手术式解耦)
- **Trigger**: Two distinct sub-problems or constraints are accidentally entangled by legacy design choices.
- **Action**: Separate them with the smallest mathematical or architectural cut.
- **Classic Case — Mask R-CNN (2017) vs. FCIS**:
  - *Contemporaneous work*: FCIS coupled class competition and mask prediction via position-sensitive score maps; RoIPool silently quantized coordinates twice.
  - *Kaiming's Move*: (1) Decouple classification from mask prediction (per-class binary sigmoid FCN, no inter-class softmax competition); (2) Eliminate quantization via bilinear **RoIAlign**.

### Move 6: Deliberately Plain Baseline (故意朴素的载体)
- **Trigger**: You propose a new loss, objective, or principle, and want to prove the gain comes from your insight—not engineering hacks.
- **Action**: Intentionally strip tricks from the backbone/architecture and pair your single new idea with the simplest reasonable baseline.
- **Classic Case — Focal Loss / RetinaNet (2017) & JiT (2025)**:
  - RetinaNet was explicitly designed to be "simple and unoptimized" so that beating complex two-stage detectors would indisputably prove that **class imbalance** (not architecture) was the bottleneck.

---

## 2. Idea Formulation Worksheet

Before running large experiments or drafting a paper, fill out this exact 6-line brief. If any line is vague or bloated, the problem is not yet sharp enough.

```markdown
1. Conventional Wisdom / Status Quo:
   [What does the community currently assume or do by default?]
2. Sharp Contradiction / Failure Observation:
   [What concrete empirical anomaly or structural tension exposes a crack in #1?]
3. Falsification / Diagnostic Test (Figure 1 candidate):
   [What 1-plot experiment proves our diagnosis and rules out alternative explanations?]
4. Contemporaneous Positioning (2-Axis Map):
   [Axis X vs. Axis Y — where do the top 3–5 contemporaneous works sit, and what quadrant is empty?]
5. Minimal Intervention (Occam's Razor):
   [What is the SINGLE cleanest change—expressible in 1 equation or <=15 lines of code—that resolves #2?]
6. Deliberately Omitted Complexity:
   [What popular tricks/modules are we explicitly NOT using, to keep the attribution clean?]
```

---

## 3. Research Taste Audit (Red Flags)

Reject or reframe an idea immediately if it exhibits these anti-patterns:

| Anti-Pattern | Symptom | Kaiming Reframe |
| :--- | :--- | :--- |
| **Module Soup ("A + B + C")** | Adding 3 loosely connected attention/fusion blocks that each give +0.3%. | Strip back to the single highest-leverage mechanism; find the unifying reason why it works. |
| **Solution Looking for a Problem** | "Can we apply [Trending Technique X] to [Task Y]?" | Ask first: *What fundamental bottleneck in Task Y does X uniquely dissolve—and what fails if we port X naively?* |
| **Over-Complicated Motivation** | Needs 2 pages of convoluted math to justify an ad-hoc heuristic. | Replace post-hoc theory with a sharp empirical diagnostic + clear physical/geometric intuition. |
| **Benchmark Overfitting** | Gains only appear on one dataset with heavy hyperparameter tuning. | Test transfer across tasks, scales, and plain baselines; if it doesn't transfer, suspect a fragile hack. |
| **SOTA-Chasing Without Insight** | Beats prior work by +0.4% using 4× compute and extra pre-training data. | Control compute and data strictly; show a **structural advantage** (e.g., 3× speed, cleaner scaling, or removing an entire component like a tokenizer/VAE). |

> **Calibration Note**: Distinguish ad-hoc *Module Soup* from genuinely necessary *systems/hardware co-design* (e.g., kernel fusion, distributed scheduling). When systems complexity is the core contribution, audit whether every component solves a profiled bottleneck rather than forcing an artificial 15-line reduction.

---

## 4. Input Check & Output Contract

- **Before critiquing a vague idea**, check whether the user has provided: (1) target task/benchmark, (2) strongest contemporaneous baseline, and (3) concrete empirical failure or bottleneck. If missing, ask up to 3 concise clarifying questions *or* deliver a first-pass diagnosis with explicit `[TBD]` markers.
- **Standard Deliverable Structure**:
  1. **Selected Kaiming Move(s)** (1–2 best-fit operators and why).
  2. **Completed 6-Line Idea Worksheet** (concise, zero hype, `[TBD]` where unverified).
  3. **Contemporaneous 2-Axis Map** (3–5 peers placed on two orthogonal axes showing the structural gap).
  4. **Page-1 Diagnostic Experiment Spec** (exact 2–4 curves to run *before* building the full system).
  5. **Taste Audit Verdict** (flag any red flags and suggest the sharpest simplification).
