# Problem Discovery & Formulation (Kaiming Moves)

Use [exploration](exploration.md) for raw observations. For an existing idea, first state who would change a decision and why. The historical cases below illustrate tactics. Verify primary sources before citing specifics.

---

## 1. The Six Kaiming Moves (Cognitive Operators)

Choose the move that best distinguishes explanations. Skip any move that would manufacture a story or erase an important constraint.

### Move 1: Myth-Killing Diagnostic (证伪归因)
- **Trigger**: The field accepts a folk explanation for a failure mode ("deep nets overfit", "one-stage detectors are architecturally weaker", "diffusion needs noise conditioning", "pixel-space prediction can't scale").
- **Action**: Design a controlled comparison that could falsify the popular explanation. Specify what outcome would preserve it.
- **Classic Case — ResNet (2015) vs. Highway Networks**:
  - *Diagnostic*: Higher training error in the deeper plain network challenges an explanation based solely on a generalization gap. Inspect optimization, training protocol and gradients separately. A residual parameterization is a testable response.
- **Prompt to ask yourself**: *"What widely repeated belief in my subfield has never been cleanly isolated by a 2-curve diagnostic?"*

### Move 2: Conceptual Unification (统一抽象与建坐标系)
- **Trigger**: A subfield is fragmented into incompatible tricks, heuristics, or compute-heavy brute force.
- **Action**: Choose an abstraction and test whether it explains the nearest competing methods.
- **Example — MoCo**: Separate dictionary size from consistency across encoder updates. Compare the cost of increasing batch size, reusing older keys, or combining a queue with a momentum encoder.
- **Test the map**: Would the purported gap survive a different axis, a hybrid or a stronger baseline?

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
  - Study class imbalance using matched loss comparisons within a detector. Cross-architecture leaderboard differences alone cannot isolate the cause.

---

## 2. Prior-work checks and idea brief

For positioning, find the nearest method by mechanism and a strong competitor under comparable resources. Search alternative names for the same intervention, contemporary work and contradictory findings. Check primary methods, tables and dates. Distinguish what was available at the time from later work. Cite each material comparison. If restricted to supplied papers, bound novelty statements to that set.

Try to find a paper that already answers the question. State what remains unresolved after giving it the strongest fair interpretation. If nothing remains, recommend replication, a boundary test or stopping. A two-axis map is optional. Define axes independently of the proposed method, allow overlap and unknown cells, and source each placement. Empty cells are hypotheses, never proof of novelty.

Use this six-line worksheet when a compact brief helps.

1. Decision and population affected.
2. Observed anomaly, source and strongest comparator.
3. Competing explanations with distinct observable predictions.
4. Closest prior answer and remaining uncertainty.
5. Cheapest diagnostic, fixed controls, budget and stopping rule.
6. Smallest justified intervention or reason to defer one.

---

## 3. Research Taste Audit (Red Flags)

Use these patterns to choose counterexamples or controls.

| Anti-Pattern | Symptom | Kaiming Reframe |
| :--- | :--- | :--- |
| **Module Soup ("A + B + C")** | Adding 3 loosely connected attention/fusion blocks that each give +0.3%. | Strip back to the single highest-leverage mechanism; find the unifying reason why it works. |
| **Solution Looking for a Problem** | "Can we apply [Trending Technique X] to [Task Y]?" | Ask first: *What fundamental bottleneck in Task Y does X uniquely dissolve—and what fails if we port X naively?* |
| **Over-Complicated Motivation** | Needs 2 pages of convoluted math to justify an ad-hoc heuristic. | Replace post-hoc theory with a sharp empirical diagnostic + clear physical/geometric intuition. |
| **Benchmark Overfitting** | Gains only appear on one dataset with heavy hyperparameter tuning. | Test transfer across tasks, scales, and plain baselines; if it doesn't transfer, suspect a fragile hack. |
| **SOTA-Chasing Without Insight** | Beats prior work by +0.4% using 4× compute and extra pre-training data. | Control compute and data strictly; show a **structural advantage** (e.g., 3× speed, cleaner scaling, or removing an entire component like a tokenizer/VAE). |

> **Calibration Note**: Distinguish ad-hoc *Module Soup* from genuinely necessary *systems/hardware co-design* (e.g., kernel fusion, distributed scheduling). When systems complexity is the core contribution, audit whether every component solves a profiled bottleneck rather than forcing an artificial 15-line reduction.

---

## 4. Return a decision

Lead with the verdict and decisive evidence. Identify any missing fact that could reverse it. For a Figure 1 proposal, give the comparison, axes, units, rival predictions and result that would overturn the preferred interpretation. Never draw anticipated results as measurements.
