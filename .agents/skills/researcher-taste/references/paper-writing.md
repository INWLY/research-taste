# Paper Writing & Adversarial Review (Kaiming Prose Style)

> **Core Thesis**: Write like an experimental physicist, not a marketer. Let sharp problem framing, crystalline logic, and clean numbers create excitement—never hype adjectives.

---

## 1. Structural Blueprints by Section

### Title (3 Proven Templates)
Keep titles short (4–10 words), memorable, and anchored to a single concept:
1. **Declarative Claim**: *"Masked Autoencoders Are Scalable Vision Learners"* / *"Image Generators are Generalist Vision Learners"*
2. **Core Mechanism + Domain**: *"Deep Residual Learning for Image Recognition"* / *"Momentum Contrast for Unsupervised Visual Representation Learning"*
3. **First-Principles Question / Return to Essence**: *"Back to Basics: Let Denoising Generative Models Denoise"* / *"Is Noise Conditioning Necessary for Denoising Generative Models?"*

### Abstract (5–6 Sentences, Zero Throat-Clearing)
Never open with *"With the rapid development of deep learning..."*. Start on Sentence 1 with the core proposition:
1. **S1 — Direct Statement**: State what you show or present and its core thesis.
2. **S2 — Mechanism in Plain Words**: Explain the idea in 1–2 sentences with minimal jargon.
3. **S3 — Structural Consequence**: Explain why this simple design unlocks a fundamental gain (speed, scaling, optimization, decoupling).
4. **S4 — Decisive Empirical Proof**: Give the headline numbers across standard benchmarks / transfer / scale.
5. **S5 — Concise Takeaway**: One calm sentence on broader implication or simplicity.

### Introduction (4-Beat Scientific Cadence)
- **Beat 1 (Sharp Problem / Tension)**: Open immediately with a concrete question, empirical anomaly, or structural gap. Anchor the reader to a real phenomenon.
- **Beat 2 (Root-Cause Diagnosis)**: Point to **Figure 1** (or a 3-point structural breakdown) to explain *why* existing approaches fail or misdiagnose the cause.
- **Beat 3 (Driven-by-Analysis Solution)**: Transition with *"Driven by this analysis, we present..."* or *"In this paper, we address this problem by..."*. State the minimal intervention clearly and explicitly note what complexity is **avoided**.
- **Beat 4 (Evidence & Emergent Properties)**: Summarize main results, scalability, transferability, and ablative insights. End cleanly—avoid bloated bulleted lists of 6 minor "contributions" unless truly distinct.

### Related Work (Conceptual Taxonomy, Not a Laundry List)
- **Do not** write *"Author A did X. Author B did Y. Author C did Z."*
- **Do** organize prior work by the **conceptual axes** you introduced (e.g., *End-to-end vs. Memory Bank*, *Discrete Tokenizer vs. Pixel Reconstruction*).
- Give generous, accurate credit to predecessors—especially close contemporaneous works—and pinpoint the **exact structural difference** rather than dismissing them.

### Method (Intuition → Formulation → Explicit Omissions)
1. **Intuition First**: Before any equation, give a 1–2 sentence geometric, statistical, or systems-level intuition.
2. **Clean Math & Notation**: Introduce the fewest symbols necessary; reuse them consistently across text, figures, and tables.
3. **Explicitly State What You Did NOT Do**: Include a short paragraph or sentences like *"Unlike prior work, we do not use X, Y, or Z."* This proves the gain isn't hidden in unmentioned tricks.
4. **Compact Algorithm / Architecture Summary**: Pair prose with a 15-line PyTorch-style `Algorithm 1` or symmetric diagram.

### Experiments & Discussion
- Open Section 4 with the **Default Setting / Implementation Details** (concise, reproducible) so every subsequent table can anchor to it.
- Lead with **Ablation / Main Properties** when the paper's contribution is a new principle or paradigm (like MAE, ResNet, MoCo), then present **System-Level Comparisons** and **Transfer Learning**.
- Include an honest **Discussion / Limitations** subsection that examines failure modes, unexpected behaviors, or open questions.

---

## 2. The De-Hyping Dictionary (Prose Guardrails)

Scrub every draft against this table. Replace marketing fluff with calm, precise scientific language:

| Avoid (Hype / Vague Fluff) | Prefer (Kaiming Scientific Prose) |
| :--- | :--- |
| *novel, brand-new, pioneering, revolutionary* | *simple, conceptually simple, straightforward, effective* |
| *unprecedented, dramatic, massive, remarkable* | *notable, substantial, consistent, +X.X% over baseline* |
| *seamlessly integrates, effortlessly bridges* | *naturally pairs with, decouples X from Y, operates directly on* |
| *plug-and-play miracle, silver bullet* | *general, drop-in replacement, requires no extra parameters* |
| *We propose a novel framework called X-Net consisting of three synergistic modules...* | *We present X, a simple approach based on [single core principle].* |
| *Clearly outperforms all existing SOTA methods by a large margin* | *Outperforms prior methods under comparable compute (Table 2), achieving X.X% (+Y.Y%).* |
| *With the booming success of deep learning in recent years...* | *[Delete entirely; start directly with the technical tension.]* |

### Chinese De-Hyping Dictionary (中文去浮夸词典)

When drafting Chinese proposals, theses, technical reports, or reviewing Chinese drafts, apply the exact same zero-hype discipline:

| 避免（浮夸 / 套话） | 推荐（冷静、克制的科学表达） |
| :--- | :--- |
| *随着深度学习/大模型的蓬勃发展……* | *[直接删除，第一句直切具体科学问题或经验异常。]* |
| *首次提出 / 颠覆性 / 革命性创新* | *本文提出一种简洁的…… / 从第一性原理出发，我们观察到……* |
| *无缝融合三大协同模块 / 端到端全能框架* | *将 X 与 Y 解耦 / 仅通过单一改动（公式 1）即可……* |
| *显著超越所有现有 SOTA / 取得压倒性优势* | *在同等算力与数据预算下，较基线提升 +X.X%（表 2）。* |
| *即插即用的完美方案 / 彻底解决了……* | *通用、零额外参数的组件 / 有效缓解了……（局限见第 X 节）。* |

### Preferred Scientific Verbs & Connectors
- **Observation**: *We observe that..., Empirically, Interestingly, Surprisingly, Notably*
- **Hypothesis & Causality**: *We hypothesize that..., Driven by this observation, This suggests that..., To test this hypothesis*
- **Design Restraint**: *By design, For simplicity, We intentionally avoid..., Without bells and whistles*
- **Honest Qualification**: *While this works well for X, we find that..., One limitation is...*

---

## 3. Sentence & Paragraph Flow Rules

1. **One Paragraph = One Message**: Put the topic claim in Sentence 1.
2. **Logical Chain**: Every paragraph and section must follow:
   `Observation → Hypothesis → Controlled Design → Evidence → Takeaway`
3. **Reverse Outlining**: After drafting a section, extract only the first sentence of each paragraph. Read them sequentially. If they do not read like a tight logical proof, restructure before polishing word choice.
4. **Hard Claim-Evidence Lock**: Every claim in the Abstract and Introduction must point to a specific Figure, Table, or Equation. If evidence is missing, **weaken or cut the claim**.

---

## 4. Kaiming-Style Adversarial Self-Review Checklist

Before finalizing any draft, run these 8 skeptical-reviewer questions:

1. **The Occam Test**: *If I delete half of the proposed components, does 80% of the gain remain?* If yes, simplify the method before submitting.
2. **The Attribution Test**: *Could the gain actually come from a stronger optimizer, longer schedule, better augmentation, or extra compute rather than the claimed insight?*
3. **The Figure 1 Test**: *If a reviewer reads ONLY the Abstract and Figure 1, do they immediately grasp both the problem and why the proposed solution makes sense?*
4. **The Contemporaneous Fairness Test**: *Did I position my work honestly against the strongest contemporaneous methods, or am I fighting a 3-year-old strawman?*
5. **The De-Hype Test**: *Are there any unquantified adjectives ("superior", "novel", "huge") that should be replaced with exact numbers or deleted?*
6. **The Control-Variable Test**: *In every ablation subtable, is only ONE factor changing relative to the gray default row?*
7. **The Transfer / Boundary Test**: *Did I show where the method scales, where it transfers, and honestly note where it breaks or saturates?*
8. **The Reproducibility Test**: *Can a competent graduate student re-implement the core mechanism from my Method section and Algorithm 1 in one afternoon?*

---

## 5. Output Contract

- **When drafting or rewriting a section**, return:
  1. **Reverse Outline** (1 topic sentence per paragraph showing the `Observation → Hypothesis → Design → Evidence → Takeaway` chain).
  2. **De-Hyped Revision** (clean English or Chinese prose matching the user's language, with key hype removals briefly noted).
  3. **Claim-Evidence Map** (`Claim | Target Fig/Table/Eq | Status: supported / needs evidence`).
- **When running an adversarial pre-submission review**, score or flag each of the **8 Kaiming Referee Questions** with concrete, line-anchored fixes prioritized by rejection risk (Major / Minor) rather than generic praise.
