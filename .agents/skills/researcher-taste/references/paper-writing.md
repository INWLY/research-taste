# Paper Writing & Adversarial Review (Kaiming Prose Style)

## Deliver an illustrated paper by default

When drafting a manuscript, follow [paper figures](paper-figures.md) alongside this guide. Find evidence and make a first render before drafting around the results. Revise the claim when a plot exposes a contradiction. A figure plan, a caption alone or an empty figure environment is incomplete.

| Drafting scope | Work to carry out in this turn |
|---|---|
| Introduction | Make the problem visible with one observation, controlled counterexample or explicitly conceptual contrast. Place and cite it near the first claim. |
| Method | Trace the actual forward pass, render the architecture and enlarge the novel operation. Use the same names, symbols and train/test paths in equations and caption. |
| Experiments | Read the records, plot the decisive comparison with a boundary or exception, and connect it to representative outputs when available. Quantify what the reader sees. |
| Full paper | Integrate all applicable roles. Inspect the compiled or rendered manuscript, fix placement and include rerunnable figure sources. |

Keep the requested format. An abstract, a prose-only edit, a review or a short outline does not trigger a full illustration workflow.

## Select the story before polishing

Ask what a skeptical reader would decide differently. For ambiguous evidence, compare two plausible theses against the strongest counterexample. A boundary, negative result, measurement correction or cost trade-off may explain more than a new-method story. Choose the thesis that survives a fair comparator with the fewest unsupported assumptions.

| Evidence available | Defensible wording | Missing link |
|---|---|---|
| A single paired run | “In this run, X changed by …” | Stability across independent repetitions |
| Opposing subgroup effects | “The pooled result depends on the mixture” | Independent confirmation and common support |
| Lower training time with offline expense | “The training phase took less time” | Total cost, reuse assumptions and checkpoints for time to target |
| A more separated embedding | “This projection shows …” | Original-space probes and sensitivity to projection settings |

Build the opening around the reader's belief, the observation that challenges it, and the smallest change in belief warranted. Put adverse results where they affect interpretation. Test title, first figure and conclusion together. Would changing the baseline, counting all costs or removing a qualifier reverse the story?

Use the following patterns as options. For a measurement or negative-result paper, replace solution beats with the diagnostic, rejected explanations, scope and consequence. Respect length and format.

---

## 1. Build the argument

Before drafting a long section, write a provisional opening and the strongest fair reviewer objection. Find the result that answers the objection. If none does, let the objection shape the title and scope. Order the evidence by the questions a reader would ask next. Remove a paragraph if the next one follows just as well without it.

### Worked example with synthetic timings

An endpoint at 100k steps shows 80.0% in 10 h for a baseline and 80.1% in 7 h with offline scoring. Scoring takes 5 h. Each method ran once. The appealing claim “learns faster” requires learning curves at matched total cost. The decision that survives is whether reuse could repay the up-front work.

**Title** — When can sample scoring repay its cost?

**Opening** — “Scoring examples reduced the training phase by three hours in one run. Preparing those scores took five. At 100k steps, the first run therefore cost 12 h against 10 h for the baseline, with top-1 scores of 80.1% and 80.0%. If the same scores can be reused and run times hold, total cost would first favor scoring on the second run. Reuse and time to a target accuracy remain untested.”

**Figure 1** — Stack measured preparation and training times for the first run. In a separate panel show the conditional totals 5 + 7k and 10k hours for integer run counts k, marking k > 1 as projected. Include any contrary result at equal budget. Avoid fabricating a learning curve.

**中文开场** — “一次训练省下的 3 小时，能抵消样本打分花掉的 5 小时吗？首次运行的实测总耗时从 10 小时增至 12 小时。若评分可复用且每次训练耗时不变，第二次训练结束时累计耗时才可能占优。”

### Title options
Name the variable or boundary that changes the decision. Use a question when the answer depends on conditions. Examples from the style corpus follow.
1. **Declarative Claim**: *"Masked Autoencoders Are Scalable Vision Learners"* / *"Image Generators are Generalist Vision Learners"*
2. **Core Mechanism + Domain**: *"Deep Residual Learning for Image Recognition"* / *"Momentum Contrast for Unsupervised Visual Representation Learning"*
3. **First-Principles Question / Return to Essence**: *"Back to Basics: Let Denoising Generative Models Denoise"* / *"Is Noise Conditioning Necessary for Denoising Generative Models?"*

### Abstract and introduction

- Open with a concrete tension or observation. Say what a reader might have expected and why.
- Introduce the test, intervention or measurement correction that separates competing accounts. Use a mechanism only if tested.
- Quantify the result against the strongest relevant comparator. Name one material boundary, cost or exception. End with the implication the evidence supports.
- Give the introduction room to explain why the old comparison left this unresolved. Move implementation details to the method. If shortening the abstract, preserve the qualifier that would change the reader's decision.

### Related work
- **Do not** write *"Author A did X. Author B did Y. Author C did Z."*
- **Do** organize prior work by the **conceptual axes** you introduced (e.g., *End-to-end vs. Memory Bank*, *Discrete Tokenizer vs. Pixel Reconstruction*).
- Give generous, accurate credit to predecessors—especially close contemporaneous works—and pinpoint the **exact structural difference** rather than dismissing them.

### Method (Intuition → Formulation → Explicit Omissions)
1. **Intuition First**: Before any equation, give a 1–2 sentence geometric, statistical, or systems-level intuition.
2. **Clean Math & Notation**: Introduce the fewest symbols necessary; reuse them consistently across text, figures, and tables.
3. **Explicit omissions**: Explain which complexity was removed and which controls test its contribution.
4. **Compact Algorithm / Architecture Summary**: Use pseudocode or a diagram if it clarifies the implementation. Show enough detail to reproduce the key step.

### Experiments & Discussion
- Give the **Default Setting / Implementation Details** (concise, reproducible) so every subsequent table can anchor to it.
- Lead with **Ablation / Main Properties** when the paper's contribution is a new principle or paradigm (like MAE, ResNet, MoCo), then present **System-Level Comparisons** and **Transfer Learning**.
- Include an honest **Discussion / Limitations** subsection that examines failure modes, unexpected behaviors, or open questions.

---

## 2. The De-Hyping Dictionary (Prose Guardrails)

Treat these replacements as examples. Remove unsupported assertions. Words like consistent, general and significant and claims of zero extra parameters also require evidence.

| Avoid (Hype / Vague Fluff) | Prefer (Kaiming Scientific Prose) |
| :--- | :--- |
| *novel, pioneering* | Describe the change and name the closest prior design. |
| *dramatic, consistent, state of the art* | Report the effect, matched conditions, repetitions and largest exception. |
| *seamlessly integrates* | Name the operation, input and output. |
| *plug-and-play, free* | Report new dependencies, preparation cost and inference overhead. |
| *learns faster* | At a fixed step, name the observed time and score. At a fixed target, show the measured time to reach it. |

### Chinese revisions (中文去浮夸)

| 需要核查的说法 | 改写方向 |
|---|---|
| 首次提出 | 指明与最接近工作的可验证差别，检索范围有限时删去优先权断言。 |
| 三个模块相互协同 | 明确共同基线、交互对比和仍可能存在的混杂。 |
| 显著超越 | 写明比较对象、绝对差、单位、重复次数和不确定性。不要把百分比和百分点混用。 |
| 实现泛化 | 交代未参与选择的任务、环境和例外，限定结论适用范围。 |

---

## 3. Sentence & Paragraph Flow Rules

1. **One Paragraph = One Message**: Put the topic claim in Sentence 1.
2. **Logical chain**: Across the section, connect observations, rival hypotheses, design, evidence and takeaway as needed. A single paragraph can handle just one step.
3. **Reverse Outlining**: After drafting a section, extract only the first sentence of each paragraph. Read them sequentially. If they do not read like a tight logical proof, restructure before polishing word choice.
4. **Claim support**: Trace empirical claims to results, background to primary sources and mathematics to arguments and assumptions. Check entailment, then narrow or cut unsupported claims.

---

## 4. Kaiming-Style Adversarial Self-Review Checklist

Before finalizing any draft, run these 8 skeptical-reviewer questions:

1. **The Occam Test**: *What does each component buy under a matched comparison? Would a simpler approach suffice for the stated decision?*
2. **The Attribution Test**: *Could the gain actually come from a stronger optimizer, longer schedule, better augmentation, or extra compute rather than the claimed insight?*
3. **The Figure 1 Test**: *If a reviewer reads ONLY the Abstract and Figure 1, do they immediately grasp both the problem and why the proposed solution makes sense?*
4. **The Contemporaneous Fairness Test**: *Did I position my work honestly against the strongest contemporaneous methods, or am I fighting a 3-year-old strawman?*
5. **The De-Hype Test**: *Are there any unquantified adjectives ("superior", "novel", "huge") that should be replaced with exact numbers or deleted?*
6. **The Control-Variable Test**: *Does the design identify the stated contrast, including the needed cells for interactions?*
7. **The Transfer / Boundary Test**: *Did I show where the method scales, where it transfers, and honestly note where it breaks or saturates?*
8. **The Reproducibility Test**: *Can an independent team reconstruct the key comparison, including settings, selection, exclusions and analysis?*

---

## 5. Output Contract

For a rewrite, deliver the requested prose. Use the reverse outline and claim map internally unless requested or helpful. Track each central claim, source, comparator, scope, strongest alternative, what would overturn it and allowed wording. In Chinese, distinguish “本次观察到”, “在……假设下推算” and “尚待独立验证”.

For review, prioritize findings by risk to the conclusion. Locate the passage or figure, explain what the reader can infer, and propose the smallest revision or experiment that resolves the issue. Skip inapplicable checks.
