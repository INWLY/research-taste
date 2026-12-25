# Writing Clear, Zero-Hype Empirical Prose

> Adapted from Kaiming He's empirical voice and Zhuang Liu Lab @ Princeton's [writing-guide](https://github.com/zlab-princeton-internal/writing-guide) (CC BY 4.0). Treat rules as strong defaults; break them thoughtfully when clarity genuinely improves.

## 1. Pick the defensible story first

Test title, Figure 1, and conclusion together: would switching the baseline, counting all costs, or dropping a qualifier reverse the claim? A boundary, negative result, measurement fix, or cost trade-off can be a stronger thesis than a forced method paper.

| Evidence available | Defensible wording | Missing link |
|---|---|---|
| Single paired run | "In this run, X changed by ..." | Stability across independent repeats |
| Opposing subgroup effects | "The pooled result depends on the mixture" | Independent confirmation, common support |
| Faster training + offline cost | "The training phase took less time" | Total cost, reuse assumptions, time-to-target |
| Cleaner projected embedding | "This projection shows ..." | Original-space probes, hyperparameter checks |

## 2. Reader-first structure & budgets

- **Core clarity:** Build a real conflict before presenting the work. Coin at most **one** new term unless strictly necessary. State core contributions explicitly in 2–3 sentences inside Abstract and Introduction. Keep most space on core-claim evidence.
- **Paragraph & heading discipline:** One point per paragraph (**5–8 lines** single-col; **≤14 lines** double-col, excluding citations). Merge <3-line orphans. Abstract **<18 lines** (10–14 ideal). No `\subsubsection` and no lone single subsection.
- **Abstract & Introduction:** Open with the tension/observation, state the intervention, quantify against the strongest comparator, note a material boundary/cost, and close with the supported implication. Keep method details (data versions, hyperparameters, undefined terms) out of Introduction.
- **Method:** Intuition first (1–2 sentences) → minimal reused symbols → explicitly state omitted complexity and controls → compact pseudocode/diagram when it clarifies the decisive op.
- **Experiments:** State a reproducible default upfront. Lead with ablation/properties for principle papers, then system comparisons and transfer. Show concrete failure cases (especially VLM/VQA/generation) and explicit limitations.
- **Related Work:** Default placement **before Conclusion** (move earlier only if prerequisite). Keep to **2–4 `\paragraph{}` blocks** (6–8 lines each) organized by conceptual axes—never *"A did X. B did Y."* Credit close predecessors and state the exact structural difference.
- **Conclusion and Discussion:** Go beyond paraphrasing the Abstract; add implications, open questions, or future directions.

## 3. Language, formatting & de-hyping

- **Style:** Cut filler (*"in order to"* → *"to"*, *"X is a method that does"* → *"X does"*). Simple present tense within a section. No contractions. Spell out acronyms on first use. Cite claimed consensus. Prefer sentence-case headings/labels/headers, minimal em/en dashes, sparse bolding, and sensible precision (`81.2%`, not `81.23%`). Strip AI clichés (`delve`, `underscore`, `tapestry`, `realm`, `multifaceted`, `crucial`, `pivotal`, `seamlessly`, redundant `leverage`). Pick one global spelling/style (`pre-training`/`pretraining`, `$82.8$`/`82.8`).

| Avoid (EN hype) | Prefer |
|---|---|
| *novel, pioneering, critical, great* | Describe the exact change and closest prior design |
| *dramatic, consistent, SOTA* | Effect size, matched conditions, repeats, largest exception |
| *seamlessly integrates* | Exact operation, input, and output |
| *plug-and-play, free* | New dependencies, prep cost, inference overhead |
| *learns faster* | Fixed-step time/score, or measured time-to-target |

| 避免（中文浮夸） | 改写方向 |
|---|---|
| 首次提出 | 指明与最接近工作的可验证差别；检索有限时删去优先权断言 |
| 三个模块相互协同 | 明确共同基线、四格交互对比和仍存混杂 |
| 显著超越 | 比较对象、绝对差、单位、重复次数、不确定性；区分 `%` 与 `pp` |
| 实现泛化 | 交代未参与选择的任务、环境和例外，限定范围 |

In Chinese prose, explicitly separate **“本次观察到”**, **“在……假设下推算”**, and **“尚待独立验证”**.

## 4. Output & visual pairing

Deliver the requested prose directly and honor length limits. Keep reverse outlines (first sentence of each paragraph) and claim-evidence maps internal unless requested. Pair with `research-figure` **only** for full drafts or full Intro/Method/Experiments sections—never for abstracts, prose-only edits, or outlines.
