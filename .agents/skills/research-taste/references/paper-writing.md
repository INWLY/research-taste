# Paper Writing, Formatting, Citations & Adversarial Review

> Synthesizes Kaiming He's zero-hype empirical prose with practical writing, layout, citation, appendix, and submission discipline adapted from Zhuang Liu Lab @ Princeton's [writing-guide](https://github.com/zlab-princeton-internal/writing-guide) (CC BY 4.0). Treat rules as strong defaults; break any rule thoughtfully when clarity genuinely improves.

## Illustrate while drafting (via `research-figure`)

When drafting a manuscript or a full Introduction/Method/Experiments section, use the companion [**`research-figure`**](https://github.com/INWLY/research-figure) skill alongside this guide (if installed). Gather checked evidence and inspect a first render before drafting around the results. Revise the claim when a plot exposes a contradiction. A figure plan, a caption alone, or an empty figure environment is incomplete.

| Drafting scope | Work to carry out in this turn |
|---|---|
| Introduction | Make the tension visible with one observation, controlled counterexample or explicitly conceptual contrast. Place and cite it near the first claim. |
| Method | Trace the actual forward pass, render the architecture and enlarge the novel operation. Use the same names, symbols and train/test paths in equations and caption. |
| Experiments | Read the records, plot the decisive comparison with a boundary or exception, and connect it to representative outputs when available. Quantify what the reader sees. |
| Full paper | Integrate all applicable roles. Inspect the compiled or rendered manuscript, fix placement and include rerunnable figure sources. |

Keep the requested format. An abstract, prose-only edit, review, citation check or short outline does not trigger a full illustration workflow.

---

## 1. Reader-First Principles

1. **Write for the reader, not for yourself.** Minimize decoding effort on every sentence.
   - Do **not** introduce new terminology unless strictly necessary; most landmark papers coin at most **one** new term (e.g., *Transformer*, *ResNet*).
2. **State the core contributions explicitly.** Readers should never have to guess them. Summarize them clearly in 2–3 sentences inside the Abstract and Introduction (a bulleted list is optional), and echo/paraphrase them consistently where relevant.
3. **Tell a story with a real conflict.** Every compelling paper establishes a tension the reader cannot ignore—a failing status quo, two goals seemingly in conflict, or a widely accepted belief contradicted by evidence—before presenting the work as the resolution (e.g., ConvNeXt, DyT, Rethinking Pruning).
4. **Keep most evidence focused on the core claims.** Side analyses are secondary; allocate pages to strong baselines, datasets, and settings that prove your main thesis.
5. **Never overclaim.** Modest, airtight claims beat grand, fragile ones. Add conditions and scope qualifiers whenever certainty is partial.

## 2. Select the story before polishing

Ask what a skeptical reader would decide differently. For ambiguous evidence, compare two plausible theses against the strongest counterexample. A boundary, negative result, measurement correction or cost trade-off may explain more than a new-method story. Choose the thesis that survives a fair comparator with the fewest unsupported assumptions.

| Evidence available | Defensible wording | Missing link |
|---|---|---|
| A single paired run | “In this run, X changed by …” | Stability across independent repetitions |
| Opposing subgroup effects | “The pooled result depends on the mixture” | Independent confirmation and common support |
| Lower training time with offline expense | “The training phase took less time” | Total cost, reuse assumptions and checkpoints for time to target |
| A more separated embedding | “This projection shows …” | Original-space probes and sensitivity to projection settings |

Test title, first figure and conclusion together. Would changing the baseline, counting all costs or removing a qualifier reverse the story?

### Worked example with synthetic timings

An endpoint at 100k steps shows 80.0% in 10 h for a baseline and 80.1% in 7 h with offline scoring. Scoring takes 5 h. Each method ran once. The appealing claim “learns faster” requires learning curves at matched total cost. The decision that survives is whether reuse could repay the up-front work.

**Title** — When can sample scoring repay its cost?

**Opening** — “Scoring examples reduced the training phase by three hours in one run. Preparing those scores took five. At 100k steps, the first run therefore cost 12 h against 10 h for the baseline, with top-1 scores of 80.1% and 80.0%. If the same scores can be reused and run times hold, total cost would first favor scoring on the second run. Reuse and time to a target accuracy remain untested.”

**Figure 1** — Stack measured preparation and training times for the first run. In a separate panel show the conditional totals 5 + 7k and 10k hours for integer run counts k, marking k > 1 as projected. Include any contrary result at equal budget. Avoid fabricating a learning curve.

**中文开场** — “一次训练省下的 3 小时，能抵消样本打分花掉的 5 小时吗？首次运行的实测总耗时从 10 小时增至 12 小时。若评分可复用且每次训练耗时不变，第二次训练结束时累计耗时才可能占优。”

---

## 3. Section Structure & Length Budgets

### Paragraph & Hierarchy Discipline
- **One paragraph = one point.** A reader should be able to summarize every paragraph effortlessly in one short sentence; otherwise split it.
- **Target length**: **5–8 lines** in single-column format, or at most **~14 lines** in double-column format (excluding citations). Merge orphan paragraphs shorter than 3 lines.
- **Abstract budget**: Under **18 lines** in single-column format; shorter is often stronger (10–14 lines is ideal).
- **Heading discipline**: Do **not** use `\subsubsection`. Never leave a section with **only one subsection**—either merge it into the section or add a second subsection.
- **Informative titles**: For Method and Analysis sections, consider concise descriptive or question-style titles (e.g., *"What Do Normalization Layers Do?"*, *"Modernizing a ConvNet: a Roadmap"*).

### Section-by-Section Blueprint
- **Title**: Name the variable, mechanism, or boundary that changes the decision. Patterns: (1) *Declarative Claim* (*"Masked Autoencoders Are Scalable Vision Learners"*), (2) *Core Mechanism + Domain* (*"Deep Residual Learning for Image Recognition"*), (3) *First-Principles Question* (*"Back to Basics: Let Denoising Generative Models Denoise"*).
- **Abstract & Introduction**:
  - Open with a concrete tension or observation, introduce the diagnostic/intervention, quantify the result against the strongest comparator, note one material boundary/cost, and end with the supported implication.
  - **Keep method-level details out of the Introduction.** Specific data versions, tools, hyperparameters, or phrases requiring later definitions belong in Method/Setup.
  - Keep the Introduction focused on problem, motivation, and high-level contributions; preserve qualifiers that affect the reader's decision when trimming the Abstract.
- **Method (Intuition → Formulation → Explicit Omissions)**:
  - Lead with 1–2 sentences of geometric, statistical, or systems intuition before equations.
  - Reuse the fewest necessary symbols consistently across text, equations, figures, and tables.
  - State explicitly which complexity was omitted and which controls test it.
  - Include compact pseudocode or a diagram if it clarifies the decisive operation.
- **Experiments, Failure Cases & Limitations**:
  - Give a concise, reproducible **default setting** upfront.
  - Lead with ablation/properties when the contribution is a principle or paradigm; follow with system-level comparisons and transfer tests.
  - **Show concrete failure cases** (especially for VLM, VQA, and generation work) in the main body or appendix.
  - **Explicitly discuss limitations** rather than hiding edge cases or costs.
- **Related Work** (default placement: **before Conclusion**):
  - Placing Related Work before the Conclusion keeps the narrative flowing directly from Introduction into Method (move it after Introduction only if readers genuinely need that prerequisite background first).
  - Keep it tight: **2–3 solid paragraphs** (6–8 lines each, excluding citations), 4 at most.
  - Organize by **conceptual axes**—not *"A did X. B did Y."* Start each topic with `\paragraph{}`, **not** a `\subsection`. Credit close predecessors accurately and pinpoint the exact structural difference.
- **Conclusion and Discussion**:
  - **Go beyond the Abstract.** Do not merely paraphrase summary numbers. Use *"Conclusion and Discussion"* to add implications, interpretation, open questions, or future directions not contained in the Abstract.

---

## 4. Language, De-Hyping & Formatting Discipline

### Sentence-Level Clarity
- **Cut filler ruthlessly**: *"X is a method that does ..."* → *"X does ..."*; *"in order to"* → *"to"*.
- **Zero typos everywhere—especially captions.** Captions attract last-minute edits; always re-check them after revisions.
- **Vary sentence length** and break up chains of `which`, `that`, `and`, or trailing `-ing` clauses (`highlighting`, `demonstrating`) into crisp separate sentences.
- **Consistent tense**: Use **simple present** consistently within each section (simple past is also acceptable in Related Work if kept uniform).
- **Formal register**: No contractions (`isn't` → `is not`, `don't` → `do not`). Spell out abbreviations on first use (unless naming a cited prior work).
- **Correct Latin abbreviations**: `i.e.,` (*that is*) and `e.g.,` (*for example*) — periods included, trailing comma required (`e.g., ImageNet`).
- **Cite claimed consensus**: Never write *"commonly assumed"* or *"widely believed"* without a citation establishing it.
- **Avoid AI clichés**: Strip words such as `delve`, `underscore`, `tapestry`, `realm`, `multifaceted`, `crucial`, `pivotal`, `seamlessly`, `leverage` (when plain `use` works).

### The De-Hyping Dictionary (EN & ZH)

| Avoid (Hype / Vague Fluff) | Prefer (Empirical Scientific Prose) |
| :--- | :--- |
| *novel, pioneering, critical, great* | Describe the exact change and name the closest prior design (`new` or `comprehensive` only when factual). |
| *dramatic, consistent, state of the art* | Report the effect, matched conditions, repetitions and largest exception. |
| *seamlessly integrates* | Name the operation, input and output. |
| *plug-and-play, free* | Report new dependencies, preparation cost and inference overhead. |
| *learns faster* | At a fixed step, state observed time and score. At a fixed target, show measured time to reach it. |

| 需要核查的中文表述 | 改写方向 |
| :--- | :--- |
| 首次提出 | 指明与最接近工作的可验证差别；检索范围有限时删去优先权断言。 |
| 三个模块相互协同 | 明确共同基线、交互对比（四格实验）和仍可能存在的混杂。 |
| 显著超越 | 写明比较对象、绝对差、单位、重复次数和不确定性；勿混淆“%”与“百分点（pp）”。 |
| 实现泛化 | 交代未参与选择的任务、环境和例外，限定适用范围。 |

### Formatting Consistency
- **Pick one spelling/style globally**: italic vs. roman `e.g.,`, `pre-training` vs. `pretraining`, `GPT-6` vs. `GPT 6`, short vs. long dashes, math-mode numbers (`$82.8$`) vs. plain (`82.8`) within text and within tables.
- **Limit em/en dashes (`---` / `--`)**: Use at most a couple across the entire paper; remove excess AI-inserted dashes.
- **Bold sparingly**: Do not bold whole sentences or multiple phrases per paragraph—when everything is bold, nothing stands out.
- **Sentence-case capitalization**: Capitalize only sentence starts, titles, and proper nouns—not after colons (`:`), dashes (`—`), list numbers, or in table headers and figure labels.
- **Right numerical precision**: Avoid false precision (prefer `81.2%` over `81.23%` unless differences live in the second decimal).
- **Smooth paragraph headings**: Use MAE-style `\paragraph{Mask sampling strategy.}` (sentence case, see Section 8).

### Reverse Outlining & Claim-Support Check
1. Extract only the **first sentence of each paragraph** across a section and read sequentially; restructure if the logical chain breaks.
2. Trace every empirical claim to checked results, background claims to primary sources, and mathematical claims to explicit assumptions. Narrow or delete unsupported sentences.

---

## 5. Layout, Citations & Bibliography Hygiene

### Layout Checks (Final Pass Only)
- Do **not** squeeze prose to fit page limits while drafting; tune page limits only in the final 24 hours.
- **Eliminate widow lines** (1–3 orphan words on a paragraph's last line) and **widow paragraphs** (last line spilling alone onto the next column/page). `\usepackage{microtype}` helps.
- Place every figure/table near the prose describing it (ideally right below the corresponding setup text / within half a page). Inspect vertical gaps around floats after LaTeX layout.

### Citations & `.bib` Hygiene
- **Verify every single reference**: Real paper, exact title, authors, year, and intended paper (watch colliding method names). Never trust LLM-generated BibTeX without checking.
- **Precision & density**: Cite the most relevant primary works with balanced density across sections (as a benchmark, thorough ML papers often carry 60–90+ references). Leave a space between text and `\cite`. Order multiple citations chronologically.
- **`\citet` vs. `\citep` test**: Remove the citation mentally—if the sentence stays grammatically complete, use `\citep` (`as shown previously~\citep{x}`); if removing it breaks the sentence, use `\citet` (`\citet{x} show that...`).
- **Clean `.bib` format**:
  - Use **published versions** (`@inproceedings`) over arXiv (`@article`) when available.
  - Use **4-letter venue abbreviations** (`CVPR`, `ICML`, `ICLR`, `NeurIPS`), not verbose full proceedings titles.
  - Remove clutter (`pages`, `volume`, `number`, extra URLs/notes where unneeded).
  - Deduplicate entries thoroughly. Prefer starting from Google Scholar entries and cleaning them to match the rules above.
- **Soft link colors**: Use MAE-style blue citations (`#0071BC`) instead of jarring neon green/pink (snippet in Section 8).

---

## 6. Appendix, Project Setup, LLM Audit & Submission

### Appendix Standards
- Apply the **same** writing, figure, formatting, and layout standards as the main body.
- Avoid sparse pages with a single tiny figure and huge whitespace—resize, combine, or add prose. Every section/subsection needs descriptive text, and paragraphs should not all be 1–3 lines.
- Use `\newpage` at section boundaries to isolate float cascades—skip it if it leaves the prior page more than half empty.
- Cross-check that every appendix reference (`Appendix B`) exists and that numbers/names stay synced with the main text.
- If the appendix exceeds 5 pages, add a table of contents (`\minitoc` or manual `\hyperref` list).
- Start with `\section*{\Large Appendix}` and call it *"Appendix"* rather than *"supplementary materials"*.

### Project Setup, Verification & Submission
- **Workspace hygiene**: Prefer one `main.tex` (easy global search/review); define `\newcommand{\method}{Name\xspace}`; sync local builds cleanly (e.g., Overleaf + Dropbox); remove stale `.tex`, `.bib`, and unused figure files before sharing.
- **LLM review workflow**: Prefer **suggestion-only reviews** rather than blind direct rewriting. Inspect `.tex` source and compiled PDF together across **more than one strong model/session**—fresh sessions catch different typos, inconsistencies, and guide violations. Check and disclose LLM use per venue policy.
- **Final submission**: Fill conference page limits accurately (arXiv does not need forced filling); sync OpenReview/arXiv abstracts with the final PDF (**strip LaTeX macros** like `\citet`, `\emph`, `\method`); hide author comments (`\commentsfalse`) and strip private LaTeX comments before publishing arXiv source; add venue info to arXiv comments after acceptance.
- **Code release & dissemination** (zero-hype): README with exact run commands, paper metadata, license, BibTeX, and clickable links; concise X/LinkedIn thread, blog post, or ~5-min slide video sharing the work and lessons without hype.

---

## 7. Kaiming-Style Adversarial Self-Review Checklist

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

## 8. Useful LaTeX Preamble Commands

```latex
% Finer micro-typography (helps eliminate widow lines)
\usepackage{microtype}

% Method name (\xspace adds trailing space automatically)
\usepackage{xspace}
\newcommand{\method}{MethodName\xspace}

% MAE-style soft citation and link colors
\usepackage{xcolor}
\usepackage[pagebackref=false, breaklinks=true, colorlinks,
            citecolor=citecolor, linkcolor=linkcolor, bookmarks=false]{hyperref}
\definecolor{citecolor}{HTML}{0071BC}
\definecolor{linkcolor}{HTML}{ED1C24}

% Clean URL line breaks
\usepackage{url}
\def\UrlBreaks{\do\/\do-}

% Compact bold paragraph titles (sentence case)
\renewcommand{\paragraph}[1]{\vspace{1.25mm}\noindent\textbf{#1}}

% Toggle author comments off cleanly before submission (\commentsfalse)
\newif\ifcomments \commentstrue
\newcommand{\note}[1]{\ifcomments{\color{orange}[TODO: #1]}\fi}
```

---

## 9. Output Contract & Attribution

- **Rewrite / Draft**: Deliver the requested prose. Keep reverse outlines and claim-evidence maps internal unless helpful or requested. In Chinese, distinguish “本次观察到”, “在……假设下推算”, and “尚待独立验证”.
- **Review**: Prioritize findings by risk to the conclusion. Cite the exact passage, explain what a reader can legitimately infer, and propose the smallest edit or experiment that resolves it.
- **Attribution**: Workflow and formatting rules adapted in part from [zlab-princeton-internal/writing-guide](https://github.com/zlab-princeton-internal/writing-guide) by Zhuang Liu Lab @ Princeton University (CC BY 4.0), integrated with Kaiming He empirical research methodology.
