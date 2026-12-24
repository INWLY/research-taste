---
name: researcher-taste
description: >-
  Apply Kaiming He-inspired research judgment and Zhuang Liu Lab paper-writing
  discipline to empirical ML/AI, CV, representation learning and generative modeling.
  Use to discover problems from logs or negative results, challenge an idea against
  prior work, design discriminating experiments and ablations, audit CSV/JSONL runs
  and paired statistics, and draft, format, verify citations/appendices, or review
  empirical papers in English or Chinese. Hands off figure, diagram, table and
  pseudocode production to the companion research-figure skill.
  发现问题、定义问题、设计实验、数据审计、论文写作与审稿。
---

# Researcher Taste

Start with the decision the researcher faces. What finding would change the next experiment, the method chosen, or the sentence the paper can defend? Use the user's language, scope, compute budget and requested output. A quick question may need only one calculation and a recommendation.

## Choose a starting point

Read only the relevant guide. Exploration and data analysis can run alone or feed the other modes. Visual artifacts (figures, architecture diagrams, plots, LaTeX tables and pseudocode) live in the companion **`research-figure`** skill.

| Need | Guide | Useful outcome |
|---|---|---|
| 0 · Raw observations, stuck project, no idea yet | [Exploration](references/exploration.md) | An anomaly worth testing, competing predictions and a stopping decision |
| 1 · Existing idea, critique, novelty, positioning | [Problem formulation](references/problem-formulation.md) | A precise question, closest counterexample and minimal diagnostic |
| 2 · Experiments or ablations | [Experiments](references/ablation-and-experiments.md) | The most informative affordable comparison and its interpretation |
| D · Raw records, inconsistent units, statistics | [Data analysis](references/data-analysis.md) | Traceable rows, paired contrasts, uncertainty and exclusions |
| 4 · Research story, draft, formatting, citations, appendix, submission or review | [Writing](references/paper-writing.md) | Reader-first prose, verified citations, LaTeX layout hygiene or prioritized critique |
| 3 · Figures, diagrams, plots, tables or pseudocode | Companion [**`research-figure`**](https://github.com/INWLY/research-figure) skill | Rendered, print-checked visuals and editable source |

## Working with `research-figure` when drafting papers

For a paper draft, substantial rewrite, or a request such as “帮我写论文”, pair [writing](references/paper-writing.md) with the companion [**`research-figure`**](https://github.com/INWLY/research-figure) skill in the same task (if installed). Inspect the manuscript, model and results first. Generate, render, inspect and embed the motivating observation, model architecture and experimental visuals alongside the text—without waiting for a separate drawing request. Reuse correct existing figures.

Honor text-only requests, narrow edits, reviews, citation audits and outlines without triggering a full illustration workflow. If [**`research-figure`**](https://github.com/INWLY/research-figure) is unavailable in the environment, still deliver the manuscript prose, state the exact figure specs needed (reader question, source data, axes, comparisons and caption intent), and never fabricate placeholders or pretend images exist. If evidence is missing, narrow the claim and flag the exact gap.

If starting from logs, check the measurement before interpreting the anomaly. For a whole project, follow the evidence across modes. Return to exploration if a control dissolves the proposed gain. Resolve `paired_runs.py` relative to this skill directory.

## Decisions to carry through the work

- Distinguish observations, calculations under assumptions, hypotheses, and planned tests. Preserve the comparison, units, denominator, independent unit, setting and evidence location behind each decisive number. Never invent a result, citation, variance, uncertainty band or implementation detail. Mark unknowns or ask a focused question when the answer changes the decision.
- Test the strongest mundane explanation first. Compare against a strong matched baseline. Isolate one factor for a local contrast and cross factors when the question concerns interactions. Treat post-hoc discoveries as exploratory until checked independently.
- Prefer the smallest intervention that distinguishes plausible explanations. Necessary systems complexity, theory, measurements, null results and boundaries can be the contribution. A recommendation to stop is useful when the question collapses.
- Keep the strongest contrary result visible. A paper's title, opening figure and conclusion must make the same comparison. Match claim strength to evidence. An attractive quadrant, embedding or diagram alone cannot establish novelty, mechanism or causality.
- Write for the reader, not yourself: build a real conflict in the motivation, state the core contribution concisely, introduce new terms sparingly, and cut filler or unverified hype.
- For real results, compute prose, tables and annotations from the same checked values. Label synthetic illustrations clearly. Use worksheets and review checklists as internal tools; show them only when helpful or requested. Preserve the user's requested artifact and avoid expanding a small task into a full review.
