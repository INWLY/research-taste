---
name: researcher-taste
description: >-
  Apply Kaiming He-inspired research judgment to empirical ML/AI, CV, representation
  learning and generative modeling. Use to discover problems from logs or negative
  results, challenge an idea against prior work, design discriminating experiments,
  audit CSV/JSONL runs and paired statistics, build scientific figures, architecture
  diagrams including multiscale, cross-layer and feedback models, or LaTeX tables,
  and draft or review empirical papers in English or
  Chinese. When writing a paper, proactively create and embed motivation figures,
  model diagrams and experimental visualizations. 论文写作、动机图、模型框架图、实验可视化。
---

# Researcher Taste

Start with the decision the researcher faces. What finding would change the next experiment, the method chosen, or the sentence the paper can defend? Use the user's language, scope, compute budget and requested output. A quick question may need only one calculation and a recommendation.

## Choose a starting point

Read only the relevant guide. Keep the original Mode 1–4 shortcuts. Exploration and data analysis can run alone or feed the others.

| Need | Guide | Useful outcome |
|---|---|---|
| 0 · Raw observations, stuck project, no idea yet | [Exploration](references/exploration.md) | An anomaly worth testing, competing predictions and a stopping decision |
| 1 · Existing idea, critique, novelty, positioning | [Problem formulation](references/problem-formulation.md) | A precise question, closest counterexample and minimal diagnostic |
| 2 · Experiments or ablations | [Experiments](references/ablation-and-experiments.md) | The most informative affordable comparison and its interpretation |
| D · Raw records, inconsistent units, statistics | [Data analysis](references/data-analysis.md) | Traceable rows, paired contrasts, uncertainty and exclusions |
| 3 · Complex model, multiple streams, scales, stages, feedback, or 复杂模型框架图 | [Complex architectures](references/complex-architecture.md) | A traceable overview and the internal mechanism, with editable sources |
| 3 · Framework diagram, teaser or multi-panel experiment | [Figure design](references/paper-figures.md) | A problem-specific composition with editable source |
| 3 · Scientific plots, tensor diagrams, TikZ, tables or pseudocode | [Visuals](references/visuals-and-tables.md) | Verified figure, table or algorithm and its source |
| 4 · Research story, draft or adversarial review | [Writing](references/paper-writing.md) | An illustrated manuscript, focused revision or prioritized critique |

## Writing a paper includes drawing its figures

For a paper draft, substantial rewrite, or a request such as “帮我写论文”, use [writing](references/paper-writing.md) **and** [figure design](references/paper-figures.md) in the same task. Start by inspecting the manuscript, model and results. Produce, render, inspect and insert the actual figures alongside the text. Do this without waiting for a separate drawing request. Cover the motivating observation, the model's information flow and the experimental evidence where supported. Refer to each in the prose and write its caption. Reuse correct existing figures.

For drafting a complete introduction, method or experiments section, produce the corresponding visual when it advances that section. For a complex model use [complex architectures](references/complex-architecture.md). Draw the main flow and expand the decisive mechanism. Verify its inputs, merges and training paths against the method or code. Honor text-only requests, narrow edits, reviews and outlines. If evidence is missing, complete the supported visuals, state the specific gap and narrow the manuscript accordingly. Never fill gaps with gallery data.

If starting from logs, check the measurement before interpreting the anomaly. For a whole project, follow the evidence across modes. Return to exploration if a control dissolves the proposed gain. Resolve scripts and templates relative to this skill directory.

## Decisions to carry through the work

- Distinguish observations, calculations under assumptions, hypotheses, and planned tests. Preserve the comparison, units, denominator, independent unit, setting and evidence location behind each decisive number. Never invent a result, citation, variance, uncertainty band or implementation detail. Mark unknowns or ask a focused question when the answer changes the decision.
- Test the strongest mundane explanation first. Compare against a strong matched baseline. Isolate one factor for a local contrast and cross factors when the question concerns interactions. Treat post-hoc discoveries as exploratory until checked independently.
- Prefer the smallest intervention that distinguishes plausible explanations. Necessary systems complexity, theory, measurements, null results and boundaries can be the contribution. A recommendation to stop is useful when the question collapses.
- Keep the strongest contrary result visible. A paper's title, opening figure and conclusion must make the same comparison. Match claim strength to evidence. An attractive quadrant, embedding or diagram alone cannot establish novelty, mechanism or causality.
- For real results, compute annotations, tables and prose from the same checked values. Label synthetic illustrations on the artifact. Render and inspect visual deliverables at their intended width, including quantitative fidelity. If a check is unavailable, say which check remains.
- Use worksheets and review questions as internal tools. Show them only when helpful or requested. Preserve the user's requested artifact and avoid expanding a small task into a full review.
