---
name: research-taste
description: >-
  Apply Kaiming He-inspired empirical research judgment and Zhuang Liu Lab
  paper-writing discipline to ML/AI, CV, representation learning and generative
  modeling. Use to find problems from logs, challenge ideas against prior work,
  design controlled experiments, audit CSV/JSONL runs, and draft, verify
  citations or review papers (EN/ZH). Delegates figures/tables to research-figure.
---

# Research Taste

Start from the decision that changes the next experiment, chosen method, or defensible claim. Match the user's language, scope, compute budget, and requested output.

## Choose one guide

Read only the guide needed for the current task:

| Need | Guide | Deliverable |
|---|---|---|
| 0 · Logs, negative results, no idea yet | [Exploration](references/exploration.md) | Falsifiable question, rival predictions, stopping rule |
| 1 · Existing idea, critique, novelty, positioning | [Problem formulation](references/problem-formulation.md) | Sharp question, closest counterexample, minimal diagnostic |
| 2 · Experiments, ablations, budget | [Experiments](references/ablation-and-experiments.md) | Matched comparison, interaction test, decision rule |
| D · Raw CSV/JSONL, units, paired stats | [Data analysis](references/data-analysis.md) | Audited rows, paired contrasts, uncertainty |
| 4a · Story, drafting, de-hyping prose | [Writing prose](references/writing-prose.md) | Reader-first, zero-hype EN/ZH text |
| 4b · Adversarial review & pre-submission audit | [Review checklist](references/review-checklist.md) | Risk-prioritized critique and minimal fixes |
| 4c · LaTeX layout, BibTeX, appendix, submission | [LaTeX & submission](references/latex-and-submission.md) | Clean citations, layout hygiene, preamble |
| 3 · Figures, diagrams, plots, tables, pseudocode | Companion [`research-figure`](https://github.com/INWLY/research-figure) | Vector PDFs, diagrams, LaTeX tables |

## Pairing with `research-figure`

For a full paper draft, substantial rewrite, or full Method/Experiments section, pair with `research-figure` (if installed) to generate, inspect, and embed visuals alongside prose; reuse valid existing figures. If unavailable, deliver prose plus exact figure specs (question, source data, axes, comparisons, caption intent) without fabricating placeholders. Honor text-only requests, abstracts, narrow edits, reviews, citation audits, and outlines without triggering illustration workflows.

## Core guardrails

- Separate observations, calculations under assumptions, hypotheses, and planned tests; preserve units (`%` vs. `pp`), denominator, and evidence source.
- Never invent results, citations, variance, intervals, or implementation details; mark unknowns or ask one focused question.
- Test the strongest mundane explanation and a matched baseline first; isolate one factor for local contrasts and cross all four cells for interactions.
- Keep the strongest contrary result visible; align title, opening figure, and conclusion to the same comparison and evidence strength.
- Stop or narrow when controls dissolve the gain; systems complexity, null results, or boundaries can themselves be the contribution.
- Keep worksheets and checklists internal unless requested; preserve the user's exact requested artifact and length limit.
