# Adversarial Review & Pre-Submission Audit

Use for draft critiques, rebuttal prep, or final sanity checks. Prefer **suggestion-only reviews** over unsolicited full rewrites.

## 1. Eight Kaiming Referee Questions

1. **Occam:** What does each component buy under a matched comparison? Would a simpler design suffice for the stated decision?
2. **Attribution:** Could the gain come from a stronger optimizer, longer schedule, better augmentation, or extra compute rather than the claimed insight?
3. **Figure 1:** Reading *only* the Abstract and Figure 1, does a reviewer grasp the tension, core comparison, and why the approach makes sense?
4. **Contemporaneous fairness:** Does the paper compare against the strongest current peers, or a dated strawman?
5. **De-hype:** Which unquantified adjectives (*novel, superior, dramatic, huge, consistent*) should be replaced with exact numbers or cut?
6. **Control & interactions:** Does each local contrast hold the recipe fixed? Do synergy/interaction claims supply all four crossed cells?
7. **Transfer & boundary:** Where does the method scale, transfer, saturate, or fail? Are concrete adverse cases visible?
8. **Reproducibility:** Could an independent team reconstruct the key comparison, including settings, checkpoint selection, exclusions, and analysis?

## 2. Story & Evidence Alignment Checks

- **Triangle lock:** Do the title, opening figure, and conclusion assert the same comparison and scope?
- **Claim ceiling:** Separate observed facts, calculations under stated assumptions, and untested hypotheses (e.g., offline cost reuse, time-to-target from endpoints).
- **Hidden costs & failures:** Check whether offline preprocessing, tuning effort, failed runs, or subgroup reversals change the ranking.
- **Reverse outline:** Read paragraph first sentences sequentially; flag jumps, missing links, or orphan claims lacking a figure/table/equation/citation.

## 3. Output Contract

Prioritize findings by **risk to the conclusion** (`Major` / `Minor` / `Nit`). For each finding:
1. Quote the exact passage or table/figure location.
2. State what a skeptical reader can legitimately infer (and what is unsupported).
3. Propose the **smallest edit or discriminating experiment** that resolves it.

Inspect `.tex` source and compiled PDF together when available; cross-check prose, tables, captions, and plots against the same underlying numbers. Skip generic praise.
