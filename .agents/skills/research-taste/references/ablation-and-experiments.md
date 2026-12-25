# Empirical Rigor & Ablations

Start from the decision and competing predictions. If current measurements cannot separate them, identify the missing intervention.

## 1. Five Core Pillars

1. **Match the design to the claim**
   - *Local effect:* vary one factor relative to one named default (gray anchor row), recipe fixed.
   - *Interaction:* cross all four cells (`Y00, Y10, Y01, Y11`) under matched budget; report simple effects and `(Y11 − Y01) − (Y10 − Y00)` per matched unit on the declared scale. Missing cells break identification; interaction alone does not prove a latent mechanism.
   - *Mechanism:* use a sham, negative control, or setting where rival explanations disagree.
2. **Probe predicted responses**
   - Binary contrast for a binary question; pre-specified sweep where curves diverge (ratio, depth, width, queue size, momentum, temperature).
   - Pair complementary probes (e.g., fine-tuning vs. linear probing, train vs. val error, AP50 vs. AP75, speed vs. accuracy). Probe-dependent gains do not alone localize semantics.
3. **Fair, strong baselines**
   - Provide both a matched-recipe baseline (for attribution) and a fair tuned baseline (for usefulness) when they differ. Report tuning effort, seeds, data, and validation-based checkpoint selection.
   - Quantify uncertainty and practical stakes. Nonsignificant ≠ equivalent; a simpler method may still win on explicit cost grounds.
4. **Scaling, transfer & end-to-end cost**
   - Probe where gains narrow, vanish, or flip with model/data/schedule scale and across structurally different tasks.
   - Include offline preparation, failed runs, and end-to-end time; state reuse assumptions. Distinguish throughput, measured total time, projected cost, and time-to-target (endpoints alone cannot prove time-to-target).
5. **Core-evidence majority & intellectual honesty**
   - Devote the bulk of experiments and baselines to core claims—do not let side analyses crowd them out.
   - Report negative results, saturation points, boundaries, and concrete failure cases (especially for VLM, VQA, and generation).

## 2. Experiment Menu (E0–E5)

Pick the cheapest block that can change the decision before running a full sweep:

| Block | Goal | Required controls | Artifact |
|---|---|---|---|
| **E0 · Diagnostic** | Separate two explanations | Matched inputs; read-only re-eval first | Prediction + falsifier |
| **E1 · Mechanism** | Local contrast or interaction | Single default or all 4 crossed cells | Effect + uncertainty |
| **E2 · Scaling / sweep** | Robustness & crossover | Consistent axes; mark default | Sweet-spot / Pareto curve |
| **E3 · System comparison** | Fair peer benchmark | Params, FLOPs/NFE/wall-clock, data, backbone | Clean comparison table |
| **E4 · Transfer** | Test scope | Frozen protocol on independent tasks/env | Successes + failures |
| **E5 · Failure analysis** | Boundary & honesty | Representative successes + adverse cases | Curated grid |

## 3. Interpreting Ablations ("So What?")

State the **question**, quantify the **pattern and variability**, then give the **narrowest supported interpretation** and remaining confounds. Never read table cells aloud or claim mechanism from a score delta alone.

## 4. Budget Allocation

For each planned run specify: fixed controls, changed variable, independent repeats, opposing predictions, incremental cost, inconclusive region, and decision rule. Under a hard cap, total the runs and list what is deferred. Label post-hoc slices and multiplicity; remember that seed reruns measure training variance only, whereas generalization requires an independent evaluation population.
