# Empirical Rigor & Ablation Study Philosophy

Start from the decision and competing predictions. If the available measurements cannot distinguish them, identify the missing intervention. Analyze raw runs with [data analysis](data-analysis.md).

---

## 1. Five Pillars of Kaiming-Style Experiments

### Pillar 1: Match the design to the claim
- For local effects, change one factor relative to a named default, holding the recipe fixed. A shared gray row makes repeated comparisons easy to trace.
- For interactions, cross factors under matched budgets. Given Y00, Y10, Y01, Y11, report both simple effects of A and the difference (Y11 − Y01) − (Y10 − Y00). Compute this per matched unit when possible. Specify the scale. A missing cell prevents identification without extra assumptions. Interaction alone cannot identify a latent mechanism.
- For mechanisms, use a matched sham, negative control or intervention where rival explanations predict different outcomes.

### Pillar 2: Probe the predicted response
- A binary contrast can answer a binary question. When explanations predict different curves, start with the few settings where they disagree most.
- Choose the sweep and readouts before seeing the result.
  - Sweep ratio / depth / width / queue size / momentum coefficient / temperature.
  - Report **multiple complementary probes** (e.g., *Fine-tuning* vs. *Linear Probing*, *Training Error* vs. *Validation Error*, *AP50* vs. *AP75*, *Speed* vs. *Accuracy*) to reveal behavioral phase transitions.
- If linear probing improves while fine-tuning stays stable, the conclusion depends on the probe. Locating semantic information needs further evidence.

### Pillar 3: Fair, Brutally Strong Baselines
- Re-implement or match baselines under the **exact same training recipe, data augmentation, and compute budget** whenever possible.
- If your method requires a strong augmentation or modern optimizer to work, give the baseline the same recipe first. Never beat a crippled strawman.
- Compare a matched recipe for attribution and a fair tuned baseline for usefulness when they differ. Report tuning effort, seeds, data and checkpoints. Select settings on validation data.
- Quantify uncertainty and practical stakes. A nonsignificant difference alone does not establish equivalence. A simpler method may still win on explicit cost grounds.

### Pillar 4: Scaling and transfer define scope
1. **Model / Data / Schedule Scaling**: Probe where the advantage narrows, disappears or changes sign. Compare quality at fixed cost and cost at fixed quality only when measured.
2. **Cross-Task Transfer**: Evaluate on structurally different downstream tasks (e.g., classification → dense detection/segmentation/keypoint estimation, or synthetic → real-world). If a method only wins on one narrow metric, diagnose why.
3. **Efficiency**: Include offline preparation, failed runs and end-to-end time when relevant. State what can be reused. Distinguish throughput, measured total time, projected cost and time to target. Endpoints alone cannot establish time to target.

### Pillar 5: Intellectual Honesty (Showing What Fails)
- Explicitly report negative results, saturation points, and unexpected behaviors:
  - *ResNet*: Reported 1202-layer network getting slightly worse test error than 110-layer on small CIFAR-10 despite ~0 training error, honestly diagnosing dataset-size overfitting.
  - *MAE*: Explicitly analyzed why random masking beats block/grid masking and why pixel-level reconstruction is blurry yet produces superior representations.
- Reviewers trust authors who tell them where the boundary is; they distrust authors who pretend every knob miraculously boosts every metric.

### Pillar 6: Core-Evidence Majority & Failure Cases
- **Keep the bulk of experiments aimed at the core claims.** Devote most datasets, settings, and essential baseline comparisons to verifying your primary contributions; do not let intriguing side analyses crowd out decisive proof.
- **Inspect and report concrete failure cases**, especially for VLM, VQA, and generative tasks (in the main body if space allows, or in the appendix). Failure cases show readers what the method actually does and where it breaks.

---

## 2. Experiment Design Blueprint (Pre-Run Checklist)

Use E0–E5 as a menu. Choose the cheapest check that could change the decision before buying a full sweep.

| Experiment Block | Goal | Required Controls | Output Artifact |
| :--- | :--- | :--- | :--- |
| **E0. Diagnostic** | Separate two explanations | Matched inputs, free re-evaluation first | Prediction and falsifier |
| **E1. Mechanism** | Estimate a local contrast or interaction | Matched default or crossed cells | Effect and uncertainty |
| **E2. Sensitivity / Scaling Curves (Fig 3–4)** | Show robustness across hyperparams, model sizes, or compute budgets. | Consistent axes; mark default operating point. | Sweet-spot or Pareto frontier plot |
| **E3. System-Level Comparison (Table 2)** | Compare fairly against contemporaneous SOTA. | Report params, FLOPs/NFE/wall-clock, pre-train data, and backbone clearly. | Clean `booktabs` comparison table |
| **E4. Transfer** | Test scope | Frozen protocol on independent tasks or environments | Failures alongside successes |
| **E5. Qualitative / Failure Analysis** | Build visual intuition and demonstrate intellectual honesty. | Show representative successes AND honest edge cases / limitations. | Curated comparison grid |

---

## 3. Interpreting Ablation Results (The "So What?" Rule)

State the question, quantify the pattern and its variability, then give the narrowest supported interpretation. Explain what remains confounded. Avoid mechanism claims when only a performance difference was measured.

## 4. Allocate the budget

For each proposed experiment give fixed controls, changed variables, independent repeats, opposing predictions, incremental cost and decision rule. Identify a meaningful difference from task requirements when known. Allow an inconclusive region. Under a hard cap, total the runs and say what is deferred.

If the cheap check fails, fix the measurement, narrow the question or stop. If it succeeds, reserve an independent check for the most important prediction. Label post-hoc slices and multiplicity. A seed rerun on the same examples measures training variation only. Keep a separate evaluation population for generalization claims.
