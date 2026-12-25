# Finding a problem before there is a method

Start here for raw observations, unexplained failures, replications, or open-ended direction searches. Ground factual comparisons in primary sources; without evidence, present a search plan or conjecture.

## Find a decision that could change

Reconstruct the task: unit of success, fixed constraints, cost bearer, and strongest realistic alternative. Favor an important decision, repeatable discrepancy, cheap separating test, and an answer that still teaches something if the method loses.

| Symptom | First calculation or check | Surviving question |
|---|---|---|
| Overall gain, uneven failures | Recompute within matched strata; check support and mixture weights | At what operating mix does the ranking flip? |
| Gain grows with scale | Separate equal-resource vs. equal-quality; include prep, tuning, failure costs | Which constraint flips the ranking, and where? |
| Metric A rises, metric B falls | Inspect paired residuals, thresholds, and item-level disagreements | Which behavior does the proxy reward or miss? |
| A and B fail alone, win together | Inspect all four cells, matched capacity, and a sham control | Does the interaction survive beyond extra resources? |
| Expected gain disappears | Bound noise, ceiling, and protocol mismatch; push where effect should peak | Where does the explanation stop predicting? |

## Eliminate the interesting story first

1. **State the observation without a cause.** Audit duplicates, leakage, labels, checkpoint selection, failed runs, denominator, metric definition (e.g., `Hit@k` vs. `Recall@k`), tuning, and support. Keep gained/lost counts, not just the net.
2. **Pit rival explanations.** Contrast the proposed mechanism with the strongest mundane alternative (artifact, scale, selection, chance) and derive distinct observable predictions under the same intervention.
3. **Reuse saved outputs first.** Run read-only checks, counterfactuals, negative controls, or invariance slices before spending training budget. Specify what stays fixed.
4. **Set stopping rules before running.** Define what justifies continuing, narrowing, fixing the benchmark, or stopping, plus an inconclusive region using task tolerances—never an invented significance threshold.
5. **Check prior answers and untouched data.** Validate multi-slice discoveries on fresh data or environments. Seed reruns on the same examples measure training variation only.

## Subgroup crossover check

For a weighted-average metric with fixed within-stratum paired gains $a, b$, the mixture gain at share $p$ is $(1-p)a + pb$; $p = a/(a-b) \in [0,1]$ is a candidate crossover (projected, not observed). For non-additive metrics (pooled F1, quantiles), recompute from raw observations. Match confounders (e.g., topic, camera) to test whether the reversal persists.

## Deliver

Lead with the one question worth the next unit of work and why the runner-up loses. State the decisive observation, cheapest separating test, and outcome-dependent next step. If every anomaly collapses, report the fix and what evidence would reopen the question.
