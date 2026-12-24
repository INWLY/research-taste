# Finding a problem before there is a method

Start here when the input is a pile of observations, an unexplained failure, a replication or an open-ended request for promising directions. If given raw data, use [data analysis](data-analysis.md) to establish which observations survive basic checks.

## Find a decision that could change

Reconstruct the task and the choice facing a reader. What is the unit of success, what is fixed, who bears the cost, and what is the strongest realistic alternative? When given only a field name, search for contradictory findings, mismatched measurement protocols or a constraint that makes a trusted assumption fail. Ground factual comparisons in the original work using [prior-work checks](problem-formulation.md). Without evidence, present a search plan or a conjecture.

Look for a small number of competing questions before committing. Favor an important decision, a repeatable discrepancy, a cheap discriminating test and an answer that would teach something even if the proposed method loses.

| Symptom | First calculation or intervention | What could survive as a question? |
|---|---|---|
| Overall gain with uneven failures | Recompute within matched strata, report support and vary mixture weights while holding stratum rates fixed | At what operating mix does the recommendation change? |
| Gain appears as models or data grow | Compare equal resources and equal quality separately. Include tuning, preprocessing, failure and amortization costs | Which constraint changes the ranking, and where is the crossover? |
| One metric rises while another falls | Inspect paired residuals, threshold sensitivity and disagreements on the same items | Which behavior does the proxy reward or miss? |
| Components fail alone but succeed together | Inspect the four cells, matched capacity and a cheap sham intervention | Is the interaction repeatable beyond extra resources? |
| An expected gain disappears | Bound noise, ceiling and protocol mismatch, then change a setting where the mechanism predicts a strong effect | Where does the proposed explanation cease to predict outcomes? |

## Try to eliminate the interesting story

1. Write a precise observation without a cause. Check duplicates, leakage, labels, checkpoint selection, failed runs, denominator, comparator tuning, and support only where relevant. Keep counts of cases gained and lost, not just the net.
2. Contrast a plausible mechanism with the strongest alternative such as an evaluation artifact, ordinary scale, selection or chance. Derive a different observable prediction for each under the same intervention. If both predict the same outcome, redesign the test or narrow the question.
3. Reuse saved outputs first. Choose a counterfactual transformation, negative control, or slice that should leave the result invariant under one explanation. Specify what stays fixed. Do not spend the budget on more variants when read-only checks can change the decision.
4. Decide before the expensive run what warrants continuing, narrowing, fixing the benchmark, or stopping. Allow an inconclusive region. Use task tolerances or an explicit assumption, never a made-up significance threshold.
5. Look for the nearest prior answer. Validate discoveries from many inspected slices on untouched data or a new environment. A seed rerun on the same examples tests training variation only.

## Worked reasoning pattern

Suppose a compressed model wins on a pooled score but loses for long inputs. Let the short and long paired gains be a and b in the same units. At long-input share p the reweighted gain is (1−p)a + pb, provided the metric is a weighted average and within-stratum distributions stay fixed. When a and b differ, a/(a−b) is a candidate crossover only if it falls in [0,1]. For pooled F1 or a quantile, recompute from underlying observations or sufficient statistics. Averaging subgroup scores can give a false crossing.

A useful next test might match input length within topic. If the reversal vanishes, topic mix is a live alternative. Without common support, say what extra examples are needed. If this was found on test data, freeze the comparison and evaluate once on a fresh sample.

## Deliver

Lead with the one question worth the next unit of work and why the runner-up loses. Give the decisive observation, cheapest separating test and outcome-dependent next step. Offer a figure only if it makes the contrast clearer. If every anomaly collapses, report the correction and what new evidence could reopen the question.
