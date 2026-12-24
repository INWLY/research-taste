# From raw runs to evidence

## Establish comparability first

- Keep raw inputs unchanged. Identify the metric, direction, unit, denominator, independent sampling unit, target population, split, checkpoint rule, budget and exact baseline. Select operating points on training or validation data. Flag a best-on-test result as exploratory.
- Check that the same seed or ID really designates a matched protocol. Never pair by row order. Separate different tasks, cohorts, dataset versions and budgets. Record filters, conversions, exact duplicates, conflicts, missing partners, failed runs and the number eligible per method.
- Report the result for complete pairs as conditional on joint success. Show failure counts next to it. Inspect whether failures concentrate in one method, environment or task. Do not silently substitute zero or the best retry. For independently sampled runs, estimate unpaired contrasts instead.

## Supported helper

Use [paired_runs.py](../scripts/paired_runs.py) for two models at one fixed step and split with one numeric value per matched unit. The audit uses only the Python standard library. From this skill directory, with the paths adapted to the project, run

```sh
python scripts/paired_runs.py runs.csv --baseline Base --method Ours --metric acc --step 100 --split test --direction higher --outdir analysis/step100
```

The input is a UTF-8 CSV or one JSON object per line in a .jsonl file. Columns are model, seed, step, split, status, unit and the numeric column selected by --metric. For example, one record could be `Base,1,100,test,ok,%,80` in that column order. Status defaults to ok for successful runs, all other values count as unsuccessful. Set --ok-status for another spelling. The unit column accepts %, percent, fraction, or a common physical unit such as ms. --unit supplies a missing unit. Fractions become percentages. Percent score differences are in percentage points (pp). Normalize physical units before calling.

- Use --group-by dataset task for strata and --pair-by seed fold for a composite key only if it matches the study design. Step, split and key comparisons use trimmed text. Check other varying conditions such as schedules or preprocessing separately.
- Use a fresh output directory. audit.csv retains source line numbers (end line for multiline CSV), raw values, normalized values and exclusion reasons. pairs.csv links both source lines to the signed method-minus-baseline difference. summary.json records input hash, options, counts, means, sample SD of differences, wins and ties. Direction affects wins only.
- Add `--plot` with Matplotlib 3.6+ and NumPy installed for one PDF, SVG and PNG per group in summary order. Each dot is a complete pair, ordered by its difference. The dashed line marks the mean. Check the placed width with the companion [`research-figure`](https://github.com/INWLY/research-figure) skill (`scripts/check_svg.py`) before publishing. Provisional results are never plotted.
- Exact repeats count once. Different records at one key, including mixed failure/success retries, are conflicts. A conflict, an empty stratum or zero usable pairs returns a nonzero status with provisional output for diagnosis. Resolve it before reporting. Malformed data and incompatible units stop analysis.
- For repeated checkpoints, predictions, stratified surveys, crossed seeds and subjects, or non-additive metrics, adapt the analysis to the design. This helper does not establish independence or detect all confounds.

## Quantify uncertainty honestly

Show individual differences for small samples. Sample SD describes dispersion across pairs. It is undefined for one pair. Do not describe it as a confidence interval. If independent pairs are the sampling units, optional `--bootstrap 10000 --rng-seed 17` resamples whole pairs within each group and reports percentile limits for the mean difference. Omit intervals when support is inadequate. Extra resamples do not create independent units.

For clustered data, resample the independent clusters with both methods together and recompute the metric, preserving the target weighting. Report variability across training seeds separately from evaluation-sample uncertainty. State whether the target is the average subject, average item or average task. Report all relevant comparisons and identify exploratory selections.

## One source for outputs

Use the same group, keys, comparator and full-precision values in the plot, table, caption and narrative. Prefer a paired dot plot or per-unit differences with a zero line. Round only for presentation. Recompute one contrast directly from raw rows and check its direction, denominator and unit before delivery. When asked just for a table in chat, give the table and the important exclusions.
