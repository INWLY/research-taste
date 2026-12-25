# From Raw Runs to Evidence

## Establish comparability first

- Keep raw inputs unchanged. Record metric, direction, unit, denominator, independent sampling unit, target population, split, checkpoint rule, budget, and baseline. Select operating points on train/val; flag best-on-test as exploratory.
- Verify the seed/ID truly denotes a matched protocol—never pair by row order. Separate different tasks, cohorts, dataset versions, and budgets. Log filters, conversions, exact duplicates, conflicts, missing partners, failed runs, and eligible counts per method.
- Complete-pair summaries are conditional on joint success: display failure counts alongside them and check whether failures cluster in one method/task. Never replace failures with zero or best retry; use unpaired contrasts for independent runs.

## Helper: `scripts/paired_runs.py`

Resolve `scripts/paired_runs.py` relative to this skill directory. Supports two models at one fixed step and split with one numeric value per matched unit (UTF-8 CSV or `.jsonl`; standard library only unless `--plot` is passed).

```sh
python <skill_dir>/scripts/paired_runs.py runs.csv --baseline Base --method Ours --metric acc --step 100 --split test --direction higher --outdir analysis/step100
```

- **Schema:** `model, seed, step, split, status, unit` plus the numeric `--metric` column (e.g., `Base,1,100,test,ok,%,80`). `status` defaults to `ok` (override via `--ok-status`); all else counts as failed. `unit` accepts `%`, `percent`, `fraction` (normalized to `%`, differences in `pp`), or common physical units (e.g., `ms`); `--unit` fills missing units. Normalize physical units beforehand.
- **Keys & outputs:** Use `--group-by dataset task` for strata and `--pair-by seed fold` for composite keys matching the design. Comparisons trim text; verify hidden schedule/preprocessing differences separately. Write to a fresh `--outdir`: `audit.csv` (source line numbers, raw/normalized values, exclusion reasons), `pairs.csv` (both lines, signed `method − baseline`), and `summary.json` (hash, options, counts, mean, sample SD, wins, ties; `--direction` affects wins only).
- **Plots:** Add `--plot` (Matplotlib 3.6+ and NumPy) to export PDF/SVG/PNG per group (individual ordered pair dots + dashed mean). Check placed width with `research-figure` (`scripts/check_svg.py`). Provisional results are never plotted.
- **Failure modes:** Exact repeats deduplicate. Conflicting records at one key (including mixed ok/fail retries) return nonzero with provisional output—resolve before reporting. Malformed data and incompatible units abort. Use custom design-matched analysis for repeated checkpoints, predictions, crossed seeds/subjects, or non-additive metrics.

## Uncertainty & single source of truth

- Show individual differences for small samples. Sample SD describes dispersion (undefined for `n=1`), not a confidence interval. For independent pairs, optional `--bootstrap 10000 --rng-seed 17` reports percentile limits for the mean difference (omit when support is inadequate). For clustered data, resample whole clusters together and state target weighting (subject, item, or task). Separate training-seed variance from evaluation-sample uncertainty.
- Drive prose, tables, plots, and captions from the same full-precision group/key/comparator values; round only for display. Recompute one contrast from raw rows to verify direction, denominator, and unit.
