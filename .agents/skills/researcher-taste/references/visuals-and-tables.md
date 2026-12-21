# Scientific figures, tables and algorithms

For a model framework, motivation figure, experimental composite or manuscript, start with [figure design](paper-figures.md). Use the [paper canvas](../scripts/paper_canvas.py) for original layouts mixing real examples, vector graphics and plots at physical print sizes. The gallery demonstrates individual elements.

## Start from the comparison

Write the sentence the reader should be able to check. Identify the comparator, unit, denominator, scope and strongest counterexample. For raw records, use [data analysis](data-analysis.md) before sketching. For a narrow request, deliver the edited artifact directly.

| Reader's question | First view | Check |
|---|---|---|
| Does the effect repeat? | Signed paired differences, zero line, individual points, mean | Pair identities, failures, dispersion, independent n |
| Where does the ranking flip? | Per-stratum effects or a sweep on a shared scale | Support on both sides, uncertainty, observed vs interpolated crossing |
| Do A and B interact? | Two lines across the other factor, with all four cell estimates | Compute the difference of differences on the declared scale |
| Does a method use less compute? | Performance vs measured cost, mark the common target | Include tuning and amortization when material. Distinguish time, FLOPs and steps |
| Is there a distinct failure mode? | Paired residuals, disagreements, calibration or a sorted matrix | Comparable denominators, case counts and selection rule |
| How does the method work? | Aligned baseline and intervention diagrams | Shapes, shared weights, detached targets and inference path |
| Which exact numbers matter? | A compact table with baseline, signed change and direction | Recompute differences before rounding. Mark ties consistently |

Prefer position along a common axis for precise comparisons. Use bars from zero for magnitudes, signed bars around zero for changes, and dots for a zoomed range. Use a restrained accent for the decisive contrast. Redundant markers, line styles and labels should preserve meaning in grayscale. Keep adverse cases visible. Split a dense montage into panels at the final width.

## Build from checked values

- Import [kaiming_plot_kit.py](../scripts/kaiming_plot_kit.py) for Matplotlib. Use apply_kaiming_style() for minimal diagnostics or apply_paper_serif_style() for serif text with STIX Mathtext. For true TeX typesetting use the LaTeX templates. For paired runs, [paired_runs.py](../scripts/paired_runs.py) with --plot writes a signed difference plot per stratum.
- Use plot_error_band for supplied SD, plot_ablation_delta for differences, plot_pareto_frontier for lower-cost/higher-score efficiency, plot_scaling_speedup for scaling, plot_grouped_bars_academic or plot_stacked_decomp for decomposition, plot_distance_matrix for heatmaps. Use place_tail_labels and add_zoom_inset sparingly. The --all gallery uses synthetic data and several wide layouts.
- Compute every annotation from the same arrays as the marks. State the reference in a ratio, the threshold, and whether costs are sampled or estimated. A move from 80% to 82% is +2 pp or +2.5% relative. Use pp for absolute percentage-point changes. Report uncertainty type, independent unit and n. Never infer an interval from a lone mean.
- Check log costs are positive. A logit axis needs percentages and both interval endpoints strictly between 0 and 100. For boundary data use a linear view. Keep a continuous axis by default. If using plot_dot_whisker_broken, verify both ranges and mark the gap. Supply a noise floor only if measured.
- For plot_pca_biplot supply explained variance percentages from the fitted PCA, or omit them. For plot_embedding_projection, plot_umap_manifold and plot_neural_geometry_3d, describe sampling, fit set, seed, parameters and whether projections share coordinates. Check stability and corresponding original-space metrics before claiming separation. Decorative contours, distances on t-SNE and 3D perspective can mislead.
- Use [paper_arch_kit.py](../scripts/paper_arch_kit.py) for Mathtext mechanism diagrams and [kaiming_diagram_kit.py](../scripts/kaiming_diagram_kit.py) for editable SVG pipelines or tensor grids. Use [architecture.py](../scripts/architecture.py) for paths across stages, gates and feedback. Trace one item end to end. Check token counts, masks and budgets. Mark forward flow, gradient stops and parameter updates distinctly. Draw text and arrows as vectors.
- Adapt the [side-by-side SVG](../templates/conceptual_side_by_side.svg), [TikZ block](../templates/tikz_diagram.tex), [ablation grid](../templates/ablation_subtable.tex), [delta table](../templates/results_delta_table.tex) or [pseudocode](../templates/algorithm_pytorch.tex). Replace all demonstration numbers and intervals with checked values or explicit placeholders. Use booktabs and light row shading. Check tensor dimensions through every operation, especially batch size one.

## Verify at delivery size

1. Export source and requested formats. save_figure(fig, stem) writes PDF, SVG and PNG. DiagramCanvas.save() can rasterize SVG with resvg-py. Compile TeX in the intended document when available.
2. Screen the placed width using [check_svg.py](../scripts/check_svg.py) from this skill directory. Example widths are 3.25 in for one column and 6.875 in for two. Use the actual venue width.

```sh
python scripts/check_svg.py analysis/step100/paired_01.svg --width 3.25 --min-pt 6.5
```

3. The checker returns nonzero on tiny text or no measurable text. It estimates explicit unscaled sizes only. Inspect the rendered result with an available image or PDF viewer. Check glyphs, contrast, line and symbol separation, overlaps, clipping and panel alignment. Increase type or reflow and render again. Outlined text, CSS, transformations and collisions require visual review.
4. Trace a plotted value, interval, annotation and any emphasized exception back to their source. Label synthetic data on the artifact. Record unresolved checks when rendering or data are unavailable.
5. Give a short caption when useful. Lead with the supported observation, state the setting and limits, and define marks, intervals and exclusions. Return the requested files and reproducible source.
