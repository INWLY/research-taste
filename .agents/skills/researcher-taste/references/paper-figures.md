# Drawing figures while writing

## Find the material first

Look for the manuscript and its existing figure directory, the model definition, configuration, forward pass, loss, evaluation scripts, exported predictions and run tables. Inspect any supplied references or project `ref-figures/` visually. If the references are absent, use the patterns below. The package is self-contained. Learn the reading order, density, visual encoding and typography. Do not copy screenshots, paper-specific data, logos or decorative marks into the work.

For each planned visual, identify one reader question, the evidence file or section, what stays fixed, and the observation the reader should recover. Keep this brief internal. Reuse an existing figure if it already answers the question. Make figures during writing, so even the first substantive manuscript has the supporting visuals.

## Choose a composition by purpose

**Opening.** Show the discrepancy before showing the solution. Use one of these arrangements.

- **Aligned counterexample.** Use the same sample or token sequence twice. Align intermediate states. Mark only where the paths diverge and show the consequence at the same scale. State which outcomes are observed or merely conceptual.
- **Input, failure, intervention.** Place a concrete pair of inputs beside comparable outputs. Carry a crop, object outline, or time index across panels. Share the color scale. Add one quantitative inset if it establishes how often the example occurs.
- **Phenomenon and prediction.** Pair a measured diagnostic with the distinguishing prediction or theoretical limit. Mark predictions, assumptions and held-out data distinctly. If no results exist, draw a conceptual contrast grounded in the supplied method. Avoid drawing hypothetical gains.

**Model.** First sketch the data path in words. For multiple branches, layer-wise injection, recurrence, multiscale blocks or separate training stages, follow [complex architectures](complex-architecture.md) and its named drawing primitives. Test the figure by following one input to its output and, separately, tracing each training loss back to the parameters it updates.

| Topology | Composition | What makes it readable |
|---|---|---|
| Encoder plus new operation | Overview across the page, enlarged operation underneath or to the right | Repeat the same symbol and accent at the two scales. Show the inside of the operation with a patch grid, weights, residuals or an equation. |
| Two modalities or views | Parallel aligned lanes, one visible fusion junction, then a shared trunk | Use real inputs when supplied. Match scales or token positions. Identify shared weights separately from shared features. |
| Pyramid or multiple scales | Fan out by resolution with identical operator alignment, converge at one explicit aggregation | Show receptive fields, tensor shapes and the actual merge operation. |
| Recurrent, diffusion or temporal | Unroll a few steps across a common time axis | Keep state, input, target and gradient paths on fixed tracks. Mark tied weights and omitted repetitions. |
| Teacher, frozen backbone or feedback | Put the inference path first and training-only paths on a second track | Distinguish gradient stops, parameter updates, and forward edges with a local key. Route return edges around the boundary. |
| Staged training | Align stages by the representations passed between them | Show which weights change, and which modules disappear at inference. |

Use the actual model's geometry. An image has spatial extent, a token sequence has order, feature channels have depth and a weight distribution has magnitude. Draw those objects. A chain of interchangeable boxes labeled with module names rarely explains the method. Use boxes for operators and a different mark for states. Keep an uninterrupted primary path, ports aligned, arrowheads in open space and fan-in operations explicit. Avoid decorative arrows, repeated headings, gratuitous shadows and ambiguous crossings. Leave room for labels before placing weights or thumbnails.

**Experiments.** Read [data analysis](data-analysis.md) before comparing raw runs. Pair a controlled comparison with the most informative boundary, ablation or failure. Use a common axis for like quantities. Plot independent points or repeat uncertainty where available. For qualitative evaluation use identical IDs, crop, transform, zoom and color normalization across methods. Record the selection rule and include an adverse example. For representations use the same fitted projection and sample set for comparable plots. Attention maps, masks and reconstructions require actual corresponding arrays. If only aggregates exist, plot the reported points without inventing run-level marks, fits or error bars.

## Drawing toolkit

Compose a fresh script using the skill's scripts directory on the Python import path. Pick the closest worked layout and inspect its render before adapting. For complex architectures, start with [layer-wise injection](../scripts/layered_grounding.py), [multi-scale gating](../scripts/temporal_pyramid.py) or [detached feedback](../scripts/feedback_fusion.py). Use the [complex model guide](complex-architecture.md) for build commands. To preview a simpler model or a whole paper, run from the skill folder into fresh scratch directories.

```sh
uv run --with matplotlib --with numpy scripts/fusion_example.py --outdir previews/fusion
uv run --with matplotlib --with numpy scripts/paper_example.py --outdir previews/study
```

- [Fusion example](../scripts/fusion_example.py) shows two aligned encoders, image and word tokens, a residual route, a distinct training path and a magnified attention calculation. The snowflake encodes frozen weights. The logits grid only describes shape. Its toy weight matrix is computed and labeled separately.
- [Paper example](../scripts/paper_example.py) renders a paired image diagnostic, a model with a shared offset, and an experiment with a counterexample. It also creates Markdown and LaTeX drafts with relative paths and a CSV. Adapt the layout and writing pattern. Keep its simulations out of user work.
- [PaperCanvas](../scripts/paper_canvas.py) uses a top-left origin in physical points. At 72 pt per inch, 495 pt spans 6.875 inches. Use 234 pt for 3.25 inches. Draw at final size. Place inputs with image(), tokens(), stack() or matrix(). Connect block() or junction() objects via .e, .west, .n, .s or .port("w", fraction). Pass explicit waypoints to arrow() for residuals and branches. Add real Matplotlib axes via plot(). Label with limit= to constrain line widths. save() preflights canvas labels and plot bounds, then writes PDF, SVG and PNG. Check edges and all plot annotations visually.

## Build and integrate

- Start from [paper_canvas.py](../scripts/paper_canvas.py) for a fresh, physical-size composition. Read its short API and adapt the [worked example](../scripts/paper_example.py) as code. The example runs its own toy experiment. Never use its outputs or thresholds in a real paper. Use [the existing kits](visuals-and-tables.md) for additional operators or plots.
- Save a project-specific build script alongside the manuscript. Make its inputs and rerun command clear. Use relative paths for the manuscript assets. Export PDF for LaTeX, SVG for editing, and PNG for preview. Keep the same semantic colors, type and line weights across figures. Pick the actual column width and fonts, including CJK glyphs for Chinese. For crowded figures, separate the detailed view or span two columns.
- For LaTeX use graphicx, a figure or figure* as appropriate, a width relative to the enclosing line, a caption then a unique label and a prose reference. For Markdown embed the preview with descriptive alt text, a nearby caption and an explicit prose callout. For other formats place the figure in the document. Use existing numbering and style. Deliver actual assets with source even if the user did not ask for filenames.
- Render at final width. Inspect via an image or PDF viewer. Trace arrows, visually check for collisions, clipping and small type, validate important numbers and examine the page around each float. Check that the paragraph, caption and marks assert the same thing. Fix and rerender before delivery. Record missing checks if a renderer is unavailable.
- When blocked on data, produce whatever the known facts support. State exactly which file, mapping or assumption is missing for the rest. No invented measurements, decorative fake heatmaps, broken image links or empty placeholders. In a purely conceptual paper, an illustrative schematic may cover multiple roles.
