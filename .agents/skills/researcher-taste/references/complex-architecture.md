# Drawing complex architectures

Read this when a diagram has several paths, stages, scales, training updates or a nontrivial internal operation. Follow [paper figures](paper-figures.md) for manuscript integration. Use [architecture.py](../scripts/architecture.py) with [paper_canvas.py](../scripts/paper_canvas.py) for named components and visual checks. Adapt the topology to the actual research.

## Identify what has to survive simplification

Start from the model's forward method, actual configuration, shapes and loss code, or a provided method description. Record the ordered producers and consumers of each critical state. Include layer indices, token counts, strides, pooling, projection, shared weights, frozen modules, training paths, and iteration indices when material. Leave unknown dimensions symbolic. A diagram should let a reader reconstruct the decisive operation.

Make a small internal list of **indispensable edges** from that evidence before drawing. Examples include an early feature bypass, representation from layer 4 injected at layer 8, or a mask from step t that affects t+1. List the particular operands of each merge. Compare the rendered paths and exported graph against these independently identified dependencies. A plausible picture of a different network is a failure.

## Study the closest composition

Inspect any project reference at native resolution. Extract its hierarchy, flow direction, miniature evidence and line routing. Avoid tracing its artwork or borrowing its labels and results. These lessons from the original local collection work without the files.

| Reference cue | Use when | Transfer to the new figure |
|---|---|---|
| GUIDE, ae4425 | Conditioning at several depths | Align unlike towers by the actual pairs of injection depths. Carry token colors across lanes. Expand a single gate at the side. |
| PMST, 8b1897 | Signal transform and a scale pyramid | Align the stage headings. Distinguish spans by spacing, weight by magnitude, and the final reduction by its mathematical symbol. Show data before and after the transform on shared axes. |
| Customized Fusion, 9c9c60 | Dual branches and feedback | Use a mirrored pair of lanes, a common consumer and an outer return track. Mark where the return is used and at which iteration. Separate losses from the inference loop. |
| SADL, 84ce61 and d07452 | Small architectural intervention | Show the parent computation once. Expand the affected term with the same symbol, color, input and output ports. Separate stop-gradient from parameter sharing. |
| Multi-VQGAN, 4d9759 and FMLR, 1b3862 | Comparisons and training stages | Align unchanged inputs, distinguish what is optimized in each stage and expose the changed interface. Pair masks with their actual images. |
| Video selection, b64fb4 and AuEmoChat, 998359 | A sequence changes form | Retain item identity through the transform. Show the real allocation, selected frames or typed tokens. Make omissions explicit and count outputs. |

## Draw at two scales

1. Choose one direction for the overview. Align repeated elements. Put long residuals and feedback in their own lanes before placing labels. Use smooth fans for split paths, distinct ports at joins, and a visible junction for a shared wire. Label cycles with time or iteration. A dashed link should have one defined meaning within a panel.
2. Use color by data source or operation, with light grounds for groups and darker small accents. A token strip, slanted stack, image, per-scale waveform or 2D array should reveal a real property. Make the most distinctive part visually specific. Numbers and colored intensities need data. With shapes only, use schematic planes and label dimensions. Never imply measured attention, images, predictions or weights using demo data.
3. Place a detail next to or below the overview. Keep the same symbols, operation order and direction. Replace an opaque block with an understandable transformation. Show what makes a gate, where it multiplies, what is added, and how the update returns. For a known repeated structure, expand one instance and mark the others by index.
4. Render, inspect and revise. Read the diagram at a glance and again at print size. Trace every skip, operand, training-only edge and example input. Inspect crossing wires, clipped curves, arrowheads, equation scripts, token alignment, visual balance and text clarity. Separate a crowded mechanism into a companion figure before reducing the type.

## Build from parts

Use physical points. On a 6.875-inch page use 495 pt. Set the skill's scripts directory on the Python import path. Put the custom script beside the manuscript and give a reproducible command. Here is a small routing example that can be adapted.

```python
from architecture import Architecture, SKY, IRIS
c = Architecture(234, 84)
c.layer("x", 5, 37, 45, 21, "Input", SKY, shape=("T", "d"))
c.layer("f", 76, 37, 51, 21, "Filter", IRIS, shape=("T", "d"))
c.merge("add", 157, 47.5, "+", shape=("T", "d"))
c.link("x", "f")
c.link("f", "add")
c.link("x", "add", "nn", via=((27.5, 16), (157, 16)), color=SKY)
c.layer("y", 182, 37, 47, 21, "Output", SKY)
c.link("add", "y")
c.require(("x", "add"), ("f", "add"), ("add", "y"))
c.save("figures/residual")
```

- The two letters in `link` identify the source and destination sides (n, s, e, w). Use `at=(.25,.75)` for fractional ports, `curve=True` for smooth fans, or explicit `via` waypoints for exterior routes. Use `kind="feedback"` for an outer return path and `kind="training"` for a dashed loss path. Add `stop_gradient=True` independently for double bars. Choose their position with `stop_at=.3`, a fraction of path length. Explain the iteration and symbols in the figure.
- Use `region` for backgrounds, `layer` for operators, `merge` for junctions, `chips` for tokens, `planes` for channel stacks and `spark` with common limits for traces. Register an occupied composite once with `register(name, box, ...)`. The audit checks named parts, not unregistered decoration.
- Put project-specific facts such as frozen modules and weight sharing in `c.model` and in the diagram. Call `c.require(("g1", "stage2", "feedback"))` for a required directed edge and kind. When all producers are known, also check the exact set for each consumer as in [feedback fusion](../scripts/feedback_fusion.py).
- Export PDF, SVG, PNG and a JSON inventory of named nodes and connections with `save`. Inspect the JSON against the forward pass. Checks reject overlapping components, centerlines through other registered components or labels, merges with fewer than two operands and unlike declared shapes at + or ⊙. Show any necessary broadcast, projection or resizing. The inventory describes the drawing. It cannot infer the actual network or guarantee every arrowhead and crossing is clear.
- Supply `placed_width=3.25` to `save` if the drawing will be placed at 3.25 inches instead of its native width. It runs [check_svg.py](../scripts/check_svg.py) on typeset text, including math subscripts. For a 6.5 pt floor, a math label with a first-level subscript often needs 9.5–10 pt at final size. Inspect skipped text, the PDF and the manuscript at actual size.

## Executable layouts

Use [layered_grounding.py](../scripts/layered_grounding.py) directly only for a matching architecture. The two streams consume co-registered views and a prompt, with a trainable injection after each listed pair of block ends. The cross-attention queries are language states. A sigmoid of a linear map of those states gates the visual update before residual addition. The example uses a square patch grid per view, a token-logit head and no final unshown layers.

```json
{
  "vision_ends": [2, 5, 8], "language_ends": [4, 8, 12],
  "prompt": "Describe the foreground.",
  "bands": ["Left", "Right"], "images": ["left.png", "right.png"],
  "grid": 4, "freeze_vision": true, "freeze_language": false
}
```

Give 2–5 strictly increasing pairs, 1–4 already aligned views of equal dimensions, a grid side of 1–12 patches and a short literal prompt. The freeze flags refer to the two backbones. Gates remain trainable. Patch rows and the language token strip are schematic. Paths are relative to the JSON. Use `python scripts/layered_grounding.py --config model.json --outdir figures` with Matplotlib and NumPy installed. Use `--demo` instead of `--config` only for the synthetic preview. When the method differs, modify the drawing code, caption and validation together. Do not silently drop extra taps or infer frozen status.

[temporal_pyramid.py](../scripts/temporal_pyramid.py) provides an executable synthetic filter, three dilations and softmax gates, with all traces drawn from one forward pass. Use `python scripts/temporal_pyramid.py --outdir preview` to study the structure. Replace the computation and all data-dependent marks together for actual work.

[feedback_fusion.py](../scripts/feedback_fusion.py) depicts a two-pass image fusion model described entirely by its operations. Use `python scripts/feedback_fusion.py --outdir preview`. It routes detached guidance along the outside, distinguishes per-pass features from shared weights, and opens the fusion block into two complementary gate paths. The feature planes convey structure without invented image content or predictions.
