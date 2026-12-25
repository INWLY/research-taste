# Problem Formulation (Kaiming Moves)

State who would change a decision and why. Choose the move that best separates rival explanations; skip moves that manufacture a story or hide constraints.

## 1. Six Kaiming Moves

| Move | Trigger | Action | Falsification check | Classic cue |
|---|---|---|---|---|
| **1. Myth-killing diagnostic** | Popular folk explanation lacks isolation | Build the smallest test where folk cause fails | State what result would preserve the folk claim | *ResNet*: higher train error challenges overfitting-only |
| **2. Conceptual unification** | Field split into ad-hoc tricks or brute force | Define orthogonal axes over competing methods | Does the gap survive alternative axes or a stronger peer? | *MoCo*: dict size vs. consistency |
| **3. Cross-domain gap** | Porting a paradigm from Domain A to B | List 2–3 physical/signal differences; adapt each | Test whether literal translation actually fails | *MAE*: redundancy & pixel semantics → 75% mask |
| **4. Peeling the onion** | SOTA pipeline bloated with legacy tricks | Strip components one by one until performance breaks | Record the exact collapse point and recipe | *DDM / JiT*: back to DAE & manifold `x`-pred |
| **5. Surgical decoupling** | Legacy design entangles two sub-problems | Separate them with the smallest mathematical cut | Test each cut independently at matched cost | *Mask R-CNN*: class-agnostic sigmoid + RoIAlign |
| **6. Plain baseline** | New loss/principle masked by heavy tricks | Pair the focal change with the simplest carrier | Cross-architecture gaps alone cannot isolate cause | *RetinaNet*: matched loss contrast for imbalance |

## 2. Prior-work checks & compact brief

- Search by mechanism (including aliases), contemporary work, and contradictory findings. Check primary methods, tables, and dates; separate contemporaneous from later work. If limited to supplied papers, bound novelty claims to that set.
- Try to find a paper that already answers the question. Give it the strongest fair interpretation; state what remains unresolved. If nothing remains, recommend replication, a boundary test, or stopping.
- **2-axis maps are optional:** define axes independently of the proposed method, allow overlap and unknown cells, and source every placement. Empty cells are hypotheses, never proof of novelty.

Use this 6-line brief internally when useful:
1. Decision and affected population.
2. Observed anomaly, source, and strongest comparator.
3. Competing explanations with distinct observable predictions.
4. Closest prior answer and remaining uncertainty.
5. Cheapest diagnostic, fixed controls, budget, and stopping rule.
6. Smallest justified intervention (or reason to defer).

## 3. Red flags & calibration

| Anti-pattern | Symptom | Reframe |
|---|---|---|
| **Module soup (A+B+C)** | Loosely linked blocks giving +0.3% each | Strip to the highest-leverage mechanism and unify |
| **Solution seeking problem** | "Apply trendy X to Y" without a bottleneck | Show what fails when porting X naively |
| **Over-complicated theory** | Long post-hoc math for an ad-hoc heuristic | Replace with a sharp diagnostic and clear intuition |
| **Benchmark overfitting** | Gains only on one dataset after heavy tuning | Test across tasks, scales, and plain baselines |
| **SOTA via compute** | +0.4% using 4× compute or extra data | Control compute/data; prove a structural advantage |

*Calibration:* Distinguish ad-hoc module soup from justified systems/hardware co-design (e.g., kernel fusion, distributed scheduling). When systems complexity is the contribution, check whether each piece addresses a profiled bottleneck rather than forcing an artificial 15-line reduction.

## 4. Return a decision

Lead with the verdict, decisive evidence, and the missing fact that could reverse it. For a Figure 1 proposal, specify the comparison, axes, units, rival predictions, and falsifying outcome. Never draw anticipated results as measurements.
