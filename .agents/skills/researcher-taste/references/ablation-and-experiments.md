# Empirical Rigor & Ablation Study Philosophy

> **Core Thesis**: In Kaiming He's papers, the Experiments section is not a leaderboard dump followed by defensive reviewer-appeasement ablations. It is the **primary scientific argument** of the paper—structured like controlled laboratory physics.

---

## 1. Five Pillars of Kaiming-Style Experiments

### Pillar 1: The Single Default Anchor
- Pick **one** clean, principled default configuration early in Section 4 (e.g., MAE ViT-L, 75% masking, 8-block 512-d decoder, 800 epochs).
- Mark this exact default row with a soft gray highlight across **every** ablation subtable.
- Vary **only one factor per subtable** while holding all other hyperparameters fixed at the default. Never change two knobs simultaneously and claim credit for one.

### Pillar 2: Ablate Mechanisms & Curves, Not Just Binary On/Off Switches
- Weak papers only run `w/o Module A`, `w/o Module B`, `w/o Module C`.
- Strong papers sweep **continuous operating regimes** to understand *why* a choice works:
  - Sweep ratio / depth / width / queue size / momentum coefficient / temperature.
  - Report **multiple complementary probes** (e.g., *Fine-tuning* vs. *Linear Probing*, *Training Error* vs. *Validation Error*, *AP50* vs. *AP75*, *Speed* vs. *Accuracy*) to reveal behavioral phase transitions.
- Example: MAE's decoder depth ablation shows linear probing improves sharply with deeper decoders while fine-tuning stays stable—directly illuminating *where* semantic abstraction lives in the network.

### Pillar 3: Fair, Brutally Strong Baselines
- Re-implement or match baselines under the **exact same training recipe, data augmentation, and compute budget** whenever possible.
- If your method requires a strong augmentation or modern optimizer to work, give the baseline the same recipe first. Never beat a crippled strawman.
- If a simpler variant matches your complex variant within noise (e.g., ±0.1%), **adopt the simpler variant** and proudly report that the extra complexity is unnecessary.

### Pillar 4: Scaling & Transfer as the Truth Test
A genuine scientific principle should survive outside its comfort zone:
1. **Model / Data / Schedule Scaling**: Show that the advantage holds (or widens!) as model size, dataset size, or training epochs scale up.
2. **Cross-Task Transfer**: Evaluate on structurally different downstream tasks (e.g., classification → dense detection/segmentation/keypoint estimation, or synthetic → real-world). If a method only wins on one narrow metric, diagnose why.
3. **Efficiency / Simplicity Accounting**: Report wall-clock training time, FLOPs, or memory alongside accuracy when simplicity is part of the claim (e.g., MAE 3×+ wall-clock speedup).

### Pillar 5: Intellectual Honesty (Showing What Fails)
- Explicitly report negative results, saturation points, and unexpected behaviors:
  - *ResNet*: Reported 1202-layer network getting slightly worse test error than 110-layer on small CIFAR-10 despite ~0 training error, honestly diagnosing dataset-size overfitting.
  - *MAE*: Explicitly analyzed why random masking beats block/grid masking and why pixel-level reconstruction is blurry yet produces superior representations.
- Reviewers trust authors who tell them where the boundary is; they distrust authors who pretend every knob miraculously boosts every metric.

---

## 2. Experiment Design Blueprint (Pre-Run Checklist)

Before burning GPU hours, lay out your full experimental grid:

| Experiment Block | Goal | Required Controls | Output Artifact |
| :--- | :--- | :--- | :--- |
| **E0. Diagnostic (Fig 1)** | Prove the root cause / falsify the myth *before* introducing your full system. | Minimal toy or clean standard benchmark; isolate 1 variable. | 1 crisp 2–4 curve plot |
| **E1. Core Mechanism Ablations (Table 1a–f)** | Prove each design decision is causally justified and identify sweet spots. | Single gray-highlighted default row; change 1 variable per subtable. | 2×3 or 2×2 compact subtable grid |
| **E2. Sensitivity / Scaling Curves (Fig 3–4)** | Show robustness across hyperparams, model sizes, or compute budgets. | Consistent axes; mark default operating point. | Sweet-spot or Pareto frontier plot |
| **E3. System-Level Comparison (Table 2)** | Compare fairly against contemporaneous SOTA. | Report params, FLOPs/NFE/wall-clock, pre-train data, and backbone clearly. | Clean `booktabs` comparison table |
| **E4. Transfer / Generalization (Table 3–4)** | Prove the insight is not benchmark-overfit. | Standard downstream protocols without task-specific hacks. | Multi-task transfer table |
| **E5. Qualitative / Failure Analysis** | Build visual intuition and demonstrate intellectual honesty. | Show representative successes AND honest edge cases / limitations. | Curated comparison grid |

---

## 3. Interpreting Ablation Results (The "So What?" Rule)

Never narrate a table by merely reading numbers aloud (*"When depth is 1, accuracy is 84.8; when depth is 4, accuracy is 84.9..."*). Instead, every ablation paragraph must follow this 3-beat cadence:

1. **Question / Factor**: Name the exact design axis tested in Table X(a).
2. **Empirical Pattern**: State the trend concisely (monotonic gain, U-shaped sweet spot, surprising invariance, or divergence between two metrics).
3. **Mechanistic Takeaway**: Explain *what this tells us about the problem* and confirm the default setting chosen.

---

## 4. Input Check & Output Contract

- **Before designing an experiment grid**, confirm (or mark `[TBD]`): (1) the single Default Anchor configuration, (2) primary + complementary probe metrics, and (3) available compute/data budget so baselines remain fair.
- **Standard Deliverable Structure**:
  1. **Locked Default Anchor** (exact model, data, schedule, and hyperparameters that will be gray-highlighted in every subtable).
  2. **Single-Variable Ablation Matrix (`E0`–`E5`)** with explicit control variables and expected mechanism curves (not just binary on/off toggles).
  3. **Fairness, Scaling & Transfer Plan** (matched-recipe baseline checks, scaling axes, downstream transfer tasks, and anticipated failure/boundary checks).
  4. **3-Beat Takeaway Skeleton** (when analyzing existing numbers, write the *Question → Pattern → Mechanistic Takeaway* prose rather than reading cells aloud).
