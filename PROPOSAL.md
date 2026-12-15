# PROPOSAL — Is weight decay necessary for grokking, and can we see it coming?

CS-GY 6953 Deep Learning, Project 3, Fall 2026. Status: **finalised 2026-12-07 with four amendments** (see "Amendments" at the end). The design was
written before any project code. The pilot numbers below come from a throwaway script, `pilot/pilot_grokking.py`, and its logs are in `pilot/`.

## Research question (one sentence)

On a+b mod 97, a matched comparison varies only the regulariser. Does each regulariser (weight decay, dropout, label smoothing, an explicit weight-norm constraint, or none) produce grokking, with what delay, and does any cheap, label-free progress measure move before validation accuracy does?

## Baseline and the result it reproduces

- **Task.** (a + b) mod 97 over all 97² ordered pairs. 50% of pairs train. The held-out pairs are
  split evenly into **validation**, which defines the grokking step, and **test**, which gives the
  final accuracy we report. The split is drawn over *unordered* pairs, so (a, b) and (b, a) are
  always on the same side.
- **Model.** A 2-layer pre-LayerNorm transformer with d = 64, 4 heads and MLP 256. It has
  **112,865 parameters (~10⁵)**. Input tokens are `[a, b, =]` and we read out at `=`.
- **Optimiser.** Full-batch AdamW, lr 1e-3, β = (0.9, 0.98), weight decay 1.0, constant lr.
- **Reproduces.** The qualitative grokking curve of Power et al. (2022): train accuracy near 100%
  early, a long plateau at chance validation accuracy, then a sharp rise. It also reproduces the
  full-batch, weight-decay-driven timescale of Nanda et al. (2023), where grokking comes ~10⁴ steps
  after memorisation.
- **Deviations from Power et al. (stated, not hidden).**
  - Full batch rather than minibatch 512.
  - d = 64 rather than 128. We targeted ~10⁵ parameters, and d = 128 has 4.2·10⁵. d = 128
    stays in the width ablation, which keeps a direct link to Power's size.
  - The commutativity-safe split.
  - Addition rather than division, matching the task Nanda studied.

## Evidence that grokking reproduces (pilot, MPS, seed 0, baseline config)

| step | train acc | val acc | train loss | val loss | ‖θ‖₂ |
|---:|---:|---:|---:|---:|---:|
| 0 | 0.009 | 0.009 | 4.73 | 4.71 | 84.2 |
| 1,000 | **1.000** | 0.003 | 0.147 | 7.42 | 39.6 |
| 3,000 | 1.000 | 0.012 | 0.027 | 6.10 | 29.9 |
| 5,000 | 1.000 | 0.031 | 0.009 | 5.34 | 32.2 |
| 7,000 | 1.000 | 0.217 | 0.036 | 2.92 | 32.4 |
| 9,000 | 1.000 | 0.918 | 0.023 | 0.63 | 29.3 |
| 10,000 | 0.999 | **0.987** | 0.146 | 0.25 | 28.7 |
| 11,000 | 1.000 | 1.000 | 0.009 | 0.011 | 26.4 |

This is the full Power-style shape. Memorisation is done by step 1k. Validation stays at chance or
below until ~5k, then rises to 99% by 10k. In this pilot, "val" means all held-out pairs; there is
no test split yet. Raw log: `pilot/pilot_d64_seed0.json`.

- **Provisional grokking steps.** Both baseline seeds grokked. The steps below use our
  sustained-95% definition but are computed only within each short pilot window, with evaluation every 100
  steps:

  | seed | train acc ≥ 99% first reached | grokking step | pilot ended at | final val acc |
  |---:|---:|---:|---:|---:|
  | 0 | step 200 | **10,800** | step 11,400 | 1.000 |
  | 1 | step 200 | **8,600** | step 12,000 | 1.000 |

  Sustained-95% means val accuracy reaches 95% and stays there. Seed 1 log: `pilot/pilot_d64_seed1.json`.
- **Train accuracy can drop after it first reaches 99%.** Seed 1 later fell to 0.93 at step 1k.
  These look like the transient loss spikes seen in Thilak et al. (2022). So t_mem should be
  defined as a sustained crossing too. We define t_mem = first step at which train acc ≥ 99% and
  stays there, using the same rule as the grokking step.

- **No weight decay** (seed 0, wd = 0, 6k steps, cut off by the pilot time cap):
  - Train loss reaches exactly 0.0 in float32 by step 1k.
  - Validation accuracy stays at 0.2–0.4%, which is below chance.
  - ‖θ‖ grows from 84 to 91.
  - This is consistent with memorisation and no generalisation within 6k steps. It says nothing
    about 10⁵–10⁶ steps (see Risk 1).

Two engineering observations from the pilot:

1. **MPS is not bit-reproducible.** Seed 1 run twice gave different trajectories: train accuracy at
   step 1k was 0.9996 in one run and 0.934 in the other. The seed fixes initialisation and split,
   but not the exact path. This is one more reason the headline results need several seeds.
2. **Initial loss is 4.73, not ln 97 = 4.575.** The default output-layer initialisation gives
   non-uniform logits. Phase 3 will either shrink the readout initialisation or assert with a
   stated tolerance. We will decide this in Phase 3 and document it.

## What prior work already did, and how the angle is adjusted

Details and citations are in NOTES.md.

- **Power et al. ran a regulariser comparison.** It was on the S5 group product and measured
  validation accuracy at the end of a fixed budget. They found weight decay best and dropout and
  noise helpful.
- **Nanda et al. showed dropout (p = 0.2, 0.5) can replace weight decay**, and that ℓ1 cannot.
- **Omnigrok showed a fixed-norm constraint removes the delay.**
- **Power's own Figure 1 groks with no weight decay**, using Adam over 10⁶ steps. So our
  initial premise that grokking "largely vanishes" without weight decay comes from Nanda's 40k-epoch,
  one-seed ablation, not from Power. Without weight decay, grokking slows by orders of magnitude;
  it is not shown to be impossible.

**Adjusted angle.** "Is weight decay necessary?" already has a qualified "no" in the literature.
Our contribution is the matched, quantitative version on one task. We measure **delay**, not final
accuracy, across strength sweeps and 5 seeds, and add label smoothing, which none of the three
papers tested. The sharper question sits on top of that. Under Omnigrok, weight norm is the
mechanism, and Nanda reports it moving early. **Does the norm (or Fourier sparsity, or margin)
still lead the jump when the regulariser is not weight decay?** If it leads only under weight decay,
it is a fingerprint of the optimiser, not a general predictor.

## The extension, concretely

**Held fixed in every run:**
- architecture and parameter count (except in the width block);
- the data split: the split seed equals the run seed, so seed *s* sees the same split in every arm
  and the comparison is paired;
- optimiser, lr, betas, full batch;
- the step budget: 30,000 steps for every run;
- evaluation cadence: every 50 steps.

**Varied (one factor per block):**

| Arm | Mechanism | Strengths (pre-registered) | weight decay |
|---|---|---|---|
| Weight decay | AdamW decoupled decay | λ ∈ {0.3, 1.0, 3.0} | λ |
| Dropout | attention + residual + MLP dropout | p ∈ {0.1, 0.3, 0.5} | 0 |
| Label smoothing | smoothed CE target | ε ∈ {0.05, 0.1, 0.2} | 0 |
| Norm constraint | rescale whole-model ‖θ‖₂ to α·‖θ₀‖₂ after each step | α ∈ {0.3, 0.5, 0.8} | 0 |
| None | plain Adam | — | 0 |

Strength choices:
- Weight decay: log-spaced around the baseline. Omnigrok predicts delay ∝ 1/λ.
- Dropout: brackets Nanda's 0.2 and 0.5.
- Label smoothing: the conventional range.
- Norm constraint: brackets the norm the weight-decay pilot settles at (~0.35·‖θ₀‖) and Omnigrok's
  α = 0.8. Calibrating this from a pilot is disclosed here.

Strengths are not comparable across types. We compare each type's behaviour across its own range,
not "equal strength".

**Measured per run:**
- **Accuracy and loss:** train, val and test accuracy and loss every 50 steps.
- **t_mem:** the first step at which train accuracy ≥ 99%.
- **t_grok:** the first evaluation step at which val accuracy ≥ 95% and stays ≥ 95% to the end of
  training, or null if the run does not grok.
- **Delay:** t_grok − t_mem.
- **Progress measures, every 50 steps, none of which uses held-out labels:**
  1. ‖θ‖₂ over all parameters.
  2. Fourier Gini of the embedding: take the DFT of the 97 number-token rows of W_E along the
     token axis, compute the norm per frequency for k = 1…48 (merging k and 97−k, excluding DC),
     then the Gini coefficient of those 48 norms.
  3. Mean train logit margin: the correct logit minus the largest wrong logit.
- **Softmax-collapse diagnostic:** the fraction of training examples whose float32 loss is exactly 0.

**Pre-registered lead analysis.** These rules are fixed now and change only with team approval.
- For each grokked run and each measure *m*, the onset t_m is the first step after t_mem at which
  *m* has moved 10% of the way from m(t_mem) to m(end).
- The validation onset t_val is the first step at which val accuracy ≥ 10%.
- The lead is t_val − t_m. A measure "moves first" under a given regulariser if the median lead
  across seeds is > 0 and the bootstrap 95% CI excludes 0.
- Prediction (Figure 5): the Spearman correlation of t_m against t_grok across all grokked runs,
  plus a linear fit evaluated leave-one-config-out.
- Caveat: onset uses m(end), so this measures whether the measure *leads*, not true real-time
  forecasting. We will say so in the report.

## Experiment matrix and measured cost

Timing was measured in the pilot on MPS (M3 Pro), steady state, full batch, one job at a time:
- d = 32: 8.2 ms/step
- d = 64: 15.4 ms/step (this includes evaluation every 100 steps)
- d = 128: 32.0 ms/step

Two concurrent jobs each slowed to 28.5–29.3 ms/step, so there is **no throughput gain from
parallelism**, and runs go one at a time. CPU is 7.7× slower than MPS at d = 128 (118.6 vs
32.0 ms/step at 500 steps, start-up included). For progress measures and evaluation every 50
steps, we budget +10%: **17 ms/step at d = 64, giving 30k steps ≈ 8.5 min per run.**

Changes from our initial ~77-run plan:
- (a) "None" has no strength, so the regulariser block has 4 × 3 + 1 = **13 configs**, not 15.
- (b) The baseline is the λ = 1.0 weight-decay cell, and the train-fraction and width blocks share
  their 50% / d = 64 cell with it, so shared runs are not paid for twice.
- (c) Spare budget goes to seeds before anything else. The headline blocks get **5 seeds**.

| Block | Configs | Seeds | New runs | Est. min/run | Est. hours |
|---|---|---|---:|---:|---:|
| Baseline reproduction (= weight decay λ = 1 cell) | 1 | 5 | (in next row) | 8.5 | — |
| Regulariser comparison | 13 | **5** | 65 | 8.5 | 9.2 |
| Train-fraction sweep {0.2, 0.3, 0.4, 0.5*, 0.6, 0.7}, weight decay λ = 1 | 5 new | **5** | 25 | 8.5 | 3.5 |
| Width ablation d ∈ {32, 64*, 128}, weight decay λ = 1, 50% | 2 new | 3 | 6 | 4.5 / 17.5 | 1.1 |
| Progress measures | logged in all runs | — | 0 | — | 0 |
| **Total** | | | **96** | | **≈ 13.8 h** |

\* shared with the baseline cell.

Arithmetic:
- 65 × 8.5 = 553 min
- 25 × 8.5 = 213 min
- 3 × 4.5 + 3 × 17.5 = 66 min
- Total 832 min ≈ 13.8 h

That leaves **~6 h of the 20 h budget**. Proposed uses, in order:
1. A 15% contingency for reruns and timing variance (~2 h).
2. One long **no-regularisation** run per seed for 3 seeds, at 150k steps ≈ 43 min each ≈ 2.1 h.
   This tests whether "none" eventually groks, as Power's Figure 1 suggests, or stalls in softmax
   collapse.
3. If time remains, raise the width block to 5 seeds (+0.9 h).

A 5-minute slice is available: `--stage pilot` will run 1 seed of the baseline for 5k steps.

## Failure-case probe (Task 3, by design)

Two regimes are expected to break:
- **Too little data:** train fraction 0.2, and possibly 0.3. Nanda reports no grokking at ≤ 20%
  within 40k steps.
- **No regularisation:** the "none" arm.

Both are expected to memorise without generalising inside 30k steps. We report them as censored
results (Figure 6), not as missing data.

## What would falsify the hypotheses

- **H1: "Weight decay is special".** Falsified if any non-weight-decay arm groks in ≥ 3 of 5 seeds
  at some strength within 30k steps. Nanda's dropout result suggests it will be falsified.
- **H2: "Omnigrok: a norm constraint removes the delay".** Falsified if the norm-constraint arms
  show a plateau comparable to weight decay, meaning a median delay within 2× of the λ = 1 delay.
- **H3: "A cheap measure predicts grokking".** Falsified for measure *m* if its lead is ≤ 0 or its
  CI includes 0 under most regularisers, or if its Spearman correlation with t_grok has a CI that
  includes 0. A measure that leads only under weight decay counts as *not general*.

## Risks and responses

1. **Softmax collapse confounds "none fails".**
   - Risk: in the no-weight-decay pilot, train loss hit exactly 0.0 in float32. Prieto et al.
     (2025) show this can stop learning for numerical reasons. A "none / weak regulariser does not
     grok" result could then be a float32 artefact rather than evidence about regularisation.
   - Response: log the zero-loss fraction in every run and annotate failures where it is high. Run
     the long "none" runs from the contingency above. In the report, frame such failures as "did
     not grok within budget, with numerical collapse present", not as "cannot grok".
   - Note: MPS has no float64, so a float64 control would need CPU at ~8× cost. We will not run it
     unless we decide to, and we will say so.
2. **Censoring at the step budget.**
   - Risk: the weakest strengths (λ = 0.3, possibly dropout 0.1 and label smoothing 0.05) and low
     data fractions may not grok within 30k. Omnigrok's 1/λ scaling puts λ = 0.3 near ~30k, right
     at the budget edge. A mean delay over only the runs that grokked would be biased low.
   - Response: report censoring explicitly. Plot the "fraction of seeds grokked by step t" curve,
     a survival-style curve, next to the delays. Never average only the runs that grokked without
     giving the count. If a whole arm is censored, the contingency can extend that one arm to 60k
     steps across all its seeds. That decision is made from the grokked/not-grokked counts, not from
     the delay values.

## Design decisions to settle before implementation

1. **Use d = 64 (~1.1·10⁵ params) as the baseline width**, rather than Power's d = 128. d = 128
   stays in the width ablation.
2. **Use the 13-config regulariser block** and the strength grids above.
3. **Use a 30k-step budget and 5 seeds** on the regulariser and fraction blocks (~13.8 h).
4. **Fix the pre-registered lead-analysis rules** (the 10% onset, the val-onset definition, the
   bootstrap CI).
5. **Keep the commutativity-safe split**, which is stricter than Power and Nanda, rather than match
   their random split.
6. **Create a fresh pinned conda env** rather than reuse an existing one.

---

## Amendments (2026-12-07)

We adopted the proposal as written: d = 64, the 13-config regulariser block, 30k steps
× 5 seeds, the pre-registered lead rules, the commutativity-safe split, and a fresh pinned
env. We added four amendments and one correction:

1. **Norm constraint, specified precisely.**
   - The constraint acts on every parameter with ≥ 2 dimensions: the token and positional
     embeddings, the attention QKV and output projections, the MLP matrices, and the unembedding.
   - LayerNorm gains and biases are excluded, and so are all biases.
   - After every optimiser step, this group is rescaled so its joint L2 norm equals α times its
     initial norm. The model also starts on that sphere.
   - Weight decay is 0 in this arm.
   - Documented as a deviation in NOTES.md.
2. **Online lead analysis**, reported alongside the offline one.
   - The online onset is the first of 3 consecutive evaluations that each lie more than 3
     standard deviations from the mean of the trailing 20-evaluation (1,000-step) window. Only
     windows that start at or after t_mem count.
   - The standard deviation has a floor of 10⁻³·|mean|.
   - The detector uses only past values.
   - Offline onset answers "does it lead?". Online onset answers "can we see it coming?".
3. **Split-comparability control.** The baseline cell is rerun for 3 seeds with Power and
   Nanda's random ordered-pair split (`configs/split_control.yaml`, ~25 min).
4. **MPS non-determinism control.** Seed 0 is run 3 times and its within-seed spread is
   compared with the spread across seeds 0–2 (`configs/determinism.yaml`, ~25 min).

**Correction.** The initial loss does not have to equal ln 97. The test now asserts:
- the initial loss is within 10% of ln 97;
- every predicted distribution, and their average, has entropy ≥ 90% of ln 97.

The readout initialisation is unchanged.

## Open decision found in Phase 3: loss spikes versus the "sustained" rules

**What we saw.** Full-batch AdamW produces isolated, single-evaluation loss spikes. In the
Phase 3 pilot (seed 0, 12k steps), train accuracy fell from 1.00 to between 0.12 and 0.97 at
8 separate evaluations after memorisation, and recovered within 50 steps each time. Validation
accuracy dipped at the same moments.

**Consequences:**
- **t_mem is already broken in that pilot.** "Train accuracy ≥ 99% and stays there" gives
  t_mem = 11,650. Under the first-crossing reading it is 150.
- **The pre-registered grokking step is exposed to the same failure.** A single spike after
  grokking would push t_grok to the step after that spike.

**What the code does now.** Nothing is lost whichever rule we pick, because events are
recomputed from `metrics.csv` and no retraining is needed.
- `analysis.py` computes both the pre-registered rule and a spike-tolerant variant: the same
  thresholds applied after a 5-evaluation (250-step) centred rolling median.
- The pre-registered rule is the default (`--event-rule preregistered`).
- `summary.json` stores both variants, plus a count of the spikes.

**The choice.** Which rule is primary? The recommendation at this stage was `median5` for both
t_mem and t_grok, with the raw rule reported as a sensitivity check, ideally settled before
looking at the main results.

**Resolution (2026-12-08): `median5` is primary.** We made the decision *after* the main runs
had finished, and the report says so. The reason is that under the pre-registered rule, a late
spike put t_mem and t_grok at the same step for all five wd = 1.0 seeds (27.9k–29.8k, delay ≈ 0),
right at the 30k budget. The pre-registered outputs are kept in `figures/preregistered/`.

**Remaining limitation.** `median5` only removes isolated spikes. In 5 of the 48 runs whose
validation accuracy ever reached 95%, spikes were dense enough to push the `median5` t_grok far
past the first crossing: width d = 128 seeds 1 and 2 (seed 2 is scored as not grokked), the
determinism re-run seed0_rep2, train_fraction 0.4 seed 3 and 0.6 seed 2. None of the main
regulariser runs is affected.
