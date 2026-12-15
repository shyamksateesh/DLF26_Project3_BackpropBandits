# NOTES — literature and method in plain language

Status: Phase 1 literature pass (2026-12-07). The notes on the three core papers are based on
the full text of their arXiv HTML versions. **Venues are not yet verified.** None of the arXiv pages lists a venue,
and DBLP blocked automated lookup. Before the report cites any venue, check it on OpenReview. Not
yet confirmed: Nanda et al. and Omnigrok appeared at ICLR 2023, and Power et al. at an
ICLR 2022 workshop. Until then, cite the arXiv versions below.

---

## 1. Power et al. — the original grokking paper

**Citation.** Alethea Power, Yuri Burda, Harri Edwards, Igor Babuschkin, Vedant Misra.
*Grokking: Generalization Beyond Overfitting on Small Algorithmic Datasets.* arXiv:2201.02177, 2022.
https://arxiv.org/abs/2201.02177 (code: https://github.com/openai/grok)

**Claim.** On small algorithmic datasets (binary operation tables), a network can reach ~100% train
accuracy long before validation accuracy leaves chance. Validation accuracy then rises sharply,
sometimes 10³× more steps later. Steps-to-generalise grows rapidly as the training fraction shrinks.

**Setup.**
- Decoder-only transformer: 2 layers, width 128, 4 heads, "about 4·10⁵ non-embedding parameters".
- Tokens: `a ∘ b = c`, each symbol an abstract token. Loss and accuracy are computed on the answer
  only.
- Optimiser: AdamW, lr 1e-3, β = (0.9, 0.98), weight decay 1, 10-step linear warmup, no annealing.
- Batches: **minibatch 512** (or half the training set if smaller). Full batch appears only as an
  ablation.
- Budget: 10⁵ updates by default. The Figure 1 runs used 10⁶ updates.
- Split: a uniformly random fraction of all equations goes to training and the rest to validation.
  **Commutative pairs get no special handling.**

**Results relevant to us.**
- Figure 1 shows x/y mod 97 with 50% training data: train accuracy is near perfect before 10³
  steps, and validation approaches perfect only near 10⁶ steps. **These Figure 1 runs used Adam
  with no weight decay.** So in the original paper grokking happens *without* weight decay, but it
  takes ~10⁶ steps.
- The paper reports no separate steps-to-generalise numbers for modular addition. Its Figure 1
  centre panel uses the S5 group product.
- Figure 2 (left), S5 product, 10⁵ steps, metric = validation accuracy at the end of the budget.
  It compares full-batch Adam, Adam, gradient noise, residual dropout 0.1, weight decay 1, weight
  decay toward the initialisation, two learning rates, and weight noise. Weight decay helps most:
  it "more than halv[es] the amount of samples needed". Dropout and noise also help, and some
  generalisation occurs with no regularisation at high data fractions.

**What we reproduce / test.** We reproduce the qualitative curve shape: memorisation, a long plateau
at chance, then a sharp rise. We do this for a+b mod 97 at 50% data. Our setup differs from Power et
al. in three ways: full batch instead of minibatch, a smaller width (see PROPOSAL), and a split that
keeps commutative pairs together. **Power et al. already ran a regulariser comparison**, so ours is
not new in kind. It differs in metric: we measure the *delay* to a fixed threshold, not accuracy at
the end of the budget. It also differs in task (addition, not S5), adds strength sweeps and seeds,
and includes label smoothing and a norm constraint, which Power et al. did not test.

## 2. Nanda et al. — progress measures via mechanistic interpretability

**Citation.** Neel Nanda, Lawrence Chan, Tom Lieberum, Jess Smith, Jacob Steinhardt.
*Progress measures for grokking via mechanistic interpretability.* arXiv:2301.05217, 2023.
https://arxiv.org/abs/2301.05217

**Claim.** A network trained on modular addition learns a specific algorithm. It embeds a and b as
sines and cosines at a few "key frequencies", combines them using trig identities, and reads off
a+b. Because the algorithm is known, progress toward it can be measured continuously. Under these
measures, grokking is not sudden. There are three phases: memorisation, then circuit formation,
then cleanup. The jump in test accuracy happens during cleanup, after the generalising circuit
already exists.

**Setup.**
- Modulus p = 113. One-layer ReLU transformer: d = 128, 4 heads, MLP 512, learned positional
  embeddings, **no LayerNorm**, untied embed/unembed.
- Input `a b =`, with the loss read at the `=` position.
- 30% training data. **Full-batch** AdamW, lr 1e-3, weight decay 1. Betas are not stated.
- 40k epochs (one epoch is one step, because training is full batch). 5 seeds.

**Results relevant to us.**
- Phases in the main run: memorisation 0–1.4k, circuit formation 1.4k–9.4k, cleanup 9.4k–14k.
  Test accuracy is near 100% after ~10k.
- Progress measures:
  - restricted loss and excluded loss, which need the known algorithm and its key frequencies;
  - the Gini coefficient of per-frequency norms of W_E and W_L, which measures Fourier sparsity;
  - the sum of squared weights.
- Which measures move before the jump: the sum of squared weights *falls during circuit formation,
  before the test-accuracy jump*. Fourier-sparsity Gini rises slowly at first and then quickly
  *during cleanup*, so it is roughly concurrent with the jump rather than ahead of it. The paper
  gives no quantitative lead time and uses one main run for this analysis.
- Weight decay ablation (Appendix D.1, λ = 0, one seed shown): no grokking within 40k epochs, and
  the circuit does not form.
- Weight decay strength changes the grokking time.
- Data fraction: grokking occurs at 30–50%, and ≥60% generalises immediately. The appendix is
  inconsistent about whether 20% generalises.
- **Dropout (p = 0.2 or 0.5) in place of weight decay also groks. ℓ1 regularisation never groks.**
  This is a single-setting result, but it already shows that weight decay is not uniquely
  necessary.
- Fourier method: take the DFT of W_E along the token axis, then the ℓ2 norm along the model axis,
  to get one norm per frequency. Frequencies k and p−k have equal norms.

**What we test against.** Whether weight norm or embedding Fourier sparsity moves *before*
validation accuracy. Nanda et al. say weight norm does and Gini mostly does not. We test this across
many runs and across different regularisers, and we measure the lead quantitatively. We do not
compute restricted or excluded loss, because they need the key frequencies identified per run. That
is too expensive to do across the sweep and is not a "cheap scalar".

## 3. Liu, Michaud, Tegmark — Omnigrok (the weight-norm account)

**Citation.** Ziming Liu, Eric J. Michaud, Max Tegmark. *Omnigrok: Grokking Beyond Algorithmic
Data.* arXiv:2210.01117, 2022. https://arxiv.org/abs/2210.01117
(This is not the same paper as Liu, Kitouni, Nolte, Michaud, Tegmark, Williams, *Towards
Understanding Grokking: An Effective Theory of Representation Learning*, NeurIPS 2022,
arXiv:2205.10343. That venue is stated on its arXiv page.)

**Claim (the "LU mechanism").** Plot training loss against the total weight norm *w*, minimising over
weight directions at each fixed norm. Training loss is L-shaped: it is flat at large norms.
Test loss is U-shaped, with a best "Goldilocks" norm w_c. Initialisation at w₀ > w_c lets the model
fit the training data at large norm while test performance stays poor. Regularisation then shrinks
the norm toward w_c. Under weight decay γ, w(t) ≈ w₀e^(−γt), so the time to generalise scales as
ln(w₀/w_c)/γ ∝ 1/γ.

**Setup relevant to us.** For modular addition they reuse Nanda's model: one layer, d = 128,
p = 113, 30% data, AdamW lr 1e-3, weight decay 1.

**Results relevant to us.**
- "Constraining optimization to hold model weight norm constant", together with a smaller
  initialisation scale (α = 0.8 × the default norm), "almost eliminat[es] grokking". Train and test
  accuracy rise together.
- They say the constraint is applied by rescaling the weights to the target norm after each
  unconstrained step. The text does not say which parameters are included or what weight decay
  was used.
- Appendix C: grokking time scales as roughly 1/γ across about two orders of magnitude of weight
  decay.
- They compare no other regularisers. Dropout and label smoothing are not mentioned.

**What we test against.**
- (a) An explicit norm constraint is one of our regulariser arms. Omnigrok predicts it *removes*
  the delay rather than producing grokking, and we test that prediction.
- (b) If the 1/γ scaling holds, our three weight-decay strengths should give delays in ratio of
  roughly 10 : 3.3 : 1.
- (c) Omnigrok makes weight norm the cause. So our progress-measure question becomes concrete:
  does the norm also lead when weight decay is absent?

## 4. Related work on grokking without weight decay

These notes are based on the abstracts only. Details need checking against the full papers.

- Prieto, Barsbey, Mediano, Birdal. *Grokking at the Edge of Numerical Stability.* arXiv:2501.04697,
  2025. Without regularisation, models push logits until float32 softmax rounds to exactly 0/1
  ("Softmax Collapse"). Gradients then vanish and learning stalls. Mitigating this (StableMax,
  ⊥Grad) gives grokking without regularisation. **Directly relevant:** in our no-weight-decay pilot,
  train loss printed as exactly 0.0 by step 1000. A "none fails" result could therefore be a
  float32 artefact rather than evidence that regularisation is needed. See PROPOSAL, Risk 1.
- Thilak et al. *The Slingshot Mechanism.* arXiv:2206.04817, 2022. Without explicit regularisation,
  grokking under adaptive optimisers coincides with cyclic norm "slingshots". Our baseline pilots
  show occasional spikes in train loss, which may be related.
- Kumar, Bordelon, Gershman, Pehlevan. *Grokking as the Transition from Lazy to Rich Training
  Dynamics.* arXiv:2310.06110. Grokking can occur with no regularisation when training moves from
  lazy to feature-learning dynamics.
- Varma, Shah, Kenton, Kramár, Kumar. *Explaining grokking through circuit efficiency.*
  arXiv:2309.02390, 2023. The generalising circuit gets larger logits per unit of parameter norm.
  This is why norm pressure favours it, and it links logit margin to the mechanism.

**Implication for our angle.** The literature already shows that weight decay is *not strictly*
necessary: Power et al. Figure 1, Nanda's dropout result, Prieto, Kumar. So "is weight decay
necessary?" has a known "no" in some settings. Our contribution is narrower and measurable. In a
single matched setup with a fixed budget, we ask how large the grokking delay is under each
regulariser, and whether the cheap progress measures lead the jump *in the same way under every
regulariser*. If the weight norm leads only under weight decay, it is a fingerprint of weight decay,
not a general predictor of grokking.

---

## Method in plain language

### The task and the split (`src/data.py`)
- **The examples.** Every pair (a, b) with 0 ≤ a, b < 97 is one example, and the answer is
  (a + b) mod 97. That gives 97² = 9,409 examples and 97 possible answers, so chance accuracy is
  about 1%.
- **What gets split.** We hold out *pairs*, not individual tokens. In the default `unordered`
  mode we shuffle unordered pairs {a, b}, so (a, b) and (b, a) always land on the same side.
  Otherwise the model could answer a held-out (a, b) by remembering (b, a) from training, and
  generalisation would be partly fake. Power and Nanda do not do this. The `random_ordered`
  mode reproduces their split, for the split control.
- **Train fraction.** A fraction `train_frac` of the groups goes to training. The held-out
  groups are halved:
  - **Validation** defines the grokking step.
  - **Test** is only read for the final accuracy we report.

  No hyperparameter is tuned on either half. The test half exists so we report a number that
  played no part in defining any event.
- **Pairing across arms.** The split depends only on the seed, so seed *s* sees exactly the same
  split in every arm, and the comparisons are paired.

### The model (`src/model.py`)
- A 2-layer, pre-LayerNorm, decoder-only transformer: d = 64, 4 heads, MLP 256, ReLU, learned
  positional embeddings. It has 112,865 parameters.
- The input is three tokens `[a, b, =]`, and the answer is read from the last position.
- The blocks are written out by hand so that every parameter has a readable name. That is what
  lets us point at W_E for the Fourier measure and at the matrices for the norm constraint.

### Training (`src/train.py`)
- Full-batch AdamW: lr 10⁻³, β = (0.9, 0.98), constant learning rate, 30,000 steps.
- An evaluation every 50 steps records:
  - loss, accuracy, logit margin and the softmax-collapse fraction on train, val and test;
  - the total weight norm, the matrix-only norm, and the Fourier Gini of W_E.
- Evaluation runs in `eval()` mode, so dropout is off: we measure the function, not a noisy
  sample of it.
- The reported loss is always plain cross-entropy, even in label-smoothing runs, so loss
  curves are comparable across arms.

### The five regularisers: one flag, one code path
`regularizer.type` and `regularizer.strength` in the config select the arm. Every other line of
training is identical.

| type | what changes | everything else |
|---|---|---|
| `weight_decay` | AdamW decoupled decay λ on all parameters (as in Power and Nanda) | — |
| `dropout` | dropout p on attention probabilities and on both residual branches | weight decay 0 |
| `label_smoothing` | cross-entropy target smoothed by ε | weight decay 0 |
| `norm_constraint` | after each step, rescale the matrix group to α·(its initial norm) | weight decay 0 |
| `none` | nothing | weight decay 0 (plain Adam) |

Fairness:
- Parameter count, data, optimiser and step budget are identical in every arm. Dropout adds no
  parameters.
- **What cannot be matched is "strength":** λ, p, ε and α are not on a common scale. So we
  compare each regulariser across its own range and never claim that two arms used "equal
  amounts" of regularisation.
- Label smoothing changes the objective. Its training loss cannot reach 0, and the logit margin
  it prefers is bounded. So the *margin* progress measure means something different in that arm.

### Deviation: how exactly the norm constraint works
Omnigrok describes rescaling "the model weights back to their original norm after each
unconstrained optimization step". It does not say which parameters are included. Our choices:
- **Included:** every parameter with ≥ 2 dimensions. These are the token and positional
  embeddings, the attention QKV and output projections, the MLP matrices, and the unembedding:
  110,976 of 112,865 parameters.
- **Excluded:** LayerNorm gains and biases, and every bias.
  - Rescaling LayerNorm gains rescales activations directly rather than "weights".
  - Biases are not the capacity that the norm argument is about.
- **Target:** α times the group's norm *at initialisation*, with α ∈ {0.3, 0.5, 0.8}. The model
  is put on that sphere before step 1, so α < 1 also means a smaller effective initialisation.
  That matches Omnigrok's "reduce the initialisation scale and constrain".
- **Consequence for the progress measures:** under this arm the matrix norm is fixed by
  construction. The *total* weight norm can move only through LayerNorm and bias parameters.
  The lead tables flag this (`measure_constrained`), and we do not read a constrained quantity
  as a predictive signal.

### Progress measures (logged every 50 steps; none uses held-out labels)
1. **Weight norm**: the L2 norm of all parameters. Omnigrok's account says this must come down
   for the model to generalise.
2. **Fourier Gini of W_E:**
   - Take the 97 number-token rows of the embedding.
   - Apply a DFT along the token axis, then take the L2 norm across model dimensions. This gives
     one magnitude per frequency k = 1…48. The constant k = 0 is dropped, and k and 97 − k
     have equal magnitudes.
   - Take the Gini coefficient of those 48 magnitudes. 0 means energy is spread across all
     frequencies; values near 1 mean a few frequencies dominate.
   - Nanda et al. found that the generalising algorithm uses only a few key frequencies.
3. **Train logit margin**: the correct-class logit minus the largest wrong logit, averaged over
   the training set.

Also logged: the **softmax-collapse fraction**, the share of training examples whose float32
loss is exactly 0 (Prieto et al. 2025).

### Events and the two lead analyses (`src/evaluate.py`, `src/analysis.py`)
- **Grokking step:** the first evaluation with val accuracy ≥ 95% after which it stays ≥ 95%
  until the end of the run. Runs that do not get there are *censored* at 30k steps. They are
  kept and counted, never dropped.
- **Memorisation step t_mem:** the same rule applied to train accuracy, with a 99% threshold.
- **Delay:** t_grok − t_mem.
- **Validation onset:** the first step with val accuracy ≥ 10%.
- **Offline onset of a measure:** the first step after t_mem at which the measure has covered
  10% of its total change from t_mem to the end of the run.
  - This uses the run's final value, so it answers "does the measure lead the jump?", not
    "could we have known in advance?".
- **Online onset:** the first of 3 consecutive evaluations that each lie more than 3 standard
  deviations from the mean of the trailing 20 evaluations (1,000 steps). Only windows that
  start after t_mem count, and the std has a floor of 10⁻³·|mean|.
  - It uses only the past, so it answers "can we see it coming?".
  - A steady straight-line trend does *not* trigger it (the next point is ~1.8 std from the
    window mean), and neither does a single noisy point (3 in a row are needed). It reacts
    to a change in *rate*.
- **"Moves first":** the median lead over the validation onset is > 0 and the bootstrap 95% CI
  excludes 0.

### Event rules and loss spikes (found in Phase 3; primary rule: `median5`, decided 2026-12-08)
Full-batch Adam produces isolated loss spikes. For one evaluation, train accuracy can fall to
~0.1–0.2, and it recovers within 50 steps. These are probably what Thilak et al. call the
"slingshot". A single spike late in training resets any "stays above threshold until the end"
rule. So every event is computed twice:
- **`preregistered`:** the rules above, applied to the raw accuracies.
- **`median5`:** the same rules after a centred rolling median over 5 evaluations (250 steps).
  This removes spikes shorter than about 2 evaluations and leaves the grokking jump itself in
  place.

Events are recomputed from `metrics.csv` whenever the analysis runs, so switching rules never
requires retraining. See PROPOSAL.md, "Open decision".

### Known engineering facts about this machine (M3 Pro, MPS, torch 2.14.1)
- **Not bit-reproducible.** The seed fixes initialisation and the split, but GPU kernels are not
  deterministic, so two runs of the same seed diverge. The determinism control measures by how
  much. On CPU, a resumed run matches an uninterrupted one exactly; a test checks this.
- **No speed-up from parallel jobs.** Two concurrent jobs each slow to about 2× per step, so
  runs are executed one at a time.
- **A conversion bug.** On an MPS tensor, `t.to("cpu", torch.float64)` returns NaN. Move to CPU
  first, then convert.
- **Initial loss is ~4.73, not ln 97 = 4.575.** At initialisation the logits are nearly the same
  for every input, so the argmax falls on a few classes. Each predicted distribution is still
  close to uniform, with entropy at 95–98% of ln 97. That is expected, not a bug.
