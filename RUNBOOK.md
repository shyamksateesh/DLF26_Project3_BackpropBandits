# RUNBOOK — exact commands, in order

All times are for the Apple M3 Pro (MPS) with **one job at a time**. Run every command from the
repository root with the `grokking` env active. The estimates come from measured pilot speeds:
d = 64 at 15.0–15.4 ms/step, budgeted at 17 ms/step to cover evaluation. Once real runs finish,
the launcher replaces these estimates with the median measured speed.

Total for steps 1–6 is **~14.8 h of compute**, about 5 h under the 20 h budget. Step 8 (optional)
adds ~2.1 h.

**Prevent the Mac from sleeping during long stages:** prefix any long command with
`caffeinate -i`, for example `caffeinate -i python -m src.experiments --stage main`. A stage
that gets interrupted anyway (sleep, Ctrl-C, a dropped session) loses at most the 2,000 steps
since the last checkpoint. Re-run the same command and it picks up where it stopped.

---

### 0. Setup (once, ~5 min)
```bash
conda create -n grokking python=3.11 -y && conda activate grokking
pip install -r requirements.txt
python -m pytest                                   # 68 passed, ~1 min
```

### 1. Pilot slice (~5 min)
```bash
python -m src.experiments --stage pilot
python -m src.analysis                             # writes figures/fig1_canonical (labelled PILOT) + fig4
```
- **Expected:** train accuracy reaches 1.0 within a few hundred steps. Validation stays near 1%
  for several thousand steps, then rises.
- In early 12k-step test runs, seed 0 reached 29% val by step 12k, and seed 1 grokked at about step 9.7k. This
  is why the pilot runs to 18k.
- If val accuracy has not left ~1% by step 18k, stop and investigate before step 3.

### 2. Event rule (no compute)
The report uses `median5`, with `preregistered` as a sensitivity check. The choice was made after
the main runs; see PROPOSAL.md, "Resolution". The analysis takes the rule as a flag, so switching
never needs a re-run.

### 3. Main: regulariser comparison (65 runs, ~9 h 12 min)
```bash
caffeinate -i python -m src.experiments --stage main
```
- Runs go seed by seed: seed 0 of all 13 configs, then seed 1, and so on, about 1 h 50 min per
  seed. You can stop after any seed and still have a balanced comparison.
- A 2-run slice to check everything works:
  `python -m src.experiments --stage main --max-runs 2` (~17 min).

### 4. Ablations: train fraction + width (31 runs, ~4 h 38 min)
```bash
caffeinate -i python -m src.experiments --stage ablation
```
- train_fraction: 25 runs, ~3 h 32 min. 0.5 is shared with main.
- width: 6 runs, ~1 h 06 min. The d = 128 runs take ~17.5 min each. d = 64 is shared with main.

### 5. Controls (6 runs, ~51 min)
```bash
caffeinate -i python -m src.experiments --stage controls
```
- split_control: 3 runs, ~25 min. Compared against main/wd_1.0, seeds 0–2.
- determinism: seed 0 run three times, ~25 min.

Steps 3–5 in one go: `caffeinate -i python -m src.experiments --stage all` (~14 h 47 min,
including the pilot if it has not run yet).

### 6. Analysis (~1 min, no training)
```bash
python -m src.analysis                             # pre-registered event rule
python -m src.analysis --event-rule median5        # spike-tolerant rule (writes the same files)
jupyter nbconvert --to notebook --execute --inplace notebooks/walkthrough.ipynb
```
- Both analysis commands write to `figures/`, so run the one you chose as primary **last**. Or
  pass `--figures-dir figures/median5` to keep both versions.
- Commit `results/runs/**` (metrics.csv, summary.json, config.yaml; about 15 MB in total), plus
  `results/all_runs.csv`, `results/leads.csv` and `figures/`. Checkpoints are gitignored and are
  deleted when a run finishes.

### 7. Sanity checks on the real results (no compute)
- `results/all_runs.csv`: are there 103 rows (102 if you skipped the pilot)? A run that fails
  leaves `error.txt` in its directory, and the stage exits non-zero.
- Does the baseline (regularizers/wd_1.0) grok in 5 of 5 seeds? If not, reproduction is the
  first thing to discuss in the report.
- Check `n_train_acc_spikes` in the summaries. If spikes are frequent after grokking, the
  pre-registered rule will censor or shift t_grok (see PROPOSAL.md).

### 8. Optional, from the contingency budget: long no-regulariser runs (3 runs, ~2 h 07 min)
```bash
caffeinate -i python -m src.experiments --stage extended
```
- Each run is 150k steps.
- Question: does "none" eventually grok, as Power et al.'s Figure 1 suggests, or does it stall
  with its loss at exactly 0 (softmax collapse)?
- Look at `train_zero_loss_frac` in `metrics.csv` and at fig6.

---

**Budget log.** The launcher prints elapsed time after every run.

| Stage | Estimated | Actual | Date |
|---|---|---|---|
| pilot | 5 min | 5 min | 2026-12-07 |
| main | 9 h 12 min | 8 h 34 min | 2026-12-07/08 |
| ablation | 4 h 38 min | 3 h 47 min | 2026-12-08 |
| controls | 51 min | 44 min | 2026-12-08 |
| extended (optional) | 2 h 07 min | not run | |
