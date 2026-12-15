"""Exercise the analysis pipeline end to end.

The run directories built here are SYNTHETIC TEST FIXTURES written to a pytest temp
directory: hand-made sigmoid curves with known grokking steps, so we can check that
analysis.py recovers what we planted. They never touch results/ or figures/ and are
never presented as results.
"""
import json

import numpy as np
import pandas as pd
import pytest
import yaml

from src import analysis
from src.evaluate import summarise_events
from src.train import METRIC_COLUMNS
from src.utils import deep_merge, load_base_config

STEPS = np.arange(0, 30000 + 1, 50)


def _write_fake_run(root, block, variant, seed, reg, t_grok, overrides=None, leaf=None):
    """Synthetic run: memorises by step 500; val accuracy is a sigmoid centred at t_grok
    (or flat at chance if t_grok is None); weight norm starts falling 2000 steps earlier."""
    cfg = deep_merge(load_base_config(), overrides or {})
    cfg.update(name=f"{block}/{variant}", seed=seed, regularizer=reg)
    run_dir = root / "runs" / block / variant / (leaf or f"seed{seed}")
    run_dir.mkdir(parents=True)
    yaml.safe_dump(cfg, open(run_dir / "config.yaml", "w"))

    train_acc = np.clip(STEPS / 500, 0, 1)
    if t_grok is None:
        val_acc = np.full(len(STEPS), 0.01)
        norm = np.full(len(STEPS), 80.0)
    else:
        val_acc = 1 / (1 + np.exp(-(STEPS - t_grok) / 300))
        norm = 80 - 40 / (1 + np.exp(-(STEPS - (t_grok - 2000)) / 300))
    frame = pd.DataFrame({c: 0.0 for c in METRIC_COLUMNS}, index=range(len(STEPS)))
    frame["step"], frame["train_acc"], frame["val_acc"] = STEPS, train_acc, val_acc
    frame["test_acc"], frame["weight_norm"] = val_acc, norm
    frame["matrix_norm"] = norm
    frame["fourier_gini"] = 0.1 + 0.5 * val_acc
    frame["train_margin"] = 5 + 10 * val_acc
    frame.insert(0, "run_id", f"{block}/{variant}/seed{seed}")
    frame.to_csv(run_dir / "metrics.csv", index=False)

    events = summarise_events(frame.step, frame.train_acc, frame.val_acc)
    events["t_mem_first"] = events["t_mem"]
    summary = {"run_id": f"{block}/{variant}/seed{seed}", "config_hash": "fixture",
               "events": events, "n_params": 1, "sec_per_step": 0.01, "device": "fixture",
               "final": {k: float(frame[k].iloc[-1]) for k in METRIC_COLUMNS if k != "step"}}
    (run_dir / "summary.json").write_text(json.dumps(summary))


@pytest.fixture
def fake_results(tmp_path):
    wd = {"type": "weight_decay", "strength": 1.0}
    for seed, t in enumerate([9000, 10000, 11000]):
        _write_fake_run(tmp_path, "regularizers", "wd_1.0", seed, wd, t)
        _write_fake_run(tmp_path, "regularizers", "dropout_0.3", seed,
                        {"type": "dropout", "strength": 0.3}, t + 5000)
        _write_fake_run(tmp_path, "regularizers", "none", seed, {"type": "none", "strength": 0}, None)
        _write_fake_run(tmp_path, "train_fraction", "frac_0.3", seed, wd, t * 2,
                        {"task": {"train_frac": 0.3}})
        _write_fake_run(tmp_path, "split_control", "random_ordered", seed, wd, t - 1000,
                        {"task": {"split_mode": "random_ordered"}})
    for rep, t in enumerate([9500, 9800, 10100]):
        _write_fake_run(tmp_path, "determinism", "baseline_seed0", 0, wd, t, {"repeat": rep},
                        leaf=f"seed0_rep{rep}")
    return tmp_path


def test_load_runs_recovers_planted_events_and_keeps_failures(fake_results):
    runs = analysis.load_runs(fake_results)
    base = analysis.baseline_runs(runs).sort_values("seed")
    # sigmoid centred at t crosses 0.95 at t + 300*ln(19) ~ t + 883 -> first eval >= that
    assert base.t_grok.tolist() == [9900, 10900, 11900]
    none = runs[runs.variant == "none"]
    assert len(none) == 3 and not none.grokked.any() and none.t_grok.isna().all()


def test_delay_table_counts_censored_runs(fake_results):
    runs = analysis.load_runs(fake_results)
    table = analysis.group_delay_table(runs[runs.block == "regularizers"], ["reg_type"])
    none = table[table.reg_type == "none"].iloc[0]
    assert none.n_runs == 3 and none.n_grokked == 0 and np.isnan(none.delay_mean)


def test_weight_norm_leads_in_planted_data(fake_results):
    runs = analysis.load_runs(fake_results)
    leads = analysis.lead_table(runs[runs.block == "regularizers"])
    summary = analysis.summarise_leads(leads)
    wn = summary[(summary.measure == "weight_norm") & (summary.reg_type == "weight_decay")].iloc[0]
    # The norm was planted to move 2000 steps before val accuracy: both versions must see a lead.
    assert wn.median_lead_offline > 0 and wn.median_lead_online > 0
    # The margin was planted to move *with* val accuracy: it must not show a large lead.
    mg = summary[(summary.measure == "train_margin") & (summary.reg_type == "weight_decay")].iloc[0]
    assert mg.median_lead_offline < wn.median_lead_offline


def test_main_writes_every_figure_and_table(fake_results, tmp_path):
    figures = tmp_path / "figs"
    analysis.main(["--results-dir", str(fake_results), "--figures-dir", str(figures)])
    for name in ["fig1_canonical", "fig2_fraction", "fig3_regularizers", "fig4_progress",
                 "fig5_prediction", "fig6_failures", "fig7_survival", "fig8_controls"]:
        assert (figures / f"{name}.png").exists(), name
    for table in ["regularizers", "train_fraction", "leads", "prediction", "split_control",
                  "determinism"]:
        assert (figures / "tables" / f"{table}.md").exists(), table
        assert (figures / "tables" / f"{table}.tex").exists(), table
    assert (fake_results / "all_runs.csv").exists()


def test_main_with_no_results_does_nothing(tmp_path):
    (tmp_path / "runs").mkdir()
    analysis.main(["--results-dir", str(tmp_path), "--figures-dir", str(tmp_path / "figs")])
    assert not (tmp_path / "figs").exists()
