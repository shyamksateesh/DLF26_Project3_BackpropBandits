"""Saved results -> figures and tables. Reads only results/runs/**/{summary.json,metrics.csv,config.yaml}.

    python -m src.analysis                      # everything that has data
    python -m src.analysis --results-dir results --figures-dir figures

Any figure whose runs do not exist yet is skipped with a "not yet run" message. Nothing
here ever invents or interpolates data. Figures go to figures/ as PNG (200 dpi) and PDF.
Tables go to figures/tables/ as Markdown and LaTeX.

Pre-registered analysis rules (PROPOSAL.md, approved 2026-12-07) used below:
  * grokking step: val acc >= 95% and stays there to the end; otherwise "did not grok"
  * memorisation step: train acc >= 99% and stays there to the end
  * delay = t_grok - t_mem
  * val onset: first step with val acc >= 10%
  * offline onset of a measure: 10% of its change from t_mem to the end (uses the future)
  * online onset: first of 3 consecutive >3-sigma deviations from a trailing 20-eval window
    after t_mem (uses only the past)
  * a measure "moves first" under a regulariser if its median lead over the val onset is
    > 0 and the bootstrap 95% CI excludes 0
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from src.evaluate import first_crossing, offline_onset, online_onset, summarise_events
from src.utils import FIGURES_DIR, RESULTS_DIR, get_logger, load_yaml

log = get_logger()

MEASURES = {
    "weight_norm": "weight norm ‖θ‖₂",
    "fourier_gini": "Fourier Gini of W_E",
    "train_margin": "train logit margin",
}
REG_ORDER = ["weight_decay", "dropout", "label_smoothing", "norm_constraint", "none"]
REG_LABEL = {"weight_decay": "weight decay", "dropout": "dropout",
             "label_smoothing": "label smoothing", "norm_constraint": "norm constraint",
             "none": "none"}
# Every series gets a distinct marker AND line style, so nothing depends on colour alone.
REG_MARKER = {"weight_decay": "o", "dropout": "s", "label_smoothing": "^",
              "norm_constraint": "D", "none": "X"}
REG_COLOR = {"weight_decay": "#1b6ca8", "dropout": "#d1495b", "label_smoothing": "#edae49",
             "norm_constraint": "#00798c", "none": "#3d3d3d"}
STRENGTH_LINESTYLES = ["-", "--", ":"]
BOOTSTRAP_REPS = 2000
# Which event rule the figures use. "preregistered" = raw accuracies (PROPOSAL.md);
# "median5" = same thresholds after a 5-eval rolling median (spike-tolerant). Events are
# always recomputed from metrics.csv, so switching rules never requires retraining.
EVENT_RULES = {"preregistered": None, "median5": 5}

plt.rcParams.update({
    "font.size": 10, "axes.titlesize": 10, "axes.labelsize": 10, "legend.fontsize": 8,
    "xtick.labelsize": 9, "ytick.labelsize": 9, "figure.dpi": 100,
    "axes.spines.top": False, "axes.spines.right": False,
})


# =========================================================================== loading

def load_runs(results_dir: Path = RESULTS_DIR, event_rule: str = "preregistered") -> pd.DataFrame:
    """One row per *completed* run: identifiers, config fields, events, final metrics.
    Events are recomputed from metrics.csv under `event_rule` (see EVENT_RULES)."""
    if event_rule not in EVENT_RULES:
        raise ValueError(f"event_rule must be one of {sorted(EVENT_RULES)}")
    rows = []
    for summary_path in sorted((Path(results_dir) / "runs").glob("**/summary.json")):
        summary = json.loads(summary_path.read_text())
        cfg = load_yaml(summary_path.parent / "config.yaml")
        block, variant = cfg["name"].split("/", 1) if "/" in cfg["name"] else (cfg["name"], "")
        metrics = load_metrics(summary_path.parent)
        ev = summarise_events(metrics.step, metrics.train_acc, metrics.val_acc,
                              grok_threshold=cfg["metrics"]["grok_threshold"],
                              mem_threshold=cfg["metrics"]["mem_threshold"],
                              smoothing_window=EVENT_RULES[event_rule])
        first_mem = metrics.loc[metrics.train_acc >= cfg["metrics"]["mem_threshold"], "step"]
        ev["t_mem_first"] = first_mem.iloc[0] if len(first_mem) else None
        rows.append({
            "run_id": summary["run_id"], "run_dir": str(summary_path.parent),
            "block": block, "variant": variant, "seed": cfg["seed"], "repeat": cfg["repeat"],
            "reg_type": cfg["regularizer"]["type"], "reg_strength": cfg["regularizer"]["strength"],
            "train_frac": cfg["task"]["train_frac"], "split_mode": cfg["task"]["split_mode"],
            "d_model": cfg["model"]["d_model"], "budget": cfg["train"]["steps"],
            "t_mem": ev["t_mem"], "t_mem_first": ev.get("t_mem_first"), "t_grok": ev["t_grok"],
            "grokked": ev["grokked"], "delay": ev["delay"], "t_val_onset": ev["t_val_onset"],
            "final_train_acc": summary["final"]["train_acc"],
            "final_val_acc": summary["final"]["val_acc"],
            "final_test_acc": summary["final"]["test_acc"],
            "final_zero_loss_frac": summary["final"]["train_zero_loss_frac"],
            "n_train_acc_spikes": summary.get("n_train_acc_spikes"),
            "event_rule": event_rule,
            "n_params": summary["n_params"], "sec_per_step": summary["sec_per_step"],
            "device": summary["device"],
        })
    frame = pd.DataFrame(rows)
    if frame.empty:
        return frame
    for col in ["t_mem", "t_mem_first", "t_grok", "delay", "t_val_onset"]:
        frame[col] = pd.to_numeric(frame[col], errors="coerce")  # None -> NaN, kept as a row
    return frame


def load_metrics(run_dir) -> pd.DataFrame:
    return pd.read_csv(Path(run_dir) / "metrics.csv")


def for_log_axis(metrics: pd.DataFrame) -> pd.DataFrame:
    """Drop step 0, which a log axis cannot show. (Clipping it to step 1 instead would
    draw a misleading straight segment from 1 to the first real evaluation at 50.)"""
    return metrics[metrics.step > 0]


# ---- the shared-cell views: the 50% / d=64 / wd=1.0 cell is reused by three blocks

def baseline_runs(runs: pd.DataFrame) -> pd.DataFrame:
    return runs[(runs.block == "regularizers") & (runs.variant == "wd_1.0")]


def fraction_sweep(runs: pd.DataFrame) -> pd.DataFrame:
    return pd.concat([runs[runs.block == "train_fraction"], baseline_runs(runs)])


def width_sweep(runs: pd.DataFrame) -> pd.DataFrame:
    width_seeds = runs.loc[runs.block == "width", "seed"].unique()
    base = baseline_runs(runs)
    return pd.concat([runs[runs.block == "width"], base[base.seed.isin(width_seeds)]])


# =========================================================================== statistics

def bootstrap_ci(values, statistic=np.median, reps: int = BOOTSTRAP_REPS, seed: int = 0):
    """Percentile bootstrap 95% CI. Fixed RNG seed so tables are reproducible."""
    values = np.asarray(values, dtype=float)
    if len(values) < 2:
        return (np.nan, np.nan)
    rng = np.random.default_rng(seed)
    samples = rng.choice(values, size=(reps, len(values)), replace=True)
    boot = np.apply_along_axis(statistic, 1, samples)
    return (float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5)))


def group_delay_table(frame: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """Per config: how many seeds grokked, and delay statistics over those that did.
    The count is always reported next to the statistics: averaging only the grokked runs
    without saying how many there were would hide censoring."""
    rows = []
    for key, g in frame.groupby(keys, sort=True):
        key = key if isinstance(key, tuple) else (key,)
        grokked = g[g.grokked]
        rows.append({
            **dict(zip(keys, key)),
            "n_runs": len(g), "n_grokked": len(grokked),
            "t_mem_median": g.t_mem.median(),
            "t_grok_mean": grokked.t_grok.mean(), "t_grok_std": grokked.t_grok.std(ddof=1),
            "delay_mean": grokked.delay.mean(), "delay_std": grokked.delay.std(ddof=1),
            "delay_median": grokked.delay.median(),
            "final_test_acc_mean": g.final_test_acc.mean(),
            "budget": g.budget.max(),
        })
    return pd.DataFrame(rows)


def lead_table(runs: pd.DataFrame) -> pd.DataFrame:
    """One row per (grokked run, measure): offline and online onsets and leads."""
    rows = []
    for _, r in runs[runs.grokked & runs.t_mem.notna()].iterrows():
        metrics = load_metrics(r.run_dir)
        for measure in MEASURES:
            off = offline_onset(metrics.step, metrics[measure], r.t_mem)
            on = online_onset(metrics.step, metrics[measure], r.t_mem)
            rows.append({
                "run_id": r.run_id, "block": r.block, "variant": r.variant,
                "reg_type": r.reg_type, "reg_strength": r.reg_strength, "seed": r.seed,
                "measure": measure, "t_mem": r.t_mem, "t_val_onset": r.t_val_onset,
                "t_grok": r.t_grok, "onset_offline": off, "onset_online": on,
                "lead_offline": (r.t_val_onset - off) if off is not None else np.nan,
                "lead_online": (r.t_val_onset - on) if on is not None else np.nan,
                # Under the norm constraint the matrix norm is fixed by construction, so the
                # total weight norm can only move through LayerNorm/bias parameters. Flag it
                # so the report does not read a constrained quantity as a "signal".
                "measure_constrained": r.reg_type == "norm_constraint" and measure == "weight_norm",
            })
    return pd.DataFrame(rows)


def summarise_leads(leads: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (measure, reg_type), g in leads.groupby(["measure", "reg_type"]):
        row = {"measure": measure, "reg_type": reg_type, "n_grokked_runs": len(g)}
        for version in ("offline", "online"):
            lead = g[f"lead_{version}"].dropna()
            lo, hi = bootstrap_ci(lead)
            row[f"n_onset_{version}"] = len(lead)
            row[f"median_lead_{version}"] = lead.median() if len(lead) else np.nan
            row[f"ci_lo_{version}"], row[f"ci_hi_{version}"] = lo, hi
            row[f"frac_leading_{version}"] = (lead > 0).mean() if len(lead) else np.nan
            # Pre-registered criterion: median > 0 and CI excludes 0.
            row[f"moves_first_{version}"] = bool(len(lead) >= 2 and np.median(lead) > 0 and lo > 0)
        rows.append(row)
    return pd.DataFrame(rows)


def prediction_table(leads: pd.DataFrame) -> pd.DataFrame:
    """How well does each measure's onset predict t_grok across runs?
    Spearman rho with bootstrap CI, plus leave-one-config-out linear prediction error."""
    rows = []
    for measure, g in leads.groupby("measure"):
        for version in ("offline", "online"):
            d = g[["variant", "block", f"onset_{version}", "t_grok"]].dropna()
            row = {"measure": measure, "version": version, "n": len(d)}
            if len(d) >= 4 and d[f"onset_{version}"].nunique() > 1:
                x, y = d[f"onset_{version}"].to_numpy(float), d.t_grok.to_numpy(float)
                row["spearman_rho"] = stats.spearmanr(x, y).statistic
                idx = np.arange(len(d))
                rng = np.random.default_rng(0)
                boot = []
                for _ in range(BOOTSTRAP_REPS):
                    s = rng.choice(idx, len(idx), replace=True)
                    if np.unique(x[s]).size > 1 and np.unique(y[s]).size > 1:
                        boot.append(stats.spearmanr(x[s], y[s]).statistic)
                row["rho_ci_lo"], row["rho_ci_hi"] = np.percentile(boot, [2.5, 97.5])
                row["loco_mae"], row["loco_rel_mae"] = _leave_one_config_out(d, version)
            rows.append(row)
    return pd.DataFrame(rows)


def _leave_one_config_out(d: pd.DataFrame, version: str):
    configs = (d.block + "/" + d.variant).to_numpy()
    errors, rel = [], []
    for held_out in np.unique(configs):
        train, test = d[configs != held_out], d[configs == held_out]
        if train[f"onset_{version}"].nunique() < 2:
            continue
        slope, intercept = np.polyfit(train[f"onset_{version}"], train.t_grok, 1)
        pred = intercept + slope * test[f"onset_{version}"]
        errors.extend(np.abs(pred - test.t_grok))
        rel.extend(np.abs(pred - test.t_grok) / test.t_grok)
    return (float(np.mean(errors)), float(np.mean(rel))) if errors else (np.nan, np.nan)


def determinism_table(runs: pd.DataFrame) -> pd.DataFrame:
    """Within-seed spread (same seed re-run) vs between-seed spread (different seeds)."""
    within = runs[runs.block == "determinism"]
    base = baseline_runs(runs)
    between = base[base.seed.isin([0, 1, 2])]
    rows = []
    for label, g in [("same seed, 3 re-runs", within), ("3 different seeds", between)]:
        # First crossing of 95% as well: a run that ends inside a spike gets a very late
        # sustained t_grok, which would look like run-to-run noise when it is not.
        first = _first_val_crossing(g)
        rows.append({"comparison": label, "n_runs": len(g), "n_grokked": int(g.grokked.sum()),
                     "t_grok_values": ", ".join(f"{v:.0f}" for v in g.t_grok.dropna()),
                     "t_grok_mean": g.t_grok.mean(), "t_grok_std": g.t_grok.std(ddof=1),
                     "t_grok_range": g.t_grok.max() - g.t_grok.min(),
                     "first_95_values": ", ".join(f"{v:.0f}" for v in first.dropna()),
                     "first_95_std": first.std(ddof=1)})
    return pd.DataFrame(rows)


def _first_val_crossing(frame: pd.DataFrame, threshold: float = 0.95) -> pd.Series:
    """First step at which raw validation accuracy reaches the threshold, not required to stay."""
    steps = []
    for run_dir in frame.run_dir:
        m = load_metrics(run_dir)
        steps.append(first_crossing(m.step, m.val_acc, threshold))
    return pd.to_numeric(pd.Series(steps, index=frame.index, dtype=object), errors="coerce")


def split_control_table(runs: pd.DataFrame) -> pd.DataFrame:
    ctrl = runs[runs.block == "split_control"]
    base = baseline_runs(runs)
    base = base[base.seed.isin(ctrl.seed.unique())]
    out = group_delay_table(pd.concat([base, ctrl]), ["split_mode"])
    return out


# =========================================================================== figures

def _save(fig, name: str, figures_dir: Path) -> None:
    figures_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(figures_dir / f"{name}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)
    log.info(f"  wrote figures/{name}.png/.pdf")


def _skip(name: str, why: str) -> None:
    log.info(f"  skipped {name}: not yet run ({why})")


def fig1_canonical(runs: pd.DataFrame, figures_dir: Path) -> None:
    base = baseline_runs(runs)
    label = "baseline (wd 1.0, 50% data, d=64)"
    if base.empty:
        base = runs[runs.block == "pilot"]
        label = "PILOT only: baseline config, 12k steps"
    if base.empty:
        return _skip("fig1_canonical", "no baseline or pilot runs")
    fig, ax = plt.subplots(figsize=(6, 3.6))
    for i, (_, r) in enumerate(base.iterrows()):
        m = for_log_axis(load_metrics(r.run_dir))
        steps = m.step  # log axis cannot show step 0
        first = i == 0
        ax.plot(steps, m.train_acc, color="#1b6ca8", ls="--", lw=1.2, alpha=0.8,
                label="train" if first else None)
        ax.plot(steps, m.val_acc, color="#d1495b", ls="-", lw=1.2, alpha=0.8,
                label="validation" if first else None)
        if r.grokked:
            ax.axvline(r.t_grok, color="#d1495b", ls=":", lw=0.8, alpha=0.6,
                       label="grokking step (val ≥95% sustained)" if first else None)
    ax.set_xscale("log")
    ax.set_xlabel("optimisation step (log scale)")
    ax.set_ylabel("accuracy")
    ax.set_ylim(-0.02, 1.02)
    ax.set_title(f"Grokking on a+b mod 97: {label}, {len(base)} seed(s)")
    ax.legend(loc="center left")
    _save(fig, "fig1_canonical", figures_dir)


def _delay_errorbar(ax, table: pd.DataFrame, x_col: str, marker: str, color: str, label: str):
    """Mean ± std delay of the grokked seeds; censored configs drawn as an open marker at the
    budget with an upward arrow. Every point is annotated with k/n grokked."""
    for _, row in table.iterrows():
        x = row[x_col]
        if row.n_grokked > 0:
            ax.errorbar(x, row.delay_mean, yerr=0 if np.isnan(row.delay_std) else row.delay_std,
                        marker=marker, color=color, capsize=3, ms=6, ls="none")
            y = row.delay_mean
        else:
            y = row.budget
            ax.plot(x, y, marker=marker, mfc="white", color=color, ms=7, ls="none")
            ax.annotate("", xy=(x, y * 1.5), xytext=(x, y),
                        arrowprops=dict(arrowstyle="->", color=color))
        ax.annotate(f"{int(row.n_grokked)}/{int(row.n_runs)}", (x, y), textcoords="offset points",
                    xytext=(6, 4), fontsize=7)
    grokked = table[table.n_grokked > 0]
    ax.plot(grokked[x_col], grokked.delay_mean, color=color, lw=1, marker=marker, ms=0,
            label=label)


def fig2_fraction(runs: pd.DataFrame, figures_dir: Path) -> None:
    sweep = fraction_sweep(runs)
    if sweep.train_frac.nunique() < 2:
        return _skip("fig2_fraction", "train-fraction block")
    table = group_delay_table(sweep, ["train_frac"])
    fig, ax = plt.subplots(figsize=(5, 3.6))
    _delay_errorbar(ax, table, "train_frac", "o", "#1b6ca8", "weight decay 1.0")
    ax.set_yscale("log")
    ax.set_xlabel("training fraction of all pairs")
    ax.set_ylabel("grokking delay t_grok − t_mem (steps)")
    ax.set_title("Delay vs training data (mean ± sd of grokked seeds;\n"
                 "k/n = seeds grokked; open marker = none grokked within budget)")
    _save(fig, "fig2_fraction", figures_dir)


def fig3_regularizers(runs: pd.DataFrame, figures_dir: Path) -> None:
    reg = runs[runs.block == "regularizers"]
    if reg.empty:
        return _skip("fig3_regularizers", "regulariser block")
    table = group_delay_table(reg, ["reg_type", "reg_strength"])
    types = [t for t in REG_ORDER if t in set(table.reg_type)]
    fig, axes = plt.subplots(1, len(types), figsize=(2.3 * len(types), 3.4), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, t in zip(axes, types):
        _delay_errorbar(ax, table[table.reg_type == t], "reg_strength", REG_MARKER[t],
                        REG_COLOR[t], REG_LABEL[t])
        ax.set_title(REG_LABEL[t])
        ax.set_xlabel({"weight_decay": "λ", "dropout": "p", "label_smoothing": "ε",
                       "norm_constraint": "α = target/initial norm", "none": ""}[t])
        if t == "none":
            ax.set_xticks([])
    axes[0].set_yscale("log")
    axes[0].set_ylabel("grokking delay (steps)")
    fig.suptitle("Delay by regulariser and strength (mean ± sd over grokked seeds; k/n grokked; "
                 "open marker = none grokked)", fontsize=9)
    fig.tight_layout()
    _save(fig, "fig3_regularizers", figures_dir)


def _representative_runs(runs: pd.DataFrame) -> pd.DataFrame:
    """Seed 0 of the middle strength of each regulariser type (or the only one for 'none')."""
    reg = runs[(runs.block == "regularizers") & (runs.seed == 0)]
    chosen = []
    for t in REG_ORDER:
        g = reg[reg.reg_type == t].sort_values("reg_strength")
        if len(g):
            chosen.append(g.iloc[len(g) // 2])
    return pd.DataFrame(chosen)


def fig4_progress(runs: pd.DataFrame, figures_dir: Path) -> None:
    reps = _representative_runs(runs)
    if reps.empty:
        reps = runs[runs.block == "pilot"]
    if reps.empty:
        return _skip("fig4_progress", "no regulariser or pilot runs")
    rows = ["accuracy"] + list(MEASURES)
    fig, axes = plt.subplots(len(rows), len(reps), figsize=(2.6 * len(reps), 7.2),
                             sharex=True, squeeze=False)
    for j, (_, r) in enumerate(reps.iterrows()):
        m = for_log_axis(load_metrics(r.run_dir))
        steps = m.step
        axes[0, j].plot(steps, m.train_acc, ls="--", color="#1b6ca8", label="train")
        axes[0, j].plot(steps, m.val_acc, ls="-", color="#d1495b", label="val")
        axes[0, j].set_title(f"{REG_LABEL[r.reg_type]} {r.reg_strength:g}" if r.reg_type != "none"
                             else "none", fontsize=9)
        for i, measure in enumerate(MEASURES, start=1):
            ax = axes[i, j]
            ax.plot(steps, m[measure], color="black", lw=1)
            if not np.isnan(r.t_mem):
                off = offline_onset(m.step, m[measure], r.t_mem)
                on = online_onset(m.step, m[measure], r.t_mem)
                if off is not None:
                    ax.axvline(off, color="#00798c", ls="--", lw=0.9,
                               label="onset (offline)")
                if on is not None:
                    ax.axvline(on, color="#edae49", ls="-.", lw=0.9,
                               label="onset (online)")
        for i in range(len(rows)):
            if r.grokked:
                axes[i, j].axvline(r.t_grok, color="#d1495b", ls=":", lw=1.2, label="t_grok")
        axes[-1, j].set_xscale("log")
        axes[-1, j].set_xlabel("step (log)")
    for i, name in enumerate(["accuracy"] + list(MEASURES.values())):
        axes[i, 0].set_ylabel(name, fontsize=8)
    handles, labels = [], []
    for ax in axes.flat:
        for h, l in zip(*ax.get_legend_handles_labels()):
            if l not in labels:
                handles.append(h)
                labels.append(l)
    fig.legend(handles, labels, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("Progress measures over training (seed 0, middle strength); "
                 "dotted red = grokking step", fontsize=9)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    _save(fig, "fig4_progress", figures_dir)


def fig5_prediction(leads: pd.DataFrame, figures_dir: Path) -> None:
    if leads.empty or leads.t_grok.nunique() < 3:
        return _skip("fig5_prediction", "too few grokked runs")
    fig, axes = plt.subplots(2, len(MEASURES), figsize=(3.2 * len(MEASURES), 6.2), squeeze=False)
    for i, version in enumerate(("offline", "online")):
        for j, measure in enumerate(MEASURES):
            ax = axes[i, j]
            d = leads[leads.measure == measure].dropna(subset=[f"onset_{version}"])
            for t in REG_ORDER:
                g = d[d.reg_type == t]
                if len(g):
                    ax.scatter(g[f"onset_{version}"], g.t_grok, marker=REG_MARKER[t],
                               color=REG_COLOR[t], s=22, label=REG_LABEL[t], alpha=0.8)
            if len(d):
                lim = [0, max(d.t_grok.max(), d[f"onset_{version}"].max()) * 1.05]
                ax.plot(lim, lim, color="grey", lw=0.8, ls="--", label="onset = t_grok")
            rho = (stats.spearmanr(d[f"onset_{version}"], d.t_grok).statistic
                   if len(d) >= 4 and d[f"onset_{version}"].nunique() > 1 else np.nan)
            ax.set_title(f"{MEASURES[measure]} ({version})\nSpearman ρ = {rho:.2f}, n = {len(d)}",
                         fontsize=9)
            ax.set_xlabel(f"{version} onset step")
            ax.set_ylabel("actual grokking step")
    axes[0, 0].legend(fontsize=7)
    fig.suptitle("Does a measure's onset predict the grokking step? "
                 "(points above the dashed line: onset came first)", fontsize=9)
    fig.tight_layout()
    _save(fig, "fig5_prediction", figures_dir)


def fig6_failures(runs: pd.DataFrame, figures_dir: Path) -> None:
    failed = runs[~runs.grokked & (runs.block != "pilot")]
    if failed.empty:
        return _skip("fig6_failures", "no completed run failed to grok")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 3.6))
    groups = failed.groupby(["block", "variant"])
    styles = ["-", "--", ":", "-."]
    for k, ((block, variant), g) in enumerate(groups):
        t = g.reg_type.iloc[0]
        for n, (_, r) in enumerate(g.iterrows()):
            m = for_log_axis(load_metrics(r.run_dir))
            kw = dict(color=REG_COLOR[t], ls=styles[k % 4], lw=1, alpha=0.7,
                      label=f"{block}/{variant} ({len(g)} runs)" if n == 0 else None)
            ax1.plot(m.step, m.val_acc, **kw)
            ax2.plot(m.step, m.train_zero_loss_frac, **kw)
    ax1.set_xscale("log")
    ax2.set_xscale("log")
    ax1.set_xlabel("step (log)")
    ax2.set_xlabel("step (log)")
    ax1.set_ylabel("validation accuracy")
    ax2.set_ylabel("fraction of train examples with fp32 loss = 0")
    ax1.set_title("Runs that did not grok within budget (censored)")
    ax2.set_title("Softmax-collapse diagnostic for the same runs")
    ax1.legend(fontsize=6, loc="upper left")
    fig.tight_layout()
    _save(fig, "fig6_failures", figures_dir)


def fig7_survival(runs: pd.DataFrame, figures_dir: Path) -> None:
    reg = runs[runs.block == "regularizers"]
    if reg.empty:
        return _skip("fig7_survival", "regulariser block")
    types = [t for t in REG_ORDER if t in set(reg.reg_type)]
    fig, axes = plt.subplots(1, len(types), figsize=(2.3 * len(types), 3.2), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, t in zip(axes, types):
        g = reg[reg.reg_type == t]
        for k, (strength, gs) in enumerate(g.groupby("reg_strength")):
            budget = gs.budget.max()
            grid = np.linspace(0, budget, 400)
            frac = [(gs.t_grok <= s).sum() / len(gs) for s in grid]  # NaN (not grokked) never counts
            ax.step(grid, frac, where="post", color=REG_COLOR[t],
                    ls=STRENGTH_LINESTYLES[k % 3], label=f"{strength:g} (n={len(gs)})")
        ax.set_title(REG_LABEL[t])
        ax.set_xlabel("step")
        ax.legend(fontsize=7, title="strength", title_fontsize=7)
    axes[0].set_ylabel("fraction of seeds grokked by step")
    fig.tight_layout()
    _save(fig, "fig7_survival", figures_dir)


def fig8_controls(runs: pd.DataFrame, figures_dir: Path) -> None:
    det, ctrl = runs[runs.block == "determinism"], runs[runs.block == "split_control"]
    base = baseline_runs(runs)
    if det.empty and ctrl.empty:
        return _skip("fig8_controls", "control blocks")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8, 3.4))
    if not ctrl.empty:
        b = base[base.seed.isin(ctrl.seed.unique())]
        for x, (label, g, marker) in enumerate([("unordered\n(ours)", b, "o"),
                                                ("random ordered\n(Power/Nanda)", ctrl, "s")]):
            ax1.scatter([x] * len(g), g.t_grok, marker=marker, color="black", s=30)
            for _, r in g.iterrows():
                ax1.annotate(f"s{r.seed}", (x, r.t_grok), xytext=(5, 0),
                             textcoords="offset points", fontsize=7)
        ax1.set_xticks([0, 1], ["unordered\n(ours)", "random ordered\n(Power/Nanda)"])
        ax1.set_xlim(-0.6, 1.6)
        ax1.set_ylabel("grokking step")
        ax1.set_title("Split control (matched seeds)")
    if not det.empty:
        between = base[base.seed.isin([0, 1, 2])]
        for x, (g, marker) in enumerate([(det, "o"), (between, "s")]):
            ax2.scatter([x] * len(g), g.t_grok, marker=marker, color="black", s=30,
                        label="grokking step (sustained)" if x == 0 else None)
            ax2.scatter([x + 0.15] * len(g), _first_val_crossing(g), marker=marker, s=30,
                        facecolors="none", edgecolors="black",
                        label="first crossing of 95%" if x == 0 else None)
        ax2.legend(fontsize=7, loc="upper right")
        ax2.set_xticks([0, 1], ["seed 0, re-run 3×", "seeds 0, 1, 2"])
        ax2.set_xlim(-0.6, 1.6)
        ax2.set_ylabel("grokking step")
        ax2.set_title("MPS non-determinism: within vs between seeds")
    fig.tight_layout()
    _save(fig, "fig8_controls", figures_dir)


def fig9_width(runs: pd.DataFrame, figures_dir: Path) -> None:
    sweep = width_sweep(runs)
    if sweep.d_model.nunique() < 2:
        return _skip("fig9_width", "width block")
    table = group_delay_table(sweep, ["d_model"])
    fig, ax = plt.subplots(figsize=(4.5, 3.4))
    _delay_errorbar(ax, table, "d_model", "o", "#1b6ca8", "weight decay 1.0")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlabel("model width d_model (log₂)")
    ax.set_ylabel("grokking delay (steps)")
    ax.set_title("Delay vs width (k/n grokked)")
    _save(fig, "fig9_width", figures_dir)


# =========================================================================== tables

def to_markdown(frame: pd.DataFrame) -> str:
    """Minimal Markdown table (avoids an extra dependency on `tabulate`)."""
    def cell(v):
        return "–" if (isinstance(v, float) and np.isnan(v)) else str(v)
    lines = ["| " + " | ".join(frame.columns) + " |",
             "|" + "|".join("---" for _ in frame.columns) + "|"]
    lines += ["| " + " | ".join(cell(v) for v in row) + " |" for row in frame.itertuples(index=False)]
    return "\n".join(lines)


def write_table(frame: pd.DataFrame, name: str, figures_dir: Path, caption: str) -> None:
    out = figures_dir / "tables"
    out.mkdir(parents=True, exist_ok=True)
    rounded = frame.copy()
    for col in rounded.select_dtypes("number"):
        rounded[col] = rounded[col].round(3)
    (out / f"{name}.md").write_text(f"<!-- {caption} -->\n" + to_markdown(rounded) + "\n")
    (out / f"{name}.tex").write_text(rounded.to_latex(index=False, na_rep="--", caption=caption,
                                                      label=f"tab:{name}"))
    log.info(f"  wrote figures/tables/{name}.md/.tex")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Regenerate all figures and tables.")
    parser.add_argument("--results-dir", default=str(RESULTS_DIR))
    parser.add_argument("--figures-dir", default=str(FIGURES_DIR))
    parser.add_argument("--event-rule", default="preregistered", choices=sorted(EVENT_RULES),
                        help="grokking/memorisation rule; see EVENT_RULES")
    args = parser.parse_args(argv)
    figures_dir = Path(args.figures_dir)

    runs = load_runs(Path(args.results_dir), event_rule=args.event_rule)
    log.info(f"Event rule: {args.event_rule}")
    if runs.empty:
        log.info("No completed runs found: nothing to analyse yet (not yet run).")
        return
    log.info(f"Loaded {len(runs)} completed runs from {args.results_dir}")
    runs.drop(columns=["run_dir"]).to_csv(Path(args.results_dir) / "all_runs.csv", index=False)

    leads = lead_table(runs[runs.block == "regularizers"])
    fig1_canonical(runs, figures_dir)
    fig2_fraction(runs, figures_dir)
    fig3_regularizers(runs, figures_dir)
    fig4_progress(runs, figures_dir)
    fig5_prediction(leads, figures_dir)
    fig6_failures(runs, figures_dir)
    fig7_survival(runs, figures_dir)
    fig8_controls(runs, figures_dir)
    fig9_width(runs, figures_dir)

    reg = runs[runs.block == "regularizers"]
    if not reg.empty:
        write_table(group_delay_table(reg, ["reg_type", "reg_strength"]), "regularizers",
                    figures_dir, "Grokking by regulariser and strength (delays over grokked seeds)")
    if fraction_sweep(runs).train_frac.nunique() > 1:
        write_table(group_delay_table(fraction_sweep(runs), ["train_frac"]), "train_fraction",
                    figures_dir, "Grokking vs training fraction (weight decay 1.0)")
    if width_sweep(runs).d_model.nunique() > 1:
        write_table(group_delay_table(width_sweep(runs), ["d_model"]), "width", figures_dir,
                    "Grokking vs width (weight decay 1.0, 50% data)")
    if not leads.empty:
        write_table(summarise_leads(leads), "leads", figures_dir,
                    "Lead of each progress measure's onset over the validation onset (steps)")
        write_table(prediction_table(leads), "prediction", figures_dir,
                    "Onset as a predictor of the grokking step")
        leads.to_csv(Path(args.results_dir) / "leads.csv", index=False)
    if (runs.block == "split_control").any():
        write_table(split_control_table(runs), "split_control", figures_dir,
                    "Split comparability: unordered (ours) vs random ordered (Power/Nanda)")
    if (runs.block == "determinism").any():
        write_table(determinism_table(runs), "determinism", figures_dir,
                    "MPS non-determinism: same seed re-run vs different seeds")


if __name__ == "__main__":
    main()
