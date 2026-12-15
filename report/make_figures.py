"""Figures for the report, drawn only from results/runs/**/metrics.csv.

    python -m report.make_figures        # run from the repo root

Event times use the `median5` rule, as in the report. Every seed is drawn, and runs that did
not grok are shown at the step budget with open markers rather than left out.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.analysis import (baseline_runs, for_log_axis, fraction_sweep, lead_table, load_metrics,
                          load_runs, width_sweep)
from src.evaluate import first_crossing, median_smooth

OUT = Path(__file__).parent / "figures"
BUDGET = 30000
BLUE, RED, GOLD, TEAL, GREY = "#1b6ca8", "#c8374a", "#d98e04", "#00798c", "#3d3d3d"
ARMS = [("wd_1.0", "weight decay 1.0", BLUE, "-"), ("dropout_0.3", "dropout 0.3", RED, "--"),
        ("ls_0.1", "label smoothing 0.1", GOLD, "-."), ("norm_0.5", "norm constraint 0.5", TEAL, ":"),
        ("none", "none", GREY, (0, (5, 1, 1, 1, 1, 1)))]
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times"],
                     "mathtext.fontset": "stix", "font.size": 9, "axes.titlesize": 9,
                     "axes.labelsize": 9, "legend.fontsize": 7.5, "xtick.labelsize": 8,
                     "ytick.labelsize": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42, "axes.linewidth": 0.7})


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(OUT / f"{name}.png", dpi=200, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def smooth(steps, values):
    """Rolling median (5 evaluations) to hide one-evaluation spikes. The first 250 steps stay raw:
    accuracy changes so fast there that a centred window would distort the curve."""
    return np.where(np.asarray(steps) <= 250, np.asarray(values), median_smooth(values, 5))


def accuracy_curves(ax, group, title):
    """Raw accuracy faint, 5-evaluation rolling median on top; one pair of lines per seed."""
    for i, (_, r) in enumerate(group.iterrows()):
        m = for_log_axis(load_metrics(r.run_dir))
        for col, color, ls, label in [("train_acc", BLUE, "--", "train"),
                                      ("val_acc", RED, "-", "validation")]:
            ax.plot(m.step, m[col], color=color, lw=0.4, alpha=0.18)
            ax.plot(m.step, smooth(m.step, m[col]), color=color, ls=ls, lw=1.1, alpha=0.85,
                    label=label if i == 0 else None)
    ax.set(xscale="log", xlabel="training step", ylim=(-0.02, 1.03), title=title)


def fig_baseline(runs):
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.5, 2.25), sharey=True)
    accuracy_curves(a, baseline_runs(runs), "(a) Our split: $(a,b)$ and $(b,a)$ kept together")
    accuracy_curves(b, runs[runs.block == "split_control"], "(b) Standard random split")
    b.axhline(0.5, color=GREY, lw=0.7, ls=":")
    b.text(11000, 0.42, "50%", fontsize=7.5, color=GREY)
    a.set_ylabel("accuracy")
    a.legend(loc="center left", frameon=False)
    fig.tight_layout(w_pad=1.5)
    save(fig, "baseline_and_split")


def seed_points(ax, x, group, value, color, marker="o"):
    """One marker per seed; censored seeds sit at the budget line with open markers."""
    group = group.sort_values("seed")
    jitter = np.linspace(-0.2, 0.2, len(group)) if len(group) > 1 else [0]
    for dx, (_, r) in zip(jitter, group.iterrows()):
        done = r.grokked and not np.isnan(r[value])
        ax.plot(x + dx, r[value] if done else BUDGET, marker, ms=3.8, mew=0.9, color=color,
                mfc=color if done else "white", alpha=0.9)
    done = group[group.grokked]
    if len(done):
        ax.plot([x - 0.3, x + 0.3], [done[value].median()] * 2, color="black", lw=1.2)
    ax.annotate(f"{len(done)}/{len(group)}", (x, 47000), ha="center", fontsize=7.5)


def fig_regularizers(runs):
    reg = runs[runs.block == "regularizers"]
    layout = [("weight_decay", r"weight decay $\lambda$", BLUE, "o"), ("dropout", "dropout $p$", RED, "s"),
              ("label_smoothing", r"label smoothing $\epsilon$", GOLD, "^"),
              ("norm_constraint", r"norm constraint $\alpha$", TEAL, "D"), ("none", "none", GREY, "X")]
    fig, ax = plt.subplots(figsize=(6.5, 2.45))
    x, ticks, labels = 0, [], []
    for t, name, color, marker in layout:
        start = x
        for s, g in reg[reg.reg_type == t].groupby("reg_strength"):
            seed_points(ax, x, g, "delay", color, marker)
            ticks.append(x)
            labels.append("–" if t == "none" else f"{s:g}")
            x += 1
        ax.annotate(name, ((start + x - 1) / 2, 0), xycoords=("data", "axes fraction"),
                    xytext=(0, -24), textcoords="offset points", ha="center", color=color, fontsize=8.5)
        x += 0.6
    ax.axhline(BUDGET, color=GREY, lw=0.7, ls=":")
    ax.set(yscale="log", ylim=(150, 70000), ylabel="delay $t_{grok}-t_{mem}$ (steps)")
    ax.set_xticks(ticks, labels)
    save(fig, "regularizers")


def fig_progress(runs):
    reg = runs[(runs.block == "regularizers") & (runs.seed == 0)].set_index("variant")
    fig, axes = plt.subplots(1, 4, figsize=(6.9, 2.0))
    for variant, label, color, ls in ARMS:
        r = reg.loc[variant]
        full = load_metrics(r.run_dir)
        m = for_log_axis(full)
        series = [m.val_acc, m.weight_norm / full.weight_norm.iloc[0], m.fourier_gini, m.train_margin]
        for ax, y in zip(axes, series):
            y = smooth(m.step, y)
            ax.plot(m.step, y, color=color, ls=ls, lw=1.1, label=label)
            if r.grokked:
                i = int(np.searchsorted(m.step, r.t_grok))
                ax.plot(r.t_grok, y[i], "*", color=color, ms=8, mec="black", mew=0.5, zorder=5)
    for ax, title in zip(axes, ["(a) validation accuracy", r"(b) $\|\theta\|_2$ / initial",
                                "(c) Fourier Gini of $W_E$", "(d) train logit margin"]):
        ax.set(xscale="log", title=title, xlabel="step")
        ax.set_xticks([100, 1000, 10000])
    axes[1].set_yscale("log")
    axes[1].set_yticks([0.3, 1, 3, 10], ["0.3", "1", "3", "10"])
    axes[1].minorticks_off()
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.09),
               columnspacing=1.2, handlelength=2.2)
    fig.tight_layout(w_pad=0.6)
    save(fig, "progress")


def fig_onsets(leads):
    fig, axes = plt.subplots(1, 3, figsize=(6.5, 2.1), sharey=True)
    shapes = {"wd_1.0": (BLUE, "o", "weight decay 1.0"), "dropout_0.1": ("#e58a96", "s", "dropout 0.1"),
              "dropout_0.3": (RED, "^", "dropout 0.3"), "dropout_0.5": ("#7a1626", "D", "dropout 0.5")}
    for ax, (measure, title) in zip(axes, [("weight_norm", "(a) weight norm"),
                                           ("fourier_gini", "(b) Fourier Gini"),
                                           ("train_margin", "(c) train margin")]):
        d = leads[leads.measure == measure]
        for v, (color, marker, label) in shapes.items():
            g = d[d.variant == v]
            ax.scatter(g.onset_offline, g.t_grok, s=17, color=color, marker=marker, label=label, lw=0)
        ax.plot([100, 30000], [100, 30000], color=GREY, lw=0.7, ls="--")
        ax.set(xscale="log", yscale="log", title=title, xlabel="offline onset (step)",
               xlim=(130, 20000), ylim=(1200, 22000))
    axes[0].set_ylabel("grokking step")
    for ax in axes:
        ax.set_yticks([2000, 5000, 10000, 20000], ["2k", "5k", "10k", "20k"])
        ax.minorticks_off()
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.08),
               handletextpad=0.2)
    fig.tight_layout(w_pad=0.8)
    save(fig, "onsets")


def fig_sweeps(runs):
    """First crossing of 95% rather than median5: with dense spikes the sustained rule drifts late."""
    runs = runs.copy()
    firsts = []
    for _, r in runs.iterrows():
        m = load_metrics(r.run_dir)
        firsts.append(first_crossing(m.step, m.val_acc, 0.95))
    runs["t_first"] = pd.to_numeric(pd.Series(firsts, index=runs.index), errors="coerce")
    runs["grokked"] = runs.t_first.notna()
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.5, 2.2), sharey=True, width_ratios=[6, 3.4])
    for ax, frame, col, xlabel, title in [
            (a, fraction_sweep(runs), "train_frac", "training fraction", "(a) amount of training data"),
            (b, width_sweep(runs), "d_model", "width $d$", "(b) model width")]:
        values = sorted(frame[col].unique())
        for x, v in enumerate(values):
            seed_points(ax, x, frame[frame[col] == v], "t_first", BLUE)
        ax.set_xticks(range(len(values)), [f"{v:g}" for v in values])
        ax.axhline(BUDGET, color=GREY, lw=0.7, ls=":")
        ax.set(yscale="log", ylim=(2000, 62000), xlabel=xlabel, title=title)
    a.set_yticks([2000, 5000, 10000, 20000, 30000], ["2k", "5k", "10k", "20k", "30k"])
    a.minorticks_off()
    b.minorticks_off()
    a.set_ylabel("first step, val. acc. $\\geq$ 95%")
    fig.tight_layout(w_pad=1)
    save(fig, "sweeps")


def fig_failures(runs):
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(6.7, 2.1))
    key = runs.set_index(["block", "variant", "seed"])
    for s in range(5):
        for v, color, ls, label in [("wd_0.3", BLUE, "-", r"$\lambda=0.3$"), ("wd_3.0", GOLD, "--", r"$\lambda=3$")]:
            m = load_metrics(key.loc[("regularizers", v, s)].run_dir)
            a.plot(m.step / 1000, median_smooth(m.val_acc, 5), color=color, ls=ls, lw=1,
                   label=label if s == 0 else None)
    a.set(title=r"(a) weight decay 0.3 and 3", xlabel="step (thousands)", ylabel="validation accuracy")
    a.legend(frameon=False, loc="upper left")
    for v, color, ls, label in [("none", GREY, "-", "none"), ("norm_0.5", TEAL, "--", r"norm $\alpha=0.5$")]:
        ms = [for_log_axis(load_metrics(key.loc[("regularizers", v, s)].run_dir)) for s in range(5)]
        b.plot(ms[0].step, np.median([median_smooth(m.train_zero_loss_frac, 5) for m in ms], axis=0),
               color=color, ls=ls, lw=1.1, label=label)
    b.set(xscale="log", title="(b) examples with loss exactly 0", xlabel="step", ylabel="fraction of train set",
          ylim=(-0.02, 1))
    b.legend(frameon=False, loc="upper left")
    m = load_metrics(key.loc[("width", "d_128", 2)].run_dir)
    c.plot(m.step / 1000, m.train_acc, color=BLUE, ls="--", lw=0.7, label="train")
    c.plot(m.step / 1000, m.val_acc, color=RED, lw=0.7, label="validation")
    c.set_title("(c) $d=128$, seed 2", pad=3)
    c.set(xlabel="step (thousands)", ylabel="accuracy")
    c.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.1), ncol=2, columnspacing=1)
    fig.tight_layout(w_pad=0.8)
    save(fig, "failures")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    runs = load_runs(event_rule="median5")
    fig_baseline(runs)
    fig_regularizers(runs)
    fig_progress(runs)
    fig_onsets(lead_table(runs[runs.block == "regularizers"]))
    fig_sweeps(runs)
    fig_failures(runs)
    print("wrote", sorted(p.name for p in OUT.glob("*.pdf")))
