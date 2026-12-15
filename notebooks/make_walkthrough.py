"""Builds notebooks/walkthrough.ipynb. Run from the repo root: python notebooks/make_walkthrough.py (kept as a script so the notebook is reviewable as code)."""
import nbformat as nbf

nb = nbf.v4.new_notebook()
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
md("""# Walkthrough: grokking on a+b mod 97

This notebook **does not train anything**. It loads the saved run data in `results/runs/`
(`metrics.csv`, `summary.json` and `config.yaml` for each run) and rebuilds every figure and
table in the order the report uses them. Each step calls the same functions as
`python -m src.analysis`, so the notebook and the script cannot disagree.

If a block has not been run yet, its figure is skipped and marked "not yet run".
Run order and expected runtimes are in `RUNBOOK.md`."""),
code("""import sys, pathlib
ROOT = pathlib.Path.cwd().parent if pathlib.Path.cwd().name == "notebooks" else pathlib.Path.cwd()
sys.path.insert(0, str(ROOT))
from IPython.display import Image, Markdown, display
from src import analysis

RESULTS, FIGURES = ROOT / "results", ROOT / "figures"
EVENT_RULE = "median5"         # primary (team decision; spike-tolerant). Alternative: "preregistered"; see PROPOSAL.md / NOTES.md
runs = analysis.load_runs(RESULTS, event_rule=EVENT_RULE)
print(f"{len(runs)} completed runs, event rule = {EVENT_RULE}")
runs.groupby("block").size() if len(runs) else "no runs yet (not yet run)\""""),
md("## 0. What has been run\nOne row per completed run. Runs that did not grok are kept, with `t_grok` = NaN (censored at the budget)."),
code("""cols = ["run_id", "reg_type", "reg_strength", "train_frac", "d_model", "t_mem", "t_grok", "delay", "final_test_acc"]
runs[cols].sort_values("run_id") if len(runs) else None"""),
md("## 1. Baseline reproduction: the canonical grokking curve (Figure 1)"),
code("""def show(name):
    path = FIGURES / f"{name}.png"
    display(Image(str(path)) if path.exists() else Markdown(f"*{name}: not yet run*"))

if len(runs):
    analysis.fig1_canonical(runs, FIGURES)
show("fig1_canonical")"""),
md("## 2. Regulariser comparison: delay by type and strength (Figure 3, Table)"),
code("""if len(runs):
    analysis.fig3_regularizers(runs, FIGURES)
    analysis.fig7_survival(runs, FIGURES)
show("fig3_regularizers"); show("fig7_survival")
reg = runs[runs.block == "regularizers"] if len(runs) else runs
analysis.group_delay_table(reg, ["reg_type", "reg_strength"]) if len(reg) else "not yet run\""""),
md("## 3. Controlled investigation 1: training fraction (Figure 2)"),
code("""if len(runs):
    analysis.fig2_fraction(runs, FIGURES)
show("fig2_fraction")"""),
md("## 4. Controlled investigation 2: model width"),
code("""if len(runs):
    analysis.fig9_width(runs, FIGURES)
show("fig9_width")"""),
md("## 5. Progress measures: do any of them move first? (Figures 4 and 5)\n"
   "Offline onset uses the run's final value (does the measure *lead*?). Online onset uses only past values (could we *see it coming*?)."),
code("""leads = analysis.lead_table(runs[runs.block == "regularizers"]) if len(runs) else None
if len(runs):
    analysis.fig4_progress(runs, FIGURES)
    analysis.fig5_prediction(leads, FIGURES)
show("fig4_progress"); show("fig5_prediction")
if leads is not None and len(leads):
    display(analysis.summarise_leads(leads)); display(analysis.prediction_table(leads))"""),
md("## 6. Failure cases: runs that never grokked (Figure 6)"),
code("""if len(runs):
    analysis.fig6_failures(runs, FIGURES)
show("fig6_failures")"""),
md("## 7. Controls: split comparability and MPS non-determinism (Figure 8)"),
code("""if len(runs):
    analysis.fig8_controls(runs, FIGURES)
show("fig8_controls")
if len(runs) and (runs.block == "split_control").any():
    display(analysis.split_control_table(runs))
if len(runs) and (runs.block == "determinism").any():
    display(analysis.determinism_table(runs))"""),
md("## 8. Sensitivity: the spike-tolerant event rule\nThe same headline table under the other event rule, so the reader can see whether the choice matters."),
code("""other = "median5" if EVENT_RULE == "preregistered" else "preregistered"
runs_alt = analysis.load_runs(RESULTS, event_rule=other)
reg_alt = runs_alt[runs_alt.block == "regularizers"] if len(runs_alt) else runs_alt
analysis.group_delay_table(reg_alt, ["reg_type", "reg_strength"]) if len(reg_alt) else "not yet run\""""),
]
nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, "notebooks/walkthrough.ipynb")
