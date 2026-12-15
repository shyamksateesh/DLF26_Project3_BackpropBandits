from src.experiments import main, plan_stage
from src.utils import load_base_config


def test_matrix_size_matches_proposal(tmp_path):
    counts = {}
    for r in plan_stage("all", tmp_path):
        counts[r.block] = counts.get(r.block, 0) + 1
    assert counts == {"pilot": 1, "regularizers": 65, "train_fraction": 25, "width": 6,
                      "split_control": 3, "determinism": 3}
    assert len(plan_stage("extended", tmp_path)) == 3


def test_every_run_uses_the_same_budget_and_optimiser(tmp_path):
    base = load_base_config()
    for r in plan_stage("main", tmp_path) + plan_stage("ablation", tmp_path):
        assert r.cfg["train"]["steps"] == 30000
        assert r.cfg["optim"] == base["optim"]


def test_shared_baseline_cell_is_exactly_the_base_config(tmp_path):
    """regularizers/wd_1.0 stands in for the 50% / d=64 cell of the fraction and width
    sweeps, so it must not differ from base.yaml in anything but name and seed."""
    base = load_base_config()
    for r in plan_stage("main", tmp_path):
        if r.variant == "wd_1.0":
            cfg = dict(r.cfg)
            for key in ("name", "seed"):
                cfg.pop(key)
                base.pop(key, None)
            assert cfg == base


def test_seeds_are_the_outer_loop(tmp_path):
    seeds = [r.cfg["seed"] for r in plan_stage("main", tmp_path)]
    assert seeds == sorted(seeds)   # all of seed 0 first, then seed 1, ...


def test_regulariser_arms_differ_only_in_regulariser(tmp_path):
    runs = [r for r in plan_stage("main", tmp_path) if r.cfg["seed"] == 0]
    for r in runs:
        stripped = {k: v for k, v in r.cfg.items() if k not in ("name", "regularizer")}
        first = {k: v for k, v in runs[0].cfg.items() if k not in ("name", "regularizer")}
        assert stripped == first


def test_dry_run_exits_cleanly(tmp_path):
    assert main(["--stage", "all", "--dry-run", "--results-dir", str(tmp_path)]) == 0
