"""Training-loop sanity checks. All run on CPU with tiny budgets (seconds)."""
import json

import pandas as pd
import pytest
import torch

import src.train as train_module
from src.data import make_inputs, make_split
from src.evaluate import l2_norm
from src.model import build_model
from src.train import make_optimizer, run, training_step
from src.utils import deep_merge, load_base_config, set_seed

CPU = torch.device("cpu")


def tiny_cfg(**reg):
    cfg = load_base_config()
    return deep_merge(cfg, {
        "train": {"steps": 200, "eval_every": 50, "checkpoint_every": 100, "log_every": 100},
        "regularizer": reg or {"type": "weight_decay", "strength": 1.0},
    })


def test_model_can_overfit_a_tiny_subset():
    """If the loop cannot drive the loss on 64 examples to ~0, it is broken."""
    cfg = tiny_cfg(type="none", strength=0)
    set_seed(0)
    split = make_split(97, 0.5, "unordered", 0.5, seed=0)
    x, y = make_inputs(split.train[:64], 97)
    model = build_model(cfg)
    opt = make_optimizer(model, cfg)
    for _ in range(300):
        loss = training_step(model, opt, x, y, cfg, norm_target=None)
    assert loss < 1e-2, loss
    model.eval()
    with torch.no_grad():
        assert (model(x).argmax(1) == y).all()


def test_norm_constraint_holds_matrix_norm_fixed(tmp_path):
    cfg = tiny_cfg(type="norm_constraint", strength=0.5)
    summary = run(cfg, tmp_path / "nc", device=CPU, quiet=True)
    metrics = pd.read_csv(tmp_path / "nc" / "metrics.csv")
    target = 0.5 * summary["init_matrix_norm"]
    assert metrics["matrix_norm"].sub(target).abs().max() < 1e-3 * target
    # LayerNorm parameters and biases are outside the constraint, so the *total* norm may move.
    assert metrics["weight_norm"].max() > metrics["matrix_norm"].max()


def test_weight_decay_only_in_weight_decay_arm():
    for reg, expected in [({"type": "weight_decay", "strength": 0.3}, 0.3),
                          ({"type": "dropout", "strength": 0.3}, 0.0),
                          ({"type": "label_smoothing", "strength": 0.1}, 0.0),
                          ({"type": "norm_constraint", "strength": 0.5}, 0.0),
                          ({"type": "none", "strength": 0}, 0.0)]:
        cfg = tiny_cfg(**reg)
        opt = make_optimizer(build_model(cfg), cfg)
        assert opt.param_groups[0]["weight_decay"] == expected


def test_label_smoothing_changes_training_loss_only():
    cfg_plain, cfg_ls = tiny_cfg(type="none", strength=0), tiny_cfg(type="label_smoothing", strength=0.2)
    logits = torch.randn(8, 97)
    y = torch.randint(0, 97, (8,))
    assert not torch.isclose(train_module.training_loss(logits, y, cfg_plain),
                             train_module.training_loss(logits, y, cfg_ls))


def test_run_writes_tidy_data(tmp_path):
    summary = run(tiny_cfg(), tmp_path / "r", device=CPU, quiet=True)
    metrics = pd.read_csv(tmp_path / "r" / "metrics.csv")
    assert metrics["step"].tolist() == [0, 50, 100, 150, 200]
    assert (metrics["config_hash"] == summary["config_hash"]).all()
    assert (metrics["seed"] == 0).all()
    assert metrics["wall_clock_s"].is_monotonic_increasing
    assert (tmp_path / "r" / "config.yaml").exists()
    assert not (tmp_path / "r" / "checkpoint.pt").exists()
    assert set(summary["events"]) >= {"t_mem", "t_grok", "grokked", "delay", "t_val_onset"}
    assert 4.1 < metrics["train_loss"].iloc[0] < 5.1   # within ~10% of ln(97) at step 0


def test_completed_run_is_skipped_and_changed_config_refused(tmp_path):
    cfg = tiny_cfg()
    first = run(cfg, tmp_path / "r", device=CPU, quiet=True)
    again = run(cfg, tmp_path / "r", device=CPU, quiet=True)
    assert again == first
    with pytest.raises(RuntimeError, match="different config"):
        run(deep_merge(cfg, {"seed": 1}), tmp_path / "r", device=CPU, quiet=True)


def test_resume_after_crash_continues_without_duplicate_steps(tmp_path, monkeypatch):
    cfg = tiny_cfg()
    calls = {"n": 0}
    real_step = train_module.training_step

    def crashing_step(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 151:
            raise KeyboardInterrupt("simulated dropped session")
        return real_step(*args, **kwargs)

    monkeypatch.setattr(train_module, "training_step", crashing_step)
    with pytest.raises(KeyboardInterrupt):
        run(cfg, tmp_path / "r", device=CPU, quiet=True)
    assert (tmp_path / "r" / "checkpoint.pt").exists()
    assert not (tmp_path / "r" / "summary.json").exists()

    monkeypatch.setattr(train_module, "training_step", real_step)
    run(cfg, tmp_path / "r", device=CPU, quiet=True)
    metrics = pd.read_csv(tmp_path / "r" / "metrics.csv")
    assert metrics["step"].tolist() == [0, 50, 100, 150, 200]
    assert json.loads((tmp_path / "r" / "summary.json").read_text())["completed"]


def test_resume_reproduces_uninterrupted_run_on_cpu(tmp_path, monkeypatch):
    """On CPU, a resumed run should match an uninterrupted one (RNG state is restored)."""
    cfg = tiny_cfg(type="dropout", strength=0.3)   # dropout exercises the RNG
    run(cfg, tmp_path / "straight", device=CPU, quiet=True)

    calls = {"n": 0}
    real_step = train_module.training_step

    def crashing_step(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 120:
            raise KeyboardInterrupt
        return real_step(*args, **kwargs)

    monkeypatch.setattr(train_module, "training_step", crashing_step)
    with pytest.raises(KeyboardInterrupt):
        run(cfg, tmp_path / "resumed", device=CPU, quiet=True)
    monkeypatch.setattr(train_module, "training_step", real_step)
    run(cfg, tmp_path / "resumed", device=CPU, quiet=True)

    a = pd.read_csv(tmp_path / "straight" / "metrics.csv")
    b = pd.read_csv(tmp_path / "resumed" / "metrics.csv")
    for col in ["train_loss", "val_acc", "weight_norm"]:
        assert a[col].tolist() == pytest.approx(b[col].tolist(), rel=1e-5), col
