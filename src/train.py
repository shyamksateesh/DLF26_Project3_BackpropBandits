"""One training run: a resolved config goes in, a run directory of data comes out.

Run directory contents:
    config.yaml    the fully resolved config (what actually ran)
    metrics.csv    one row per evaluation: step, wall clock, metrics, progress measures
    summary.json   written last; its presence marks the run as complete
    checkpoint.pt  latest checkpoint for resuming (gitignored; deleted on completion)

Usage:
    python -m src.train --config configs/base.yaml --out results/_scratch/try1
    python -m src.train --config configs/base.yaml --out results/_scratch/try2 \
        --set train.steps=2000 --set regularizer.type=dropout --set regularizer.strength=0.3
"""
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path

import pandas as pd
import torch
import torch.nn.functional as F
import yaml

from src.data import make_inputs, make_split
from src.evaluate import fourier_norms, gini, l2_norm, split_metrics, summarise_events
from src.model import build_model, count_parameters
from src.utils import (Timer, config_hash, deep_merge, dump_yaml, format_duration, get_device,
                       get_logger, load_checkpoint, load_yaml, memory_report, rng_state,
                       save_checkpoint, set_rng_state, set_seed, synchronize, validate_config)

METRIC_COLUMNS = [
    "step", "wall_clock_s",
    "train_loss", "train_acc", "train_margin", "train_zero_loss_frac",
    "val_loss", "val_acc", "val_margin", "val_zero_loss_frac",
    "test_loss", "test_acc", "test_margin", "test_zero_loss_frac",
    "weight_norm", "matrix_norm", "fourier_gini",
]
ID_COLUMNS = ["run_id", "config_hash", "seed", "repeat"]


# --------------------------------------------------------------------------- regularisers

def make_optimizer(model, cfg: dict) -> torch.optim.Optimizer:
    """AdamW for every arm. Only the weight-decay arm gets non-zero decay; every other
    arm is plain Adam, so the regulariser is the only thing that differs."""
    reg, opt = cfg["regularizer"], cfg["optim"]
    weight_decay = reg["strength"] if reg["type"] == "weight_decay" else 0.0
    return torch.optim.AdamW(model.parameters(), lr=opt["lr"], betas=(opt["beta1"], opt["beta2"]),
                             eps=opt["eps"], weight_decay=weight_decay)


def training_loss(logits: torch.Tensor, y: torch.Tensor, cfg: dict) -> torch.Tensor:
    reg = cfg["regularizer"]
    smoothing = reg["strength"] if reg["type"] == "label_smoothing" else 0.0
    return F.cross_entropy(logits, y, label_smoothing=smoothing)


@torch.no_grad()
def project_to_norm(params, target_norm: float) -> None:
    """Rescale a parameter group so its joint L2 norm equals target_norm.

    Applied after every optimizer step in the norm-constraint arm: a projection back
    onto the sphere of fixed radius, as Omnigrok describes ("rescaling the model weights
    back to their original norm after each unconstrained optimization step").
    """
    current = l2_norm(params)
    scale = target_norm / current
    for p in params:
        p.mul_(scale)


def training_step(model, optimizer, x, y, cfg: dict, norm_target: float | None) -> float:
    """One full-batch update. Shared by run() and the overfitting sanity test."""
    model.train()
    loss = training_loss(model(x), y, cfg)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()
    if norm_target is not None:
        project_to_norm(model.matrix_parameters(), norm_target)
    return loss.item()


# --------------------------------------------------------------------------- evaluation row

@torch.no_grad()
def evaluation_row(model, data: dict) -> dict:
    model.eval()  # dropout off: we measure the function, not a noisy sample of it
    row = {}
    for split_name, (x, y) in data.items():
        for key, value in split_metrics(model, x, y).items():
            row[f"{split_name}_{key}"] = value
    row["weight_norm"] = l2_norm(model.parameters())
    row["matrix_norm"] = l2_norm(model.matrix_parameters())
    row["fourier_gini"] = gini(fourier_norms(model.number_embeddings()))
    return row


# --------------------------------------------------------------------------- the run

def run(cfg: dict, run_dir: Path, run_id: str | None = None, device: torch.device | None = None,
        quiet: bool = False) -> dict:
    """Train one configuration to completion (resuming if a checkpoint exists)."""
    validate_config(cfg)
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    run_id = run_id or run_dir.name
    chash = config_hash(cfg)
    log = get_logger()
    device = device or get_device(cfg["device"])

    summary_path = run_dir / "summary.json"
    if summary_path.exists():
        existing = json.loads(summary_path.read_text())
        if existing["config_hash"] != chash:
            raise RuntimeError(f"{run_dir} holds a completed run with a different config "
                               f"({existing['config_hash']} vs {chash}). Refusing to mix them.")
        return existing

    dump_yaml(cfg, run_dir / "config.yaml")

    # ---- data (deterministic in the seed; identical across arms for a given seed)
    set_seed(cfg["seed"])
    task = cfg["task"]
    split = make_split(task["modulus"], task["train_frac"], task["split_mode"],
                       task["val_share_of_heldout"], cfg["seed"])
    data = {}
    for name in ("train", "val", "test"):
        x, y = make_inputs(getattr(split, name), task["modulus"])
        data[name] = (x.to(device), y.to(device))
    x_train, y_train = data["train"]

    # ---- model and optimiser
    model = build_model(cfg).to(device)
    optimizer = make_optimizer(model, cfg)
    reg = cfg["regularizer"]
    init_matrix_norm = l2_norm(model.matrix_parameters())
    norm_target = reg["strength"] * init_matrix_norm if reg["type"] == "norm_constraint" else None
    if norm_target is not None:
        # Start on the constraint sphere rather than jumping onto it after step 1.
        project_to_norm(model.matrix_parameters(), norm_target)

    # ---- resume
    train_cfg = cfg["train"]
    total_steps = train_cfg["steps"]
    start_step, wall_offset = 0, 0.0
    ckpt_path = run_dir / "checkpoint.pt"
    metrics_path = run_dir / "metrics.csv"
    if ckpt_path.exists():
        ckpt = load_checkpoint(ckpt_path)
        if ckpt["config_hash"] != chash:
            raise RuntimeError(f"checkpoint in {run_dir} is for a different config; delete it "
                               "or use a fresh run directory")
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        set_rng_state(ckpt["rng"])
        start_step, wall_offset = ckpt["next_step"], ckpt["wall_clock_s"]
        _truncate_metrics(metrics_path, keep_before=start_step)
        log.info(f"[{run_id}] resumed from step {start_step}")
    elif metrics_path.exists():
        metrics_path.unlink()  # partial metrics with no checkpoint cannot be trusted

    # ---- train
    write_header = not metrics_path.exists()
    csv_file = open(metrics_path, "a", newline="")
    writer = csv.DictWriter(csv_file, fieldnames=ID_COLUMNS + METRIC_COLUMNS)
    if write_header:
        writer.writeheader()
    ids = {"run_id": run_id, "config_hash": chash, "seed": cfg["seed"], "repeat": cfg["repeat"]}

    timer = Timer()
    last_log_time, last_log_step = timer.elapsed(), start_step
    try:
        for step in range(start_step, total_steps + 1):
            if step % train_cfg["checkpoint_every"] == 0 and step > start_step:
                csv_file.flush()
                save_checkpoint(ckpt_path, {
                    "config_hash": chash, "next_step": step,
                    "wall_clock_s": wall_offset + timer.elapsed(),
                    "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "rng": rng_state(),
                })

            if step % train_cfg["eval_every"] == 0:
                row = evaluation_row(model, data)
                row.update(ids, step=step, wall_clock_s=wall_offset + timer.elapsed())
                writer.writerow(row)
                if not quiet and (step % train_cfg["log_every"] == 0 or step == total_steps):
                    synchronize(device)
                    now = timer.elapsed()
                    rate = (now - last_log_time) / max(step - last_log_step, 1)
                    eta = rate * (total_steps - step)
                    eta_text = f"ETA {format_duration(eta)}" if step > start_step else "(warm-up)"
                    log.info(f"[{run_id}] step {step:>6}/{total_steps} "
                             f"train_acc {row['train_acc']:.3f} val_acc {row['val_acc']:.3f} "
                             f"val_loss {row['val_loss']:.3f} |w| {row['weight_norm']:.1f} "
                             f"{rate * 1000:.1f} ms/step {eta_text}")
                    last_log_time, last_log_step = now, step

            if step == total_steps:
                break
            training_step(model, optimizer, x_train, y_train, cfg, norm_target)
    finally:
        csv_file.close()

    synchronize(device)
    wall = wall_offset + timer.elapsed()
    summary = _build_summary(cfg, chash, run_id, metrics_path, model, split, device, wall,
                             steps_this_session=total_steps - start_step,
                             seconds_this_session=timer.elapsed(),
                             init_matrix_norm=init_matrix_norm)
    tmp = summary_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(summary, indent=2))
    os.replace(tmp, summary_path)          # summary.json appears atomically = run complete
    if ckpt_path.exists():
        ckpt_path.unlink()                 # final state is fully described by the CSV
    if not quiet:
        grok = summary["events"]["t_grok"]
        log.info(f"[{run_id}] done in {format_duration(wall)}; "
                 f"t_mem={summary['events']['t_mem']} t_grok={grok if grok is not None else 'did not grok'}")
    return summary


def _truncate_metrics(metrics_path: Path, keep_before: int) -> None:
    """Drop rows logged after the checkpoint we resume from, so steps are not duplicated."""
    if not metrics_path.exists():
        return
    frame = pd.read_csv(metrics_path)
    frame[frame["step"] < keep_before].to_csv(metrics_path, index=False)


def _build_summary(cfg, chash, run_id, metrics_path, model, split, device, wall,
                   steps_this_session, seconds_this_session, init_matrix_norm) -> dict:
    metrics = pd.read_csv(metrics_path)
    final = metrics.iloc[-1]
    events = summarise_events(metrics["step"], metrics["train_acc"], metrics["val_acc"],
                              grok_threshold=cfg["metrics"]["grok_threshold"],
                              mem_threshold=cfg["metrics"]["mem_threshold"])
    # Also record the *first* (not sustained) memorisation crossing: train accuracy can
    # dip transiently after memorising, and the two can then differ a lot.
    first_mem = metrics.loc[metrics["train_acc"] >= cfg["metrics"]["mem_threshold"], "step"]
    events["t_mem_first"] = int(first_mem.iloc[0]) if len(first_mem) else None
    events_median5 = summarise_events(metrics["step"], metrics["train_acc"], metrics["val_acc"],
                                      grok_threshold=cfg["metrics"]["grok_threshold"],
                                      mem_threshold=cfg["metrics"]["mem_threshold"],
                                      smoothing_window=5)
    n_spikes = int(((metrics["step"] > (events["t_mem_first"] or 0))
                    & (metrics["train_acc"] < 0.5)).sum())
    return {
        "run_id": run_id,
        "config_hash": chash,
        "seed": cfg["seed"],
        "repeat": cfg["repeat"],
        "name": cfg["name"],
        "regularizer": cfg["regularizer"],
        "completed": True,
        "events": events,                    # pre-registered rule (raw accuracies)
        "events_median5": events_median5,    # spike-tolerant variant, see evaluate.py
        # evals after first memorising where train accuracy fell below 50%: loss spikes
        "n_train_acc_spikes": n_spikes,
        "final": {k: float(final[k]) for k in METRIC_COLUMNS if k not in ("step",)},
        "n_params": count_parameters(model),
        "n_matrix_params": sum(p.numel() for p in model.matrix_parameters()),
        "init_matrix_norm": init_matrix_norm,
        "final_fourier_norms": fourier_norms(model.number_embeddings()).tolist(),
        "split_sizes": {"train": len(split.train), "val": len(split.val), "test": len(split.test)},
        "device": str(device),
        "torch_version": torch.__version__,
        "wall_clock_s": wall,
        "sec_per_step": seconds_this_session / max(steps_this_session, 1),
        "memory": memory_report(device),
    }


# --------------------------------------------------------------------------- CLI

def parse_overrides(pairs: list[str]) -> dict:
    """Turn ["train.steps=2000", "regularizer.type=dropout"] into a nested dict."""
    override: dict = {}
    for item in pairs:
        if "=" not in item:
            raise ValueError(f"--set expects key=value, got {item!r}")
        dotted, raw = item.split("=", 1)
        node = override
        keys = dotted.split(".")
        for key in keys[:-1]:
            node = node.setdefault(key, {})
        node[keys[-1]] = yaml.safe_load(raw)  # "2000" -> int, "0.3" -> float, "none" -> str
    return override


def main():
    parser = argparse.ArgumentParser(description="Train one grokking run.")
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--out", required=True, help="run directory")
    parser.add_argument("--set", action="append", default=[], help="override, e.g. train.steps=2000")
    parser.add_argument("--device", default=None, help="auto|cuda|mps|cpu (overrides config)")
    args = parser.parse_args()

    cfg = deep_merge(load_yaml(Path("configs/base.yaml")), load_yaml(Path(args.config)))
    cfg = deep_merge(cfg, parse_overrides(args.set))
    if args.device:
        cfg["device"] = args.device
    run(cfg, Path(args.out))


if __name__ == "__main__":
    main()
