"""Run the experiment matrix, in stages, resumably.

    python -m src.experiments --stage pilot            # ~3-4 min: one baseline run, 12k steps
    python -m src.experiments --stage main             # regulariser comparison (65 runs)
    python -m src.experiments --stage ablation         # train fraction + width (31 runs)
    python -m src.experiments --stage controls         # split + determinism controls (6 runs)
    python -m src.experiments --stage all              # pilot + main + ablation + controls
    python -m src.experiments --stage extended         # optional long no-regulariser runs
    python -m src.experiments --stage main --dry-run   # list runs and estimated time only
    python -m src.experiments --stage main --max-runs 2

Each experiment block is one YAML file in configs/ (see configs/regularizers.yaml).
Each run lands in results/runs/<block>/<variant>/seed<S>[_rep<R>]/. A run counts as
complete when its summary.json exists, so re-launching after a crash or a dropped
session skips finished runs and resumes the interrupted one from its last checkpoint.
"""
from __future__ import annotations

import argparse
import json
import sys
import traceback
from dataclasses import dataclass
from pathlib import Path

from src.train import run
from src.utils import (CONFIG_DIR, RESULTS_DIR, Timer, deep_merge, format_duration, get_device,
                       get_logger, load_base_config, load_yaml, validate_config)

STAGE_FILES = {
    "pilot": ["pilot.yaml"],
    "main": ["regularizers.yaml"],
    "ablation": ["train_fraction.yaml", "width.yaml"],
    "controls": ["split_control.yaml", "determinism.yaml"],
    "extended": ["long_none.yaml"],
}
STAGE_FILES["all"] = (STAGE_FILES["pilot"] + STAGE_FILES["main"] + STAGE_FILES["ablation"]
                      + STAGE_FILES["controls"])

# Seconds per training step by model width, measured in the Phase 1 pilot on an M3 Pro (MPS)
# plus ~10% for evaluation and progress measures. Used for the launch estimate until real
# runs exist; after that the estimate uses the median measured sec/step of completed runs.
PILOT_SEC_PER_STEP = {32: 0.0090, 64: 0.0170, 128: 0.0350}


@dataclass
class PlannedRun:
    block: str
    variant: str
    run_id: str
    run_dir: Path
    cfg: dict

    @property
    def done(self) -> bool:
        return (self.run_dir / "summary.json").exists()


def plan_block(path: Path, results_dir: Path) -> list[PlannedRun]:
    """Expand one block YAML into fully resolved, validated run configs."""
    spec = load_yaml(path)
    base = load_base_config()
    repeats = spec.get("repeats", [0])
    runs = []
    # Seeds on the outside: if a stage is interrupted, every variant has the same
    # number of finished seeds, so partial results are still a balanced comparison.
    for seed in spec["seeds"]:
        for repeat in repeats:
            for variant in spec["variants"]:
                cfg = deep_merge(base, spec.get("common", {}))
                cfg = deep_merge(cfg, variant["override"])
                cfg["name"] = f"{spec['block']}/{variant['name']}"
                cfg["seed"] = seed
                cfg["repeat"] = repeat
                validate_config(cfg)
                suffix = f"seed{seed}" + (f"_rep{repeat}" if len(repeats) > 1 else "")
                run_id = f"{spec['block']}/{variant['name']}/{suffix}"
                runs.append(PlannedRun(spec["block"], variant["name"], run_id,
                                       results_dir / "runs" / run_id, cfg))
    return runs


def plan_stage(stage: str, results_dir: Path = RESULTS_DIR) -> list[PlannedRun]:
    if stage not in STAGE_FILES:
        raise ValueError(f"unknown stage {stage!r}; choose from {sorted(STAGE_FILES)}")
    runs = []
    for filename in STAGE_FILES[stage]:
        runs.extend(plan_block(CONFIG_DIR / filename, results_dir))
    ids = [r.run_id for r in runs]
    if len(ids) != len(set(ids)):
        raise ValueError("two planned runs share a run_id; check the block YAMLs")
    return runs


def measured_sec_per_step(results_dir: Path) -> dict[int, float]:
    """Median sec/step of completed runs, by width. Empty if nothing has run yet."""
    by_width: dict[int, list[float]] = {}
    for summary_path in (results_dir / "runs").glob("**/summary.json"):
        summary = json.loads(summary_path.read_text())
        cfg = load_yaml(summary_path.parent / "config.yaml")
        by_width.setdefault(cfg["model"]["d_model"], []).append(summary["sec_per_step"])
    return {w: sorted(v)[len(v) // 2] for w, v in by_width.items()}


def estimate_seconds(runs: list[PlannedRun], results_dir: Path) -> float:
    measured = measured_sec_per_step(results_dir)
    total = 0.0
    for r in runs:
        width = r.cfg["model"]["d_model"]
        rate = measured.get(width, PILOT_SEC_PER_STEP.get(width))
        if rate is None:  # unknown width: scale the d=64 rate by parameter count (~d^2)
            rate = PILOT_SEC_PER_STEP[64] * (width / 64) ** 2
        total += rate * r.cfg["train"]["steps"]
    return total


def print_plan(runs: list[PlannedRun], results_dir: Path) -> None:
    log = get_logger()
    blocks: dict[str, list[PlannedRun]] = {}
    for r in runs:
        blocks.setdefault(r.block, []).append(r)
    log.info("Planned runs (estimate assumes the M3 Pro / MPS timings; another device differs):")
    for block, block_runs in blocks.items():
        todo = [r for r in block_runs if not r.done]
        log.info(f"  {block:<16} {len(block_runs):>3} runs, {len(block_runs) - len(todo):>3} done, "
                 f"~{format_duration(estimate_seconds(todo, results_dir))} remaining")
    todo = [r for r in runs if not r.done]
    log.info(f"  TOTAL            {len(runs):>3} runs, {len(runs) - len(todo):>3} done, "
             f"~{format_duration(estimate_seconds(todo, results_dir))} remaining")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Run the grokking experiment matrix.")
    parser.add_argument("--stage", required=True, choices=sorted(STAGE_FILES))
    parser.add_argument("--dry-run", action="store_true", help="print the plan and exit")
    parser.add_argument("--max-runs", type=int, default=None,
                        help="stop after this many runs (for a short slice)")
    parser.add_argument("--device", default=None, help="auto|cuda|mps|cpu (default: config)")
    parser.add_argument("--results-dir", default=str(RESULTS_DIR))
    args = parser.parse_args(argv)

    log = get_logger()
    results_dir = Path(args.results_dir)
    runs = plan_stage(args.stage, results_dir)
    print_plan(runs, results_dir)
    if args.dry_run:
        for r in runs:
            log.info(f"  {'done' if r.done else 'todo'}  {r.run_id}")
        return 0

    todo = [r for r in runs if not r.done]
    if args.max_runs is not None:
        todo = todo[:args.max_runs]
    # The device is passed to run() rather than written into the config, so the same
    # run has the same config hash whichever machine executes it.
    device = get_device(args.device or runs[0].cfg["device"])
    log.info(f"Device: {device}. Running {len(todo)} run(s).")

    timer = Timer()
    failures = []
    for i, planned in enumerate(todo, start=1):
        log.info(f"=== run {i}/{len(todo)}: {planned.run_id}")
        try:
            run(planned.cfg, planned.run_dir, run_id=planned.run_id, device=device)
        except KeyboardInterrupt:
            log.info("Interrupted. Re-run the same command to resume from the last checkpoint.")
            return 130
        except Exception:
            # Record the failure next to the run and carry on with the rest of the matrix;
            # the batch still exits non-zero and lists every failure at the end.
            planned.run_dir.mkdir(parents=True, exist_ok=True)
            (planned.run_dir / "error.txt").write_text(traceback.format_exc())
            log.error(f"!!! {planned.run_id} FAILED; traceback in {planned.run_dir / 'error.txt'}")
            failures.append(planned.run_id)
        remaining = [r for r in todo[i:] if not r.done]
        log.info(f"=== elapsed {format_duration(timer.elapsed())}, "
                 f"~{format_duration(estimate_seconds(remaining, results_dir))} left in this launch")

    if failures:
        log.error(f"{len(failures)} run(s) FAILED: {failures}")
        return 1
    log.info("All requested runs complete.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
