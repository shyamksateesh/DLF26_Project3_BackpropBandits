"""Shared plumbing: device selection, seeding, configs, checkpoints, logging.

Nothing in here knows about grokking. It exists so that train.py and experiments.py
can stay short and so that each of these concerns has exactly one implementation.
"""
from __future__ import annotations

import copy
import hashlib
import json
import logging
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = REPO_ROOT / "configs"
RESULTS_DIR = REPO_ROOT / "results"
FIGURES_DIR = REPO_ROOT / "figures"


# --------------------------------------------------------------------------- device

def get_device(preference: str = "auto") -> torch.device:
    """Resolve a device, preferring CUDA, then MPS, then CPU.

    An explicit preference that is not available raises instead of quietly
    falling back: a run that silently lands on CPU would take ~8x longer and
    wreck the runtime budget without anyone noticing.
    """
    if preference == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            _refuse_mps_cpu_fallback()
            return torch.device("mps")
        return torch.device("cpu")

    if preference == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("device 'cuda' requested but CUDA is not available")
    if preference == "mps":
        if not torch.backends.mps.is_available():
            raise RuntimeError("device 'mps' requested but MPS is not available")
        _refuse_mps_cpu_fallback()
    if preference not in ("cuda", "mps", "cpu"):
        raise ValueError(f"unknown device preference {preference!r}; use auto|cuda|mps|cpu")
    return torch.device(preference)


def _refuse_mps_cpu_fallback() -> None:
    # With PYTORCH_ENABLE_MPS_FALLBACK=1, ops missing on MPS run on the CPU without
    # any error. We want a missing op to crash loudly instead, so we refuse to start.
    if os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK", "0") == "1":
        raise RuntimeError(
            "PYTORCH_ENABLE_MPS_FALLBACK=1 is set. That lets unsupported ops silently run on "
            "the CPU. Unset it; if an op is genuinely missing on MPS we want to know.")


def synchronize(device: torch.device) -> None:
    """Wait for queued GPU work, so wall-clock timings measure real compute."""
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def memory_report(device: torch.device) -> dict:
    """Memory numbers with honest labels.

    CUDA has a true peak counter. MPS does not: driver_allocated_memory() is the
    *current* allocation at the moment of the call, so it is labelled as such.
    """
    if device.type == "cuda":
        return {"cuda_peak_allocated_mb": torch.cuda.max_memory_allocated() / 2**20}
    if device.type == "mps":
        return {"mps_current_driver_allocated_mb": torch.mps.driver_allocated_memory() / 2**20}
    return {}


# --------------------------------------------------------------------------- seeding

def set_seed(seed: int) -> None:
    """Seed every RNG we use. Covers python, numpy, torch CPU, CUDA and MPS.

    Note: on MPS this fixes initialisation and data order but does NOT make a run
    bit-reproducible; GPU kernels are not deterministic. The determinism control
    block measures how much that matters.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)  # also seeds CUDA and MPS generators in current PyTorch
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)


def rng_state() -> dict:
    state = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    if torch.backends.mps.is_available():
        state["mps"] = torch.mps.get_rng_state()
    return state


def set_rng_state(state: dict) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if "cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])
    if "mps" in state and torch.backends.mps.is_available():
        torch.mps.set_rng_state(state["mps"])


# --------------------------------------------------------------------------- configs

REGULARIZER_TYPES = ("weight_decay", "dropout", "label_smoothing", "norm_constraint", "none")
SPLIT_MODES = ("unordered", "random_ordered")


def load_yaml(path: Path) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def deep_merge(base: dict, override: dict) -> dict:
    """Return base with override applied recursively. Neither input is modified."""
    out = copy.deepcopy(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def load_base_config() -> dict:
    return load_yaml(CONFIG_DIR / "base.yaml")


def validate_config(cfg: dict) -> None:
    """Fail loudly on anything malformed. A typo in a key must not be silently ignored."""
    base = load_base_config()
    _check_keys(cfg, base, path="")

    reg = cfg["regularizer"]
    if reg["type"] not in REGULARIZER_TYPES:
        raise ValueError(f"regularizer.type={reg['type']!r}; expected one of {REGULARIZER_TYPES}")
    if reg["type"] == "none" and reg["strength"] not in (0, 0.0, None):
        raise ValueError("regularizer 'none' takes no strength; set strength: 0")
    if reg["type"] == "dropout" and not 0.0 <= reg["strength"] < 1.0:
        raise ValueError("dropout strength must be in [0, 1)")
    if reg["type"] == "label_smoothing" and not 0.0 <= reg["strength"] < 1.0:
        raise ValueError("label_smoothing strength must be in [0, 1)")
    if reg["type"] in ("weight_decay", "norm_constraint") and reg["strength"] <= 0:
        raise ValueError(f"{reg['type']} strength must be > 0")

    task = cfg["task"]
    if task["split_mode"] not in SPLIT_MODES:
        raise ValueError(f"task.split_mode={task['split_mode']!r}; expected one of {SPLIT_MODES}")
    if not 0.0 < task["train_frac"] < 1.0:
        raise ValueError("task.train_frac must be in (0, 1)")
    if cfg["model"]["d_model"] % cfg["model"]["n_heads"] != 0:
        raise ValueError("model.d_model must be divisible by model.n_heads")
    if not isinstance(cfg["seed"], int):
        raise ValueError("seed must be an explicit integer")
    if cfg["train"]["steps"] % cfg["train"]["eval_every"] != 0:
        # The grokking step is only resolved to eval_every; ending on an eval keeps
        # "stays above threshold until the end of training" well defined.
        raise ValueError("train.steps must be a multiple of train.eval_every")


def _check_keys(cfg: dict, schema: dict, path: str) -> None:
    unknown = set(cfg) - set(schema)
    missing = set(schema) - set(cfg)
    if unknown:
        raise ValueError(f"unknown config keys at '{path or '<root>'}': {sorted(unknown)}")
    if missing:
        raise ValueError(f"missing config keys at '{path or '<root>'}': {sorted(missing)}")
    for key, value in schema.items():
        if isinstance(value, dict):
            if not isinstance(cfg[key], dict):
                raise ValueError(f"config key '{path}{key}' must be a mapping")
            _check_keys(cfg[key], value, path=f"{path}{key}.")


def config_hash(cfg: dict) -> str:
    """Short stable fingerprint of a fully resolved config. Same config -> same hash."""
    canonical = json.dumps(cfg, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()[:12]


def dump_yaml(obj: dict, path: Path) -> None:
    with open(path, "w") as f:
        yaml.safe_dump(obj, f, sort_keys=False)


# --------------------------------------------------------------------------- checkpoints

def save_checkpoint(path: Path, payload: dict) -> None:
    """Write atomically: a crash mid-write must not leave a corrupt checkpoint behind."""
    tmp = path.with_suffix(".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def load_checkpoint(path: Path) -> dict:
    # weights_only=False because the payload holds RNG states and plain dicts we wrote ourselves.
    return torch.load(path, map_location="cpu", weights_only=False)


# --------------------------------------------------------------------------- logging

def get_logger(name: str = "grok") -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(asctime)s %(message)s", datefmt="%H:%M:%S"))
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False
    return logger


def format_duration(seconds: float) -> str:
    seconds = max(0, int(seconds))
    hours, rem = divmod(seconds, 3600)
    minutes, secs = divmod(rem, 60)
    if hours:
        return f"{hours}h{minutes:02d}m"
    return f"{minutes}m{secs:02d}s"


class Timer:
    def __init__(self):
        self.start = time.time()

    def elapsed(self) -> float:
        return time.time() - self.start
