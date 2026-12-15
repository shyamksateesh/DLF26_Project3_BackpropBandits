"""Metrics, progress measures, and the event definitions (memorisation, grokking, onsets).

Two kinds of function live here:
  * per-evaluation metrics, computed from the model during training;
  * event detectors, computed afterwards from a logged time series.
The event definitions were fixed in PROPOSAL.md before any full run. Changing a
threshold here changes the science, so every threshold comes in as an argument
whose default matches the pre-registered value.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F

# --------------------------------------------------------------------------- per-eval metrics


@torch.no_grad()
def split_metrics(model, x: torch.Tensor, y: torch.Tensor) -> dict:
    """Loss, accuracy, logit margin and softmax-collapse fraction on one split.

    The loss here is plain cross-entropy even for label-smoothing runs, so loss
    curves are comparable across arms (the training objective is not).
    """
    logits = model(x)
    per_example_loss = F.cross_entropy(logits, y, reduction="none")
    correct_logit = logits.gather(1, y[:, None]).squeeze(1)
    # Largest logit among the wrong classes: mask the correct class out with -inf.
    wrong = logits.scatter(1, y[:, None], float("-inf"))
    margin = correct_logit - wrong.max(dim=1).values
    return {
        "loss": per_example_loss.mean().item(),
        "acc": (logits.argmax(dim=1) == y).float().mean().item(),
        "margin": margin.mean().item(),
        # Fraction of examples whose float32 loss is *exactly* zero. A high value means
        # the softmax has saturated and those examples contribute no gradient at all
        # ("softmax collapse", Prieto et al. 2025).
        "zero_loss_frac": (per_example_loss == 0).float().mean().item(),
    }


@torch.no_grad()
def l2_norm(params) -> float:
    """Euclidean norm of a list of tensors treated as one long vector."""
    return math.sqrt(sum(float((p.detach().float() ** 2).sum()) for p in params))


@torch.no_grad()
def fourier_norms(embedding: torch.Tensor) -> np.ndarray:
    """Norm of each non-constant Fourier frequency of the number-token embedding.

    embedding: (p, d) matrix, row i = embedding of the number i.
    We take the DFT along the token axis (one transform per model dimension), then the
    L2 norm across model dimensions, giving one magnitude per frequency.
    rfft returns frequencies k = 0..floor(p/2). For real input, frequency p-k has the
    same magnitude as k, so k = 1..floor(p/2) already covers every distinct frequency.
    k = 0 (the mean embedding) carries no periodic structure and is excluded.
    Computed on CPU in float64: it is tiny, and this avoids any MPS FFT support question.
    """
    # Move to CPU first, THEN change dtype. On MPS (torch 2.14.1) the single call
    # .to("cpu", torch.float64) returns NaN/garbage; .cpu().double() is correct.
    # tests/test_evaluate.py checks this on MPS when it is available.
    w = embedding.detach().cpu().double().numpy()
    if not np.isfinite(w).all():
        raise FloatingPointError("non-finite values in the embedding matrix")
    spectrum = np.fft.rfft(w, axis=0)                  # (p//2 + 1, d), complex
    norms = np.sqrt((np.abs(spectrum) ** 2).sum(axis=1))
    return norms[1:]                                    # drop DC


def gini(values: np.ndarray) -> float:
    """Gini coefficient of non-negative values (Hurley & Rickard 2009 form).

    0 = all values equal (dense spectrum), approaching 1 = all mass on one value (sparse).
    """
    c = np.sort(np.asarray(values, dtype=np.float64))   # ascending
    n = len(c)
    total = c.sum()
    if n == 0 or total == 0:
        return 0.0
    k = np.arange(1, n + 1)
    return float(1.0 - 2.0 * np.sum((c / total) * (n - k + 0.5) / n))


# --------------------------------------------------------------------------- event detectors


def sustained_crossing(steps, values, threshold: float):
    """First step at which values >= threshold AND stays >= threshold to the end.

    This is the pre-registered grokking-step rule (with val accuracy, threshold 0.95)
    and memorisation-step rule (with train accuracy, threshold 0.99).
    Returns None if the final value is below threshold, i.e. the run did not get there
    within its budget. Such runs are censored, not dropped.
    """
    steps = list(steps)
    values = list(values)
    if not values or values[-1] < threshold:
        return None
    # Walk backwards from the end while we are still above threshold.
    i = len(values) - 1
    while i > 0 and values[i - 1] >= threshold:
        i -= 1
    return steps[i]


def first_crossing(steps, values, threshold: float):
    """First step at which values >= threshold (not required to stay). None if never."""
    for step, value in zip(steps, values):
        if value >= threshold:
            return step
    return None


def offline_onset(steps, values, start_step, fraction: float = 0.10):
    """Retrospective onset: first step >= start_step at which the measure has covered
    `fraction` of its total change from value(start_step) to value(end).

    Uses the final value, i.e. the future, so it answers "does the measure lead the
    jump?" rather than "could we have seen it coming?". See online_onset for that.
    Returns None if the measure does not change at all.
    """
    steps = np.asarray(steps)
    values = np.asarray(values, dtype=np.float64)
    start = int(np.searchsorted(steps, start_step))
    if start >= len(steps):
        return None
    v0, v_end = values[start], values[-1]
    total_change = v_end - v0
    if total_change == 0:
        return None
    progress = (values[start:] - v0) / total_change   # direction-aware: 0 at start, 1 at end
    hits = np.nonzero(progress >= fraction)[0]
    return int(steps[start + hits[0]]) if len(hits) else None


def online_onset(steps, values, start_step, window: int = 20, k: float = 3.0,
                 persist: int = 3, rel_floor: float = 1e-3):
    """Causal onset: uses only the history up to each step.

    At each eval index i (after a full window has accumulated past start_step), compare
    values[i] to the mean and std of the previous `window` values. Flag i if it deviates
    by more than k standard deviations. Onset is the first i that starts a run of
    `persist` consecutive flags (a single noisy point does not count).

    rel_floor sets a minimum std of rel_floor * |mean|: in a window where the measure is
    essentially constant, std ~ 0 and any rounding noise would otherwise count as a
    "deviation". A steady linear trend does not trigger the detector: the next point
    sits ~1.8 window-stds from the window mean, below k = 3. So it detects *changes in
    rate*, which is what an onset is.
    Pre-registered defaults: window 20 evals (1000 steps), k = 3, persist 3, floor 1e-3.
    """
    steps = np.asarray(steps)
    values = np.asarray(values, dtype=np.float64)
    first = int(np.searchsorted(steps, start_step)) + window
    flags = np.zeros(len(values), dtype=bool)
    for i in range(first, len(values)):
        history = values[i - window:i]
        mean = history.mean()
        std = max(history.std(), rel_floor * abs(mean), 1e-12)
        flags[i] = abs(values[i] - mean) > k * std
    for i in range(first, len(values) - persist + 1):
        if flags[i:i + persist].all():
            return int(steps[i])
    return None


def median_smooth(values, window: int) -> np.ndarray:
    """Centred rolling median. Removes isolated spikes that last fewer than window/2 evals
    while leaving genuine level changes (like the grokking jump) in place."""
    import pandas as pd  # local import: only needed for this helper
    return pd.Series(np.asarray(values, dtype=np.float64)).rolling(
        window, center=True, min_periods=1).median().to_numpy()


def summarise_events(steps, train_acc, val_acc, grok_threshold: float = 0.95,
                     mem_threshold: float = 0.99, val_onset_threshold: float = 0.10,
                     smoothing_window: int | None = None) -> dict:
    """The per-run events every analysis is built on.

    smoothing_window=None is the pre-registered rule, applied to the raw accuracies.
    smoothing_window=5 is the spike-tolerant variant: the same rules applied after a
    5-eval (250-step) centred rolling median. It exists because full-batch Adam produces
    isolated single-eval loss spikes (train accuracy briefly falls to ~0.1-0.2 and
    recovers within 50 steps), and one such spike late in training resets any
    "stays above threshold until the end" rule. Which rule is primary is a team decision
    recorded in PROPOSAL.md; both are always computed.
    """
    steps = list(steps)
    if smoothing_window:
        train_acc = median_smooth(train_acc, smoothing_window)
        val_acc = median_smooth(val_acc, smoothing_window)
    t_mem = sustained_crossing(steps, train_acc, mem_threshold)
    t_grok = sustained_crossing(steps, val_acc, grok_threshold)
    delay = None if (t_mem is None or t_grok is None) else t_grok - t_mem
    return {
        "t_mem": t_mem,
        "t_grok": t_grok,
        "grokked": t_grok is not None,
        "delay": delay,
        "t_val_onset": first_crossing(steps, val_acc, val_onset_threshold),
    }
