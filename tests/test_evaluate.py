import math

import numpy as np
import pytest
import torch

from src.evaluate import (first_crossing, fourier_norms, gini, offline_onset, online_onset,
                          split_metrics, summarise_events, sustained_crossing)

# ----------------------------------------------------------------- event definitions


def test_grokking_step_is_first_sustained_crossing():
    steps = [0, 50, 100, 150, 200, 250]
    acc = [0.0, 0.96, 0.5, 0.95, 0.97, 0.99]   # crosses at 50 but dips; sustained from 150
    assert sustained_crossing(steps, acc, 0.95) == 150


def test_grokking_step_is_none_if_it_ends_below_threshold():
    steps = [0, 50, 100]
    assert sustained_crossing(steps, [0.0, 0.99, 0.94], 0.95) is None   # un-grokked at the end
    assert sustained_crossing(steps, [0.0, 0.1, 0.2], 0.95) is None     # never


def test_grokking_step_when_above_threshold_from_the_start():
    assert sustained_crossing([0, 50], [0.99, 0.99], 0.95) == 0


def test_first_crossing():
    assert first_crossing([0, 50, 100], [0.0, 0.2, 0.05], 0.1) == 50
    assert first_crossing([0, 50], [0.0, 0.05], 0.1) is None


def test_summarise_events_delay():
    steps = list(range(0, 1000, 50))
    train = [0.5] * 2 + [1.0] * 18          # memorised (sustained) from step 100
    val = [0.0] * 10 + [0.2] + [0.99] * 9   # onset 500, groks 550
    ev = summarise_events(steps, train, val)
    assert ev == {"t_mem": 100, "t_grok": 550, "grokked": True, "delay": 450, "t_val_onset": 500}


def test_summarise_events_did_not_grok_keeps_null():
    steps = list(range(0, 500, 50))
    ev = summarise_events(steps, [1.0] * 10, [0.01] * 10)
    assert ev["grokked"] is False and ev["t_grok"] is None and ev["delay"] is None


# ----------------------------------------------------------------- onsets


def test_offline_onset_direction_aware():
    steps = np.arange(0, 1000, 50)
    falling = np.concatenate([np.full(10, 10.0), np.linspace(10, 0, 10)])  # starts falling at 450
    onset = offline_onset(steps, falling, start_step=0, fraction=0.10)
    assert 450 <= onset <= 550
    rising = -falling
    assert offline_onset(steps, rising, start_step=0) == onset
    assert offline_onset(steps, np.ones(20), start_step=0) is None


def test_online_onset_ignores_noise_and_linear_trend_but_finds_a_kink():
    rng = np.random.default_rng(0)
    steps = np.arange(0, 200 * 50, 50)
    flat_noise = 5.0 + 0.01 * rng.standard_normal(200)
    assert online_onset(steps, flat_noise, start_step=0) is None
    trend = np.linspace(10.0, 5.0, 200) + 0.001 * rng.standard_normal(200)
    assert online_onset(steps, trend, start_step=0) is None
    kink = flat_noise.copy()
    kink[120:] -= np.linspace(0, 2.0, 80)          # starts dropping at index 120
    onset = online_onset(steps, kink, start_step=0)
    assert onset is not None and steps[120] <= onset <= steps[130]


def test_online_onset_is_causal():
    """Changing the future must not change an onset that was already detected."""
    rng = np.random.default_rng(1)
    steps = np.arange(0, 200 * 50, 50)
    series = 5.0 + 0.01 * rng.standard_normal(200)
    series[100:] -= np.linspace(0, 2.0, 100)
    onset = online_onset(steps, series, start_step=0)
    altered = series.copy()
    altered[150:] = 1000.0
    assert online_onset(steps, altered, start_step=0) == onset


def test_online_onset_only_uses_history_after_start_step():
    steps = np.arange(0, 100 * 50, 50)
    series = np.concatenate([np.linspace(100, 5, 20), np.full(80, 5.0)])  # transient, then flat
    assert online_onset(steps, series, start_step=steps[20]) is None


# ----------------------------------------------------------------- progress measures


def test_gini_extremes():
    assert gini(np.ones(48)) == pytest.approx(0.0)
    one_hot = np.zeros(48)
    one_hot[5] = 1.0
    assert gini(one_hot) == pytest.approx(1 - 1 / 48)


def test_fourier_norms_find_a_planted_frequency():
    p, d = 97, 16
    a = np.arange(p)[:, None]
    emb = np.cos(2 * np.pi * 14 * a / p) * np.ones((1, d))      # pure frequency 14
    norms = fourier_norms(torch.tensor(emb, dtype=torch.float32))
    assert len(norms) == 48
    assert np.argmax(norms) == 13                                 # index 13 is k = 14
    assert gini(norms) > 0.95
    dense = fourier_norms(torch.randn(p, d))
    assert gini(dense) < 0.5


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs MPS")
def test_fourier_norms_correct_from_mps_tensor():
    # Regression test: .to("cpu", float64) on an MPS tensor returned NaN in torch 2.14.1.
    emb = torch.randn(97, 64)
    assert np.allclose(fourier_norms(emb.to("mps")), fourier_norms(emb), atol=1e-4)


def test_split_metrics_on_handmade_logits():
    class Fixed(torch.nn.Module):
        def forward(self, x):
            return torch.tensor([[3.0, 1.0, 0.0], [0.0, 2.0, 5.0], [1000.0, 0.0, 0.0]])
    y = torch.tensor([0, 1, 0])
    m = split_metrics(Fixed(), None, y)
    assert m["acc"] == pytest.approx(2 / 3)
    assert m["margin"] == pytest.approx(((3 - 1) + (2 - 5) + 1000) / 3)
    assert m["zero_loss_frac"] == pytest.approx(1 / 3)  # third example: softmax saturated in fp32
    expected = (-math.log(math.exp(3) / (math.exp(3) + math.e + 1))
                - math.log(math.exp(2) / (1 + math.exp(2) + math.exp(5)))) / 3
    assert m["loss"] == pytest.approx(expected, rel=1e-5)


def test_single_eval_spike_resets_raw_rule_but_not_median5_rule():
    """Documents the trade-off between the two event rules (see summarise_events)."""
    steps = list(range(0, 2000, 50))                  # 40 evals
    train = [0.5] * 2 + [1.0] * 38
    val = [0.0] * 10 + [1.0] * 30
    train[30] = 0.17                                  # isolated loss spike at step 1500
    val[30] = 0.10
    raw = summarise_events(steps, train, val)
    smooth = summarise_events(steps, train, val, smoothing_window=5)
    assert raw["t_mem"] == 1550 and raw["t_grok"] == 1550    # both reset by one bad eval
    assert smooth["t_mem"] == 100 and smooth["t_grok"] == 500
