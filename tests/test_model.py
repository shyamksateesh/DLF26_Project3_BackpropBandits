import math

import torch
import torch.nn.functional as F

from src.data import make_inputs, make_split
from src.model import build_model, count_parameters
from src.utils import deep_merge, load_base_config, set_seed

P = 97


def all_inputs():
    pairs = torch.tensor([(a, b) for a in range(P) for b in range(P)])
    return make_inputs(pairs, P)


def test_parameter_count_matches_proposal():
    assert count_parameters(build_model(load_base_config())) == 112_865


def test_output_shape():
    model = build_model(load_base_config())
    x, _ = all_inputs()
    assert model(x[:10]).shape == (10, P)


def test_initial_loss_is_near_uniform():
    """At init the logits are small but not exactly equal, so the expected loss sits a
    little ABOVE ln(97) = 4.575 (4.73 in the pilot). We check it is within 10%.

    "Roughly uniform predictions" is checked as entropy, not argmax: each predicted
    distribution, and the average one, must have entropy >= 90% of ln(97) (we measured
    95-98% over 10 seeds). We deliberately do NOT require the argmax to be spread over
    classes: at init the logits barely depend on the input, so the argmax of a near-tie
    lands on a handful of classes. That is expected, not a bug."""
    for seed in range(5):
        set_seed(seed)
        model = build_model(load_base_config()).eval()
        x, y = all_inputs()
        with torch.no_grad():
            logits = model(x)
        loss = F.cross_entropy(logits, y).item()
        assert abs(loss - math.log(P)) / math.log(P) < 0.10, loss
        probs = logits.softmax(dim=1)
        per_example_entropy = -(probs * probs.log()).sum(dim=1)
        assert per_example_entropy.min() > 0.90 * math.log(P)
        mean_probs = probs.mean(dim=0)
        assert -(mean_probs * mean_probs.log()).sum() > 0.90 * math.log(P)


def test_matrix_parameters_exclude_layernorm_and_biases():
    model = build_model(load_base_config())
    chosen = {id(p) for p in model.matrix_parameters()}
    for name, p in model.named_parameters():
        is_ln_or_bias = "ln" in name or name.endswith(".bias")
        assert (id(p) in chosen) == (not is_ln_or_bias), name
    assert id(model.tok_embed.weight) in chosen
    assert id(model.unembed.weight) in chosen


def test_dropout_only_active_for_dropout_arm():
    cfg = load_base_config()
    no_drop = build_model(cfg)
    drop = build_model(deep_merge(cfg, {"regularizer": {"type": "dropout", "strength": 0.5}}))
    assert all(m.p == 0.0 for m in no_drop.modules() if isinstance(m, torch.nn.Dropout))
    assert all(m.p == 0.5 for m in drop.modules() if isinstance(m, torch.nn.Dropout))
    # Same parameter count: dropout adds no parameters, so the comparison is matched.
    assert count_parameters(no_drop) == count_parameters(drop)


def test_causal_mask_last_position_sees_all_tokens():
    # Changing token a or b must be able to change the output at '='.
    set_seed(0)
    model = build_model(load_base_config()).eval()
    x = torch.tensor([[1, 2, P], [5, 2, P], [1, 9, P]])
    with torch.no_grad():
        out = model(x)
    assert not torch.allclose(out[0], out[1]) and not torch.allclose(out[0], out[2])
