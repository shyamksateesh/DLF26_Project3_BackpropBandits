import pytest
import torch

from src.utils import (config_hash, deep_merge, get_device, load_base_config, set_seed,
                       validate_config)


def test_base_config_is_valid():
    validate_config(load_base_config())


def test_typo_in_config_key_fails_loudly():
    cfg = deep_merge(load_base_config(), {"train": {"stpes": 10}})
    with pytest.raises(ValueError, match="unknown config keys"):
        validate_config(cfg)


@pytest.mark.parametrize("override, message", [
    ({"regularizer": {"type": "l1"}}, "regularizer.type"),
    ({"regularizer": {"type": "none", "strength": 0.5}}, "takes no strength"),
    ({"regularizer": {"type": "dropout", "strength": 1.5}}, "dropout"),
    ({"task": {"split_mode": "shuffled"}}, "split_mode"),
    ({"seed": "0"}, "explicit integer"),
    ({"train": {"steps": 1001}}, "multiple of"),
])
def test_invalid_configs_are_rejected(override, message):
    with pytest.raises(ValueError, match=message):
        validate_config(deep_merge(load_base_config(), override))


def test_config_hash_is_stable_and_sensitive():
    cfg = load_base_config()
    assert config_hash(cfg) == config_hash(load_base_config())
    assert config_hash(cfg) != config_hash(deep_merge(cfg, {"seed": 1}))


def test_set_seed_reproduces_cpu_randomness():
    set_seed(5)
    a = torch.randn(4)
    set_seed(5)
    assert torch.equal(a, torch.randn(4))


def test_get_device():
    assert get_device("cpu").type == "cpu"
    assert get_device("auto").type in ("cuda", "mps", "cpu")
    with pytest.raises(ValueError):
        get_device("tpu")


def test_mps_cpu_fallback_env_is_refused(monkeypatch):
    if not torch.backends.mps.is_available():
        pytest.skip("needs MPS")
    monkeypatch.setenv("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    with pytest.raises(RuntimeError, match="FALLBACK"):
        get_device("mps")
