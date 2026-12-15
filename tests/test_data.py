"""The split is the single most dangerous part of this project; test it hard."""
import pytest
import torch

from src.data import make_inputs, make_split

P = 97


def as_set(pairs):
    return {tuple(row) for row in pairs.tolist()}


@pytest.mark.parametrize("mode", ["unordered", "random_ordered"])
@pytest.mark.parametrize("frac", [0.2, 0.5, 0.7])
def test_split_is_a_disjoint_partition_of_all_pairs(mode, frac):
    s = make_split(P, frac, mode, 0.5, seed=3)
    train, val, test = as_set(s.train), as_set(s.val), as_set(s.test)
    assert not train & val
    assert not train & test
    assert not val & test
    assert train | val | test == {(a, b) for a in range(P) for b in range(P)}
    # No duplicates within a part either.
    assert len(train) == len(s.train) and len(val) == len(s.val) and len(test) == len(s.test)


@pytest.mark.parametrize("frac", [0.2, 0.3, 0.5, 0.7])
def test_unordered_split_keeps_both_orderings_together(frac):
    s = make_split(P, frac, "unordered", 0.5, seed=0)
    for part in (s.train, s.val, s.test):
        pairs = as_set(part)
        for a, b in pairs:
            assert (b, a) in pairs, f"({a},{b}) is here but ({b},{a}) is not"


def test_random_ordered_split_does_separate_some_orderings():
    # Sanity check that the control really is different: with Power/Nanda's split,
    # some (a,b) in train have (b,a) held out.
    s = make_split(P, 0.5, "random_ordered", 0.5, seed=0)
    train = as_set(s.train)
    leaked = sum((b, a) not in train for a, b in train)
    assert leaked > 1000


def test_train_fraction_is_close_to_requested():
    for frac in (0.2, 0.3, 0.4, 0.5, 0.6, 0.7):
        s = make_split(P, frac, "unordered", 0.5, seed=1)
        assert abs(len(s.train) / P**2 - frac) < 0.01


def test_val_and_test_are_roughly_equal_halves_of_heldout():
    s = make_split(P, 0.5, "unordered", 0.5, seed=1)
    assert abs(len(s.val) - len(s.test)) < 0.02 * (len(s.val) + len(s.test))


def test_split_is_deterministic_in_seed_and_differs_across_seeds():
    a = make_split(P, 0.5, "unordered", 0.5, seed=7)
    b = make_split(P, 0.5, "unordered", 0.5, seed=7)
    c = make_split(P, 0.5, "unordered", 0.5, seed=8)
    assert torch.equal(a.train, b.train) and torch.equal(a.val, b.val)
    assert not torch.equal(a.train, c.train)


def test_split_does_not_depend_on_global_rng_state():
    torch.manual_seed(123)
    a = make_split(P, 0.5, "unordered", 0.5, seed=7)
    torch.manual_seed(999)
    b = make_split(P, 0.5, "unordered", 0.5, seed=7)
    assert torch.equal(a.train, b.train)


def test_inputs_and_labels():
    pairs = torch.tensor([[0, 0], [96, 1], [50, 60], [3, 4]])
    x, y = make_inputs(pairs, P)
    assert x.tolist() == [[0, 0, 97], [96, 1, 97], [50, 60, 97], [3, 4, 97]]
    assert y.tolist() == [0, 0, 13, 7]
    # Exhaustively: label is (a + b) mod p, and the '=' token is p.
    s = make_split(P, 0.5, "unordered", 0.5, seed=0)
    x, y = make_inputs(s.train, P)
    assert torch.equal(y, (x[:, 0] + x[:, 1]) % P)
    assert (x[:, 2] == P).all()
    assert y.min() >= 0 and y.max() < P
