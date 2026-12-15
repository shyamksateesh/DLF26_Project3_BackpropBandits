"""Task generation: every pair (a, b) with answer (a + b) mod p, split three ways.

The split is the most dangerous part of this project. If (a, b) is in training and
(b, a) is in validation, a model that has only learned "addition commutes" can
answer the validation example by recall, and the generalisation result means
nothing. In the default `unordered` mode we therefore split *unordered* pairs
{a, b}, and both orderings always land on the same side.

`random_ordered` reproduces the split used by Power et al. and Nanda et al.
(independent random assignment of each ordered pair). It exists only for the
split-comparability control, which measures how much that choice matters.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch


@dataclass
class Split:
    """Index pairs for each part of the split; each tensor is shape (n, 2) of (a, b)."""
    train: torch.Tensor
    val: torch.Tensor
    test: torch.Tensor
    modulus: int

    @property
    def equals_token(self) -> int:
        # Tokens 0..p-1 are the numbers; token p is '='. Vocabulary size is p + 1.
        return self.modulus


def _groups(modulus: int, split_mode: str) -> list[list[tuple[int, int]]]:
    """The units we shuffle and assign to train/val/test as a whole."""
    if split_mode == "unordered":
        groups = []
        for a in range(modulus):
            for b in range(a, modulus):
                if a == b:
                    groups.append([(a, a)])          # diagonal: only one ordering exists
                else:
                    groups.append([(a, b), (b, a)])  # both orderings travel together
        return groups
    if split_mode == "random_ordered":
        return [[(a, b)] for a in range(modulus) for b in range(modulus)]
    raise ValueError(f"unknown split_mode {split_mode!r}")


def make_split(modulus: int, train_frac: float, split_mode: str, val_share_of_heldout: float,
               seed: int) -> Split:
    """Deterministically split all p^2 pairs for a given seed.

    train_frac is the fraction of *groups* sent to training. In unordered mode a
    group is one or two ordered pairs, so the fraction of ordered pairs differs from
    train_frac by well under 1%; the exact counts are recorded in each run's summary.
    The split uses its own RNG so it does not depend on (or disturb) the global seed state.
    """
    groups = _groups(modulus, split_mode)
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(groups))

    n_train = int(round(train_frac * len(groups)))
    n_heldout = len(groups) - n_train
    n_val = int(round(val_share_of_heldout * n_heldout))

    parts = {
        "train": order[:n_train],
        "val": order[n_train:n_train + n_val],
        "test": order[n_train + n_val:],
    }
    tensors = {}
    for name, group_ids in parts.items():
        pairs = [pair for g in group_ids for pair in groups[g]]
        pairs.sort()  # a canonical order; full-batch training does not care about order
        tensors[name] = torch.tensor(pairs, dtype=torch.long).reshape(-1, 2)
    return Split(modulus=modulus, **tensors)


def make_inputs(pairs: torch.Tensor, modulus: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Turn (a, b) pairs into model inputs [a, b, =] and targets (a + b) mod p."""
    a, b = pairs[:, 0], pairs[:, 1]
    equals = torch.full_like(a, modulus)
    x = torch.stack([a, b, equals], dim=1)
    y = (a + b) % modulus
    return x, y
