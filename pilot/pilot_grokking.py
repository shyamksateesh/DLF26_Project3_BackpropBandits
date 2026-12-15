"""THROWAWAY Phase-1 pilot. Not project code.

Purpose: (1) check that grokking fires on a+b mod 97 with the baseline recipe,
(2) measure seconds/step on MPS vs CPU so the experiment matrix can be costed.
The real implementation will be written in src/ after the proposal is approved.

Setup: 2-layer pre-LN transformer, d=128, 4 heads, MLP 512 (Power et al. 2022 sizes),
input tokens [a, b, '='], prediction read from the '=' position. Full-batch AdamW,
lr 1e-3, betas (0.9, 0.98), weight decay 1.0. The train/val split is drawn over
*unordered* pairs {a, b}, so (a, b) and (b, a) always land on the same side.
"""
import argparse
import json
import math
import random
import time

import numpy as np
import torch
import torch.nn as nn

P = 97


def make_split(train_frac, seed):
    # Group ordered pairs by unordered pair, so commutativity cannot leak across the split.
    unordered = [(a, b) for a in range(P) for b in range(a, P)]
    rng = random.Random(seed)
    rng.shuffle(unordered)
    n_train = round(train_frac * len(unordered))
    def expand(groups):
        pairs = set()
        for a, b in groups:
            pairs.add((a, b))
            pairs.add((b, a))
        return sorted(pairs)
    return expand(unordered[:n_train]), expand(unordered[n_train:])


def to_tensors(pairs, device):
    x = torch.tensor([[a, b, P] for a, b in pairs], device=device)  # token P is '='
    y = torch.tensor([(a + b) % P for a, b in pairs], device=device)
    return x, y


class Model(nn.Module):
    def __init__(self, d=128, heads=4, mlp=512, layers=2):
        super().__init__()
        self.tok = nn.Embedding(P + 1, d)
        self.pos = nn.Parameter(torch.randn(3, d) * 0.02)
        layer = nn.TransformerEncoderLayer(d, heads, mlp, dropout=0.0, batch_first=True,
                                           norm_first=True, activation="relu")
        self.blocks = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.ln = nn.LayerNorm(d)
        self.out = nn.Linear(d, P)

    def forward(self, x):
        h = self.tok(x) + self.pos
        h = self.blocks(h)
        return self.out(self.ln(h[:, -1]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="mps")
    ap.add_argument("--steps", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--frac", type=float, default=0.5)
    ap.add_argument("--wd", type=float, default=1.0)
    ap.add_argument("--eval_every", type=int, default=100)
    ap.add_argument("--max_seconds", type=float, default=170)
    ap.add_argument("--d", type=int, default=64)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    dev = torch.device(args.device)
    tr, va = make_split(args.frac, args.seed)
    assert not set(tr) & set(va)
    xtr, ytr = to_tensors(tr, dev)
    xva, yva = to_tensors(va, dev)
    model = Model(d=args.d, heads=4, mlp=4 * args.d).to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, betas=(0.9, 0.98), weight_decay=args.wd)
    print(f"device={dev} params={n_params} train={len(tr)} val={len(va)} ln(97)={math.log(P):.3f}")

    log = []
    t0 = time.time()
    for step in range(args.steps + 1):
        if step % args.eval_every == 0:
            with torch.no_grad():
                ltr = model(xtr); lva = model(xva)
                row = dict(step=step, t=time.time() - t0,
                           train_loss=nn.functional.cross_entropy(ltr, ytr).item(),
                           train_acc=(ltr.argmax(-1) == ytr).float().mean().item(),
                           val_loss=nn.functional.cross_entropy(lva, yva).item(),
                           val_acc=(lva.argmax(-1) == yva).float().mean().item(),
                           wnorm=math.sqrt(sum((p.detach() ** 2).sum().item() for p in model.parameters())))
            log.append(row)
            if step % (args.eval_every * 10) == 0:
                print({k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()}, flush=True)
            if time.time() - t0 > args.max_seconds:
                print("stopping: wall-clock cap reached")
                break
        if step == args.steps:
            break
        loss = nn.functional.cross_entropy(model(xtr), ytr)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    if dev.type == "mps":
        torch.mps.synchronize()
    elapsed = time.time() - t0
    print(f"steps={log[-1]['step']} elapsed={elapsed:.1f}s sec/step={elapsed / max(log[-1]['step'], 1):.5f}")
    if args.out:
        with open(args.out, "w") as f:
            json.dump(dict(args=vars(args), n_params=n_params, log=log), f)


if __name__ == "__main__":
    main()
