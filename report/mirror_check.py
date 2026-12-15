"""Is the ~50% validation plateau under the random split explained by mirror pairs?

    python -m report.mirror_check        # run from the repo root, about 2 minutes on an M3 Pro

Retrains the split-control configuration (weight decay 1.0, random split of ordered pairs) for
the first 2,000 steps only, which covers the plateau, and measures validation accuracy
separately on pairs whose mirror image (b, a) is in the training set and pairs whose mirror
image is not. Writes results/mirror_check.csv.
"""
import pandas as pd
import torch

from src.data import make_inputs, make_split
from src.model import build_model
from src.train import make_optimizer, training_step
from src.utils import RESULTS_DIR, deep_merge, get_device, load_yaml, set_seed

STEPS, EVERY = 2000, 100


def main():
    cfg = deep_merge(load_yaml("configs/base.yaml"), {"task": {"split_mode": "random_ordered"}})
    task, device, rows = cfg["task"], get_device("auto"), []
    for seed in (0, 1, 2):
        set_seed(seed)
        split = make_split(task["modulus"], task["train_frac"], task["split_mode"],
                           task["val_share_of_heldout"], seed)
        x, y = (t.to(device) for t in make_inputs(split.train, task["modulus"]))
        vx, vy = (t.to(device) for t in make_inputs(split.val, task["modulus"]))
        seen = {tuple(p) for p in split.train.tolist()}
        mirrored = torch.tensor([(b, a) in seen for a, b in split.val.tolist()])
        model = build_model(cfg).to(device)
        optimizer = make_optimizer(model, cfg)
        for step in range(STEPS + 1):
            if step % EVERY == 0:
                model.eval()
                with torch.no_grad():
                    correct = (model(vx).argmax(1) == vy).cpu()
                    train_acc = (model(x).argmax(1) == y).float().mean().item()
                rows.append({"seed": seed, "step": step, "train_acc": train_acc,
                             "val_acc": correct.float().mean().item(),
                             "val_acc_mirror_in_train": correct[mirrored].float().mean().item(),
                             "val_acc_mirror_not_in_train": correct[~mirrored].float().mean().item(),
                             "n_mirrored": int(mirrored.sum()), "n_not_mirrored": int((~mirrored).sum())})
            if step < STEPS:
                training_step(model, optimizer, x, y, cfg, None)
    frame = pd.DataFrame(rows)
    frame.to_csv(RESULTS_DIR / "mirror_check.csv", index=False)
    print(frame[frame.step.isin([200, 500, 1000, 1500, 2000])].round(3).to_string(index=False))
    plateau = frame[frame.step.between(500, 1500)]
    print(plateau.groupby("seed")[["val_acc", "val_acc_mirror_in_train", "val_acc_mirror_not_in_train"]].median().round(4))


if __name__ == "__main__":
    main()
