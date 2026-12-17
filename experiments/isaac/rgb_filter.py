"""Audit the pilot capture for stale frames. Drop uncertain frames, never reassign labels."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn


def audit(root, dest, fine=None):
    torch.manual_seed(611)
    reference = sorted(root.glob("studio-*.npz"))[:11]

    def read(files):
        xs, ys = [], []
        for path in files:
            with np.load(path) as d:
                xs.append(d["rgb"])
                ys.append(d["task"])
        return torch.from_numpy(np.concatenate(xs)).cuda().permute(0, 3, 1, 2), torch.from_numpy(
            np.concatenate(ys)
        ).long().cuda() + 1

    x, y = read(reference)
    model = nn.Sequential(
        nn.Conv2d(3, 24, 5, 3),
        nn.BatchNorm2d(24),
        nn.SiLU(),
        nn.Conv2d(24, 32, 3, 2),
        nn.BatchNorm2d(32),
        nn.SiLU(),
        nn.Conv2d(32, 48, 3, 2),
        nn.BatchNorm2d(48),
        nn.SiLU(),
        nn.Conv2d(48, 64, 3, 2),
        nn.BatchNorm2d(64),
        nn.SiLU(),
        nn.Flatten(),
        nn.Linear(1600, 5),
    ).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=0.001)
    for i in range(480):
        idx = torch.randint(len(x), (48,), device="cuda")
        sample = x[idx].float() / 255
        sample = sample * torch.rand((48, 3, 1, 1), device="cuda").add(0.4)
        loss = nn.functional.cross_entropy(model(sample), y[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
    model.eval()
    dest.mkdir(exist_ok=True, parents=True)
    with torch.no_grad():
        for path in sorted(root.glob("*.npz")) + (sorted(fine.glob("*.npz")) if fine else []):
            if ".tmp" in path.name or (dest / path.name).exists():
                continue
            frames, tasks = read([path])
            # This is a task-consistency filter. It cannot detect every stale view.
            prob = model(frames.float() / 255).softmax(1)
            keep = (prob[torch.arange(len(tasks)), tasks] > 0.5).cpu().numpy()
            if path in reference:
                keep[:] = True
            print(path.name, keep.sum(), flush=True)
            if keep.sum() < 40:
                continue
            with np.load(path) as d:
                tmp = dest / path.with_suffix(".tmp.npz").name
                np.savez(tmp, **{k: d[k][keep] for k in d.files})
                tmp.replace(dest / path.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("runs/rgb/data"))
    parser.add_argument("--out", type=Path, default=Path("runs/rgb/pruned"))
    parser.add_argument("--fine", type=Path, default=Path("runs/rgb/fine"))
    args = parser.parse_args()
    audit(args.data, args.out, args.fine)
