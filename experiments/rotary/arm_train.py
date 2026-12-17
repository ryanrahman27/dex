"""Train one RGB location heatmap per camera with disjoint frame validation."""

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from locate import Locator


def fit(data, view, epochs):
    torch.manual_seed(713)
    torch.backends.cudnn.allow_tf32 = True
    imgs, labels = [], []
    for name in ("graphite", "ceramic", "brass"):
        with np.load(data / (name + ".npz")) as f:
            imgs.append(f[view])
            labels.append(f["center" if view == "survey" else "delta"])
    rgb = torch.from_numpy(np.concatenate(imgs)).cuda().float().mean(-1).unsqueeze(1) / 255.0
    if view == "survey":
        rgb = F.avg_pool2d(rgb, 2)
    y = torch.from_numpy(np.concatenate(labels)).float().cuda() * 96.0
    net = Locator().to(device="cuda", memory_format=torch.channels_last)
    train, test = torch.randperm(len(y), device="cuda").split([len(y) - 720, 720])
    opt = torch.optim.AdamW(net.parameters(), lr=0.002)
    decay = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=0.00004)
    pos = (torch.arange(96, device="cuda") - 47.5) / 48.0
    yy, xx = torch.meshgrid(pos, pos, indexing="ij")
    grid = torch.stack([xx, yy], -1)
    for epoch in range(epochs):
        net.train()
        for ids in train[torch.randperm(len(train), device="cuda")].split(128):
            n = len(ids)
            offset = torch.empty(n, 2, device="cuda").uniform_(-3, 3)
            scale = torch.empty(n, 1, device="cuda").uniform_(0.96, 1.04)
            sample = (grid[None] - offset[:, None, None, :] / 48.0) / scale[:, None, None, :]
            img = F.grid_sample(rgb[ids], sample, align_corners=False, padding_mode="border")
            img += torch.randn_like(img) * torch.rand(n, 1, 1, 1, device="cuda") * 0.034
            center = y[ids] * scale + offset
            h = net.heatmap(img.contiguous(memory_format=torch.channels_last))
            target = (-(net.coords[None] - center[:, None]).square().sum(2) / 12.0).softmax(1)
            error = h.softmax(1) @ net.coords - center
            loss = F.cross_entropy(h, target) + 0.12 * F.smooth_l1_loss(
                error, torch.zeros_like(error)
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        decay.step()
        if epoch % 10 == 0 or epoch + 1 == epochs:
            net.eval()
            with torch.no_grad():
                h = net.heatmap(rgb[test])
                err = (h.softmax(1) @ net.coords - y[test]).norm(dim=1)
                print(
                    view,
                    epoch + 1,
                    "px median/p95/max",
                    *[round(float(v), 3) for v in [err.median(), err.quantile(0.95), err.max()]],
                    flush=True,
                )
            np.savez_compressed(
                data / (view + ".npz"),
                **{"locator." + k: v.detach().cpu().numpy() for k, v in net.state_dict().items()},
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("view", choices=("survey", "palm"))
    p.add_argument("--data", type=Path, default=Path("runs/arm"))
    p.add_argument("--epochs", type=int, default=65)
    a = p.parse_args()
    fit(a.data, a.view, a.epochs)
