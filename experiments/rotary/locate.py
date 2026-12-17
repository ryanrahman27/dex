"""Learn a dial-center heatmap under camera shifts. Offset labels only enter training."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

# Position of the camera in the panel frame, in mm. Each file has independent
# wrist and dial angles. The evaluator never passes these coordinates to the net.
MOUNTS = [(7, -3), (-5, -6), (2, 8), (-8, 2), (6, 5), (-1, -7)]


class Locator(nn.Module):
    def __init__(self):
        super().__init__()
        layers = []
        for i, j, k, s in [
            (1, 16, 4, 2),
            (16, 32, 4, 2),
            (32, 48, 3, 1),
            (48, 48, 3, 1),
            (48, 48, 3, 1),
            (48, 48, 3, 1),
            (48, 32, 3, 1),
            (32, 16, 3, 1),
        ]:
            layers.extend(
                [nn.Conv2d(i, j, k, s, padding=1, bias=False), nn.BatchNorm2d(j), nn.SiLU()]
            )
        self.net = nn.Sequential(*layers, nn.Conv2d(16, 1, 1))
        steps = torch.arange(24) * 4.0 - 46
        y, x = torch.meshgrid(steps, steps, indexing="ij")
        self.register_buffer("coords", torch.stack([x, y], dim=-1).reshape(-1, 2))

    def heatmap(self, x):
        x = (x - x.mean((2, 3), keepdim=True)) / x.std((2, 3), keepdim=True).clamp_min(0.05)
        return self.net(x).flatten(1)

    def forward(self, rgb):
        if rgb.shape[1:3] != (96, 96):
            raise ValueError("Locator expects 96 pixel images")
        x = rgb.float().mean(-1).unsqueeze(1) / 255.0
        return (self.heatmap(x).softmax(1) @ self.coords) / 48.0


def learn(a):
    torch.manual_seed(561)
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = True
    sets = []
    labels = []
    for i, (cx, cy) in enumerate(MOUNTS):
        batch = torch.load(a.data / f"loc{i}" / "views.pt", map_location="cpu", weights_only=True)[
            "rgb"
        ]
        labels.append(torch.tensor([-cx, cy]).float().expand(len(batch), -1) * (96 * 1.3 / 125.0))
        sets.append(batch)
    x = torch.cat(sets).cuda().float().mean(-1).unsqueeze(1) / 255.0
    y = torch.cat(labels).cuda()
    net = Locator().to(device="cuda", memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), lr=0.002)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs, eta_min=0.00008)
    p = (torch.arange(96, device="cuda") - 47.5) / 48.0
    yy, xx = torch.meshgrid(p, p, indexing="ij")
    grid = torch.stack([xx, yy], -1)
    for epoch in range(a.epochs):
        for ids in torch.randperm(len(x), device="cuda").split(128):
            n = len(ids)
            shift = torch.empty(n, 2, device="cuda").uniform_(-5.0, 5.0)
            limits = (0.70, 1.26) if a.wide else (0.93, 1.07)
            scale = torch.empty(n, 1, device="cuda").uniform_(*limits)
            sample_grid = (grid[None] - shift[:, None, None, :] / 48.0) / scale[:, None, None, :]
            img = F.grid_sample(x[ids], sample_grid, padding_mode="reflection", align_corners=False)
            if a.wide:
                contrast = torch.empty(n, 1, 1, 1, device="cuda").uniform_(0.67, 1.4)
                sign = torch.where(torch.rand_like(contrast) < 0.3, -1.0, 1.0)
                img = (img - 0.4) * contrast * sign + 0.4
            img += torch.randn_like(img) * torch.rand(n, 1, 1, 1, device="cuda") * 0.056
            center = y[ids] * scale + shift
            h = net.heatmap(img.contiguous(memory_format=torch.channels_last))
            target = (-(net.coords[None] - center[:, None]).square().sum(2) / 12.0).softmax(1)
            error = h.softmax(1) @ net.coords - center
            loss = F.cross_entropy(h, target) + 0.32 * F.smooth_l1_loss(
                error, torch.zeros_like(error)
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        sched.step()
        if (epoch + 1) % 5 == 0 or epoch == 0:
            print(
                "LOC",
                epoch + 1,
                "training batch MAE",
                float(error.detach().abs().mean()),
                flush=True,
            )
            a.out.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                a.out,
                **{"locator." + k: v.detach().cpu().numpy() for k, v in net.state_dict().items()},
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--wide", action="store_true")
    p.add_argument("--data", type=Path, default=Path("runs"))
    p.add_argument("--out", type=Path, required=True)
    learn(p.parse_args())
