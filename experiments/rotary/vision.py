"""Learn the direction of the selector lever from centered RGB frames."""

import argparse
import math
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn


class Reader(nn.Module):
    """A polar resampler followed by a circular CNN and a soft angular readout."""

    def __init__(self):
        super().__init__()
        angle = torch.arange(128) * (2 * math.pi / 128)
        axis = torch.stack((angle.cos(), angle.sin()), -1)
        radius = torch.linspace(0.045, 0.36, 16)
        self.register_buffer("rays", axis)
        self.register_buffer(
            "grid", axis[None, :, :] * radius[:, None, None] * torch.tensor([1.0, -1.0])
        )
        self.conv = nn.Sequential(
            nn.Conv1d(32, 64, 5, padding=2, padding_mode="circular"),
            nn.SiLU(),
            nn.Conv1d(64, 64, 7, padding=3, padding_mode="circular"),
            nn.SiLU(),
            nn.Conv1d(64, 32, 7, dilation=2, padding=6, padding_mode="circular"),
            nn.SiLU(),
            nn.Conv1d(32, 1, 1),
        )

    def score(self, rgb, aug=False, center=None):
        x = rgb.float().mean(-1).unsqueeze(1) / 255.0
        n = x.shape[0]
        grid = self.grid.expand(n, -1, -1, -1)
        if center is not None:
            grid = grid + center[:, None, None, :]
        if aug:
            scale = torch.empty(n, 1, 1, 1, device=x.device).uniform_(0.9, 1.09)
            shift = torch.empty(n, 1, 1, 2, device=x.device).uniform_(-0.019, 0.019)
            grid = grid * scale + shift
            x = x + torch.randn_like(x) * 0.042
        signal = F.grid_sample(x, grid, align_corners=False)[:, 0]
        signal = signal - signal.mean(-1, keepdim=True)
        signal = signal / (signal.square().mean((1, 2), keepdim=True) + 0.0003).sqrt()
        return self.conv(torch.cat((signal, signal.abs()), 1))[:, 0]

    def forward(self, rgb, center=None):
        xy = self.score(rgb, center=center).softmax(-1) @ self.rays
        return torch.atan2(xy[:, 1], xy[:, 0])


def learn(a):
    torch.manual_seed(a.seed)
    device = "cuda"
    sets = [torch.load(path, map_location="cpu", weights_only=True) for path in a.data]
    x, y = (torch.cat([d[key] for d in sets]).to(device) for key in ("rgb", "theta"))
    net = Reader().to(device)
    idx = torch.randperm(len(x), device=device)
    test, train = idx[: len(x) // 10], idx[len(x) // 10 :]
    opt = torch.optim.AdamW(net.parameters(), lr=0.003)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs, eta_min=0.0001)
    labels = ((torch.stack([y.cos(), y.sin()], 1) @ net.rays.T) * 550).softmax(-1)
    for epoch in range(a.epochs):
        for ids in train[torch.randperm(len(train), device=device)].split(256):
            loss = F.cross_entropy(net.score(x[ids], True), labels[ids])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        sched.step()
        if (epoch + 1) % 5 == 0 or epoch == 0:
            with torch.no_grad():
                err = (net(x[test]) - y[test]).abs().rad2deg()
                print(
                    "VALID",
                    epoch + 1,
                    float(err.mean()),
                    float(err.quantile(0.95)),
                    float(err.max()),
                    flush=True,
                )
    a.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(net.state_dict(), a.out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path, nargs="+")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=391)
    p.add_argument("--epochs", type=int, default=35)
    learn(p.parse_args())
