"""Convolutional visuomotor heads. Only image pixels and the skill selector enter the encoders."""

from pathlib import Path

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[2] / "src/taku_live/checkpoints/rgb"
NAMES = ("patch", "level", "dial", "key")


def conv(a, b, k=3, stride=1):
    return nn.Sequential(
        nn.Conv2d(a, b, k, stride, (k - 1) // 2, bias=False), nn.BatchNorm2d(b), nn.SiLU()
    )


class Encoder(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.kind = kind
        self.trunk = nn.Sequential(
            conv(3, 24, 5, 2),
            conv(24, 32, 3, 2),
            conv(32, 32),
            conv(32, 64, 3, 2),
            conv(64, 64),
            conv(64, 96, 3, 2),
            conv(96, 96),
            conv(96, 32, 1),
        )
        outputs = {"survey": 12, "hand": 4 * 8, "turn": 2, "rail": 3}[kind]
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(3200, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Linear(256, 192),
            nn.SiLU(),
            nn.Linear(192, outputs),
        )
        self.register_buffer("mean", torch.zeros(outputs))
        self.register_buffer("scale", torch.ones(outputs))

    def forward(self, x):
        x = x.float() / 255
        mean = x.mean((1, 2, 3), keepdim=True)
        x = (x - mean) * torch.rsqrt(x.var((1, 2, 3), keepdim=True) + 0.0025)
        return self.head(self.trunk(x))

    def predict(self, x):
        return self(x) * self.scale + self.mean


class Vision:
    def __init__(self, folder=ROOT, device="cuda", ensemble=False):
        self.device = device
        self.nets = {}
        kinds = ["survey", "hand", "turn", "rail"]
        if ensemble:
            kinds.append("axis")
        for kind in kinds:
            model = Encoder("rail" if kind == "axis" else kind)
            model.load_state_dict(
                torch.load(folder / (kind + ".pt"), map_location="cpu", weights_only=True)
            )
            self.nets[kind] = model.eval().to(device, memory_format=torch.channels_last)

    @torch.inference_mode()
    def infer(self, kind, rgb, task):
        if rgb.shape != (160, 160, 3) or rgb.dtype != np.uint8 or rgb.std() < 4:
            raise ValueError("Missing RGB observation")
        x = torch.as_tensor(rgb.copy(), device=self.device).permute(2, 0, 1).unsqueeze(0)
        if kind == "turn":
            x = torch.cat([x.rot90(i, (2, 3)) for i in range(4)])
        if kind in ("hand", "rail"):
            x = torch.cat([x, x.flip(3)])
        batch = self.nets[kind].predict(x).cpu().numpy().astype(float)
        if kind == "turn":
            batch = np.stack(
                [
                    np.array([[0.0, 1.0], [-1.0, 0.0]]) @ p
                    if i == 1
                    else -p
                    if i == 2
                    else np.array([[0.0, -1.0], [1.0, 0.0]]) @ p
                    if i == 3
                    else p
                    for i, p in enumerate(batch)
                ]
            )
        if kind == "hand":
            batch[1].reshape(4, 8)[:, [0, 5, 6]] *= -1
        if kind == "rail":
            if "axis" in self.nets:
                second = self.nets["axis"].predict(x).cpu().numpy().astype(float)
                batch[:, :2] = (batch[:, :2] + second[:, :2]) * 0.5
            batch[1, 2] *= -1
        pred = batch.mean(0)
        if not np.isfinite(pred).all():
            raise ValueError("Nonfinite policy output")
        return pred if kind in ("turn", "rail") else pred.reshape(4, -1)[NAMES.index(task)]
