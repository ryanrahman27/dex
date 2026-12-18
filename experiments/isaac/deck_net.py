"""RGB survey policy. No imports of the scene, deck geometry, physics or evaluator."""

from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2] / "src/taku_live/checkpoints/performance"
NAMES = ("cross",) + tuple(
    k + s for s in "AB" for k in ("cue", "play", "loop", "jog", "filter", "pitch", "echo")
)


def block(n, m, stride=1):
    return nn.Sequential(nn.Conv2d(n, m, 3, stride, 1, bias=False), nn.BatchNorm2d(m), nn.SiLU())


def polynomial(uv):
    u, v = ((uv - uv.new_tensor([288.0, 192.0])) / 200.0).unbind(-1)
    return torch.stack(
        (torch.ones_like(u), u, v, u * v, u * u, v * v, u**3, u * v * v, u * u * v, v**3), -1
    )


class Finder(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(block(3, 24, 2), block(24, 32, 2), block(32, 32))
        # Image coordinates disambiguate repeated symbols on the two decks.
        y, x = torch.meshgrid(torch.linspace(-1, 1, 96), torch.linspace(-1, 1, 144), indexing="ij")
        self.register_buffer("coords", torch.stack([x, y]))
        self.register_buffer("map", torch.zeros(len(NAMES), 10, 3))
        self.down = nn.Sequential(block(34, 48, 2), block(48, 48), block(48, 64), block(64, 64))
        self.deep = nn.Sequential(block(64, 96, 2), block(96, 96), block(96, 96))
        self.up = nn.Sequential(block(160, 64), block(64, 48))
        self.head = nn.Sequential(block(80, 48), block(48, 32), nn.Conv2d(32, len(NAMES), 1))
        self.orientation = nn.Sequential(
            block(96, 32), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(32, 1)
        )

    def forward(self, x):
        x = x.float() / 255.0
        x = (x - x.mean((1, 2, 3), keepdim=True)) * torch.rsqrt(
            x.var((1, 2, 3), keepdim=True) + 0.004
        )
        a = self.stem(x)
        b = self.down(torch.cat([a, self.coords.expand(len(a), -1, -1, -1)], 1))
        c = self.deep(b)
        d = self.up(torch.cat([F.interpolate(c, scale_factor=2), b], 1))
        return self.head(
            torch.cat([F.interpolate(d, scale_factor=2), a], 1)
        ).float(), self.orientation(c).float().flatten()

    def locate(self, images):
        heat, yaw = self(images)
        _b, _k, h, w = heat.shape
        probs = heat.flatten(2).softmax(-1).view_as(heat)
        masses = F.avg_pool2d(probs, 7, 1, 3) * 49
        confidence, best = masses.flatten(2).max(-1)
        grid = torch.arange(h * w, device=images.device)
        mask = ((grid % w - best.unsqueeze(-1) % w).abs() <= 3) & (
            (grid // w - best.unsqueeze(-1) // w).abs() <= 3
        )
        weights = probs.flatten(2) * mask
        centers = torch.stack((grid % w, grid // w), 1).float() * 4 + 2
        pixel = weights @ centers / weights.sum(-1, keepdim=True).clamp_min(1.0e-8)
        xyz = torch.einsum("bkd,kdc->bkc", polynomial(pixel), self.map)
        return xyz, confidence, yaw * 0.1, pixel


RAILS = ("cross", "pitchA", "pitchB")


class Slider(nn.Module):
    """Measure the cap relative to its own visible rail, before grasping."""

    def __init__(self):
        super().__init__()
        self.augment = False
        self.read = nn.Sequential(
            block(3, 24, 2),
            block(24, 32, 2),
            block(32, 48, 2),
            block(48, 64, 2),
            block(64, 64, 2),
            nn.Flatten(),
            nn.Linear(64 * 4 * 4, 128),
            nn.SiLU(),
            nn.Linear(128, 1),
        )
        y, x = torch.meshgrid(
            torch.linspace(-44, 44, 128), torch.linspace(-92, 92, 128), indexing="ij"
        )
        self.register_buffer("grid", torch.stack([x, y], -1))

    def forward(self, images, centers):
        b, k, _ = centers.shape
        uv = centers[:, :, None, None, :] + self.grid
        grid = uv / images.new_tensor([288.0, 192.0], dtype=torch.float) - 1
        patch = F.grid_sample(images.float(), grid.view(b, k * 128, 128, 2), align_corners=False)
        x = patch.view(b, 3, k, 128, 128).transpose(1, 2).reshape(-1, 3, 128, 128) / 255.0
        if self.training and self.augment:
            # Independently vary exposure, white balance, read noise and blur
            # on each crop. A visible cap can still have a dim rail.
            def rand():
                return torch.rand((len(x), 1, 1, 1), device=x.device)

            gain = 0.35 + rand() * 0.97
            color = 0.80 + torch.rand((len(x), 3, 1, 1), device=x.device) * 0.40
            blur = rand().square()
            x = x.lerp(F.avg_pool2d(x, 3, 1, 1), blur)
            x = (x * gain * color + torch.randn_like(x) * rand() * 0.085).clamp(0, 1)
        return self.read((x - x.mean((1, 2, 3), keepdim=True)) * 4.0).view(b, k)


class Survey:
    def __init__(self, path=ROOT / "survey.pt", device="cuda", *, wide=False):
        self.device = device
        self.model = Finder()
        self.model.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
        self.model.to(device).eval()
        self.slider = Slider()
        rails = "wide_sliders.pt" if wide else "sliders.pt"
        self.slider.load_state_dict(
            torch.load(path.with_name(rails), weights_only=True, map_location="cpu")
        )
        self.slider.to(device).eval()

    @torch.inference_mode()
    def __call__(self, image):
        if image.shape != (384, 576, 3) or image.dtype != np.uint8 or image.std() < 5:
            raise ValueError("Missing color survey")
        x = torch.as_tensor(image.copy(), device=self.device).permute(2, 0, 1)[None]
        xyz, confidence, angle, uv = self.model.locate(x)
        pos = self.slider(x, uv[:, [NAMES.index(k) for k in RAILS]])[0].clamp(-1, 1) * 0.033
        return (
            {key: (p, float(c)) for key, p, c in zip(NAMES, xyz[0].cpu().numpy(), confidence[0])},
            float(angle[0]),
            dict(zip(RAILS, pos.tolist())),
        )
