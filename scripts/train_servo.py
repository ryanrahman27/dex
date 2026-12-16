"""Train the pixel encoder and action head jointly on randomized MuJoCo RGB renders."""

import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from taku_live.scene import BINS, COLORS, TABLE
from taku_live.servo import LABELS, SCHEMA, SIZE, ServoNet, servo_view
from taku_live.sim import HOVER, World
from taku_live.vision import LOOK, color_masks


def examples(count, seed):
    """Draw scene commands before rendering. Labels never enter the deployed network."""
    if (*COLORS, *BINS) != LABELS:
        raise ValueError("Training labels must match the action head order")
    rng = np.random.default_rng(seed)
    w = World()
    trays = [[w.m.geom(name + s).id for s in ("", "_x-1", "_x1", "_y-1", "_y1")] for name in BINS]
    rest = w.m.geom_pos.copy()
    images, tips, goals, masks = [], [], [], []
    with mj.Renderer(w.m, height=SIZE, width=SIZE) as renderer:
        for i in range(count):
            d = w.d
            # Vary the two trays and the commanded block poses independently.
            shift = rng.uniform([-0.011, -0.002], [0.011, 0.002], (2, 2))
            centers = np.array(list(BINS.values())) + shift
            for j, ids in enumerate(trays):
                w.m.geom_pos[ids, :2] = rest[ids, :2] + shift[j]
            points = np.column_stack(
                [
                    rng.uniform(0.151, 0.212, 3),
                    rng.permutation([-0.30, -0.19, -0.08]) + rng.uniform(-0.024, 0.024, 3),
                ]
            )
            placed = rng.integers(0, 3)
            for j, name in enumerate(COLORS):
                if j < placed:
                    points[j] = centers[j] + [rng.choice([-0.028, 0.028]), 0]
                d.joint(name).qpos[:3] = [*points[j], TABLE + 0.021 + (0.004 if j < placed else 0)]
            if i % 4 == 0:
                tip = LOOK
            else:
                p = points[rng.integers(3)] if i % 2 else centers[rng.integers(2)]
                tip = np.r_[p + rng.uniform(-0.045, 0.045, 2), rng.uniform(0.694, HOVER + 0.018)]
            try:
                d.qpos[w.c.q] = w.c.solve(tip, w.home)
            except ValueError:
                d.qpos[w.c.q] = w.home
            mj.mj_forward(w.m, d)
            rgb = servo_view(renderer, d)
            mask = np.full((SIZE, SIZE), 5, dtype=np.uint8)
            weak = color_masks(rgb)
            for idx, label in enumerate(LABELS):
                mask[weak[label]] = idx
            images.append(rgb)
            masks.append(mask)
            tips.append(w.c.tip(d)[:2])
            goals.append(np.vstack([points, centers]))
    return tuple(np.stack(x) for x in (images, masks, tips, goals))


class Network(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 16, 3, padding=1)
        self.head = nn.Conv2d(16, 6, 1)
        # Pinhole scale initializes the two projection heads. Both are optimized.
        init = torch.tensor([[0, 0.45], [0.75, 0], [0, 0], [0, 0], [0.25, -0.19]])
        self.action = nn.Parameter(torch.stack([init, init]))
        self.register_buffer("axis", (torch.arange(SIZE) + 0.5) / SIZE - 0.5)

    def forward(self, x, tip):
        logits = self.head(F.leaky_relu(self.conv(x), 0.1))
        attention = logits.softmax(1)[:, :5].square()
        mass = attention.sum((2, 3))
        u = (attention.sum(2) @ self.axis) / mass.clamp_min(1)
        v = (attention.sum(3) @ self.axis) / mass.clamp_min(1)
        features = torch.stack([u, v, u * v, v * v, torch.ones_like(u)], -1)
        xy = torch.cat([features[:, :3] @ self.action[0], features[:, 3:] @ self.action[1]], 1)
        return xy - tip[:, None], logits, mass

    def export(self):
        return {
            key: x.detach().cpu().tolist()
            for key, x in {
                "conv": self.conv.weight.permute(2, 3, 1, 0).reshape(27, 16),
                "bias": self.conv.bias,
                "head": self.head.weight[:, :, 0, 0].T,
                "offset": self.head.bias,
                "action": self.action,
            }.items()
        }


def train(args):
    if args.frames < 64 or args.steps < 10:
        raise ValueError("Need at least 64 frames and 10 optimizer steps")
    torch.manual_seed(args.seed)
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(4)
    print("Generating paired RGB and Cartesian commands on", device, flush=True)
    arrays = examples(args.frames, args.seed)
    images, masks, tips, goals = [torch.as_tensor(x, device=device) for x in arrays]
    x = images.float().permute(0, 3, 1, 2) / 255
    y = masks.long()
    tips = tips.float()
    target = goals.float() - tips[:, None]
    model = Network().to(device)
    optimizer = torch.optim.Adam(
        [
            {"params": list(model.conv.parameters()) + list(model.head.parameters()), "lr": 0.018},
            {"params": [model.action], "lr": 0.0015},
        ]
    )
    weights = torch.tensor([5, 5, 5, 2, 2, 0.45], device=device)
    split = args.frames * 9 // 10
    for step in range(args.steps):
        idx = torch.randint(split, (16,), device=device)
        batch = x[idx]
        jitter = torch.rand((16, 3, 1, 1), device=device) * 0.10 + 0.95
        action, logits, _ = model((batch * jitter).clamp(0, 1), tips[idx])
        # Auxiliary weak color labels bootstrap attention. The Cartesian action
        # objective backpropagates through the projection, pooling and both convolutions.
        pixel = F.cross_entropy(logits, y[idx], weight=weights)
        error = F.smooth_l1_loss(100 * action, 100 * target[idx], beta=0.25)
        warmup = min(400, args.steps // 4)
        ramp = min(300, args.steps // 4)
        loss = pixel + 0.15 * min(1, max(0, (step - warmup) / ramp)) * error
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step == int(0.8 * args.steps):
            for group in optimizer.param_groups:
                group["lr"] *= 0.2
        if (step + 1) % 200 == 0:
            print(
                step + 1,
                "pixel",
                round(pixel.item(), 4),
                "action",
                round(error.item(), 4),
                flush=True,
            )
    with torch.no_grad():
        action, _, mass = model(x[split:], tips[split:])
        errors = (action - target[split:]).norm(dim=-1) * 1000
        metrics = {
            name: [
                round(float(n), 3)
                for n in torch.quantile(z, torch.tensor([0.5, 0.95], device=device)).tolist()
            ]
            for name, z in [("pick_mm", errors[:, :3]), ("tray_mm", errors[:, 3:])]
        }
        print("Validation median and p95", metrics, flush=True)
        print("Median attention mass", mass.median(dim=0).values.tolist(), flush=True)
    record = {
        "schema": SCHEMA,
        "size": SIZE,
        "labels": LABELS,
        "seed": args.seed,
        "frames": args.frames,
        "steps": args.steps,
        "validation": metrics,
        "weights": model.export(),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(record, indent=2) + "\n")
    deployed = ServoNet(args.out)
    for i in range(3):
        diff, area = deployed.predict(arrays[0][split + i], arrays[2][split + i])
        np.testing.assert_allclose(diff, action[i].cpu().numpy(), atol=2e-5)
        np.testing.assert_allclose(area, mass[i].cpu().numpy(), rtol=2e-4, atol=0.002)
    print("NumPy export verified", args.out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("runs/servo.json"))
    parser.add_argument("--frames", type=int, default=640)
    parser.add_argument("--steps", type=int, default=1600)
    parser.add_argument("--seed", type=int, default=73)
    train(parser.parse_args())
