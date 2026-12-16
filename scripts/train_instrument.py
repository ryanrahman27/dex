"""Fit the camera, projection and shared motor primitives before reward tuning."""

import argparse
import json
from pathlib import Path

import numpy as np

from taku_live.instrument_vision import SCHEMA, design, pixels


def read(root):
    for path in sorted(root.glob("*.npz")):
        with np.load(path) as f:
            yield from zip(f["rgb"], f["label"], f["xy"])


def fit(a, stats):
    import torch
    from torch import nn

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    samples = []
    for j, (rgb, label, _) in enumerate(read(a.data)):
        if j % 10 == 0:
            continue
        idx = np.r_[rng.integers(label.size, size=640), rng.choice(np.flatnonzero(label), 384)]
        samples.append(np.column_stack((rgb.reshape(-1, 3)[idx], label.ravel()[idx])))
    data = torch.as_tensor(np.vstack(samples), device=device)
    print(device, len(data), flush=True)
    model = nn.Sequential(nn.Linear(3, 24), nn.ReLU(), nn.Linear(24, 8)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.017, weight_decay=0.0001)
    for _ in range(a.steps):
        batch = data[torch.randint(len(data), (4096,), device=device)]
        x = (batch[:, :3].float() / 255 + torch.randn((4096, 3), device=device) * 0.015).clamp_(
            0, 1
        )
        loss = nn.functional.cross_entropy(model(x), batch[:, 3].long())
        opt.zero_grad()
        loss.backward()
        opt.step()
    p = {
        k: v.detach().cpu().numpy().T.copy()
        for k, v in zip(("conv", "bias", "classes", "prior"), model.parameters())
    }
    points = []
    missing = np.zeros(6, int)
    for j, (rgb, label, xy) in enumerate(read(a.data)):
        for i, x in enumerate(design(pixels(rgb, p))):
            if np.isfinite(x).all():
                points.append((x, xy[i], j % 10 == 0, i))
            else:
                missing[i] += 1
    x, y, val, index = map(np.stack, zip(*points))
    keep = ~val
    for _ in range(3):
        p["map"] = np.linalg.lstsq(x[keep], y[keep], rcond=1e-8)[0]
        err = np.linalg.norm(x @ p["map"] - y, axis=1) * 1000
        keep = (~val) & (err < 3)
    stats.update(
        seed=a.seed,
        images=j + 1,
        training_pixels=len(data),
        steps=a.steps,
        device=device,
        missing=missing.tolist(),
        validation_mm_p50_p95_max=[
            np.quantile(err[val & (index == i)], [0.5, 0.95, 1]).round(3).tolist() for i in range(6)
        ],
    )
    # Distill bounded Cartesian servo examples. Inputs are waypoint error, encoder
    # tracking error and the requested half aperture. All lengths are in metres.
    heads = []
    for velocity, lead in ((0.008, 0.04), (0.004, 0.08), (0.0027, 0.10), (0.00165, 0.16)):
        n = 48000
        diff = rng.normal(0, 1, (n, 3)) * rng.uniform(0.12, 1.1, (n, 1)) * velocity
        lag = rng.normal(0, 0.002, (n, 3))
        grip = rng.uniform(0.002, 0.033, (n, 1))
        x = np.column_stack([diff, lag, grip])
        v = diff * rng.uniform(0.54, 0.66, (n, 1)) + lead * lag
        v /= np.maximum(1, np.linalg.norm(v, axis=1, keepdims=True) / velocity)
        heads.append(np.linalg.lstsq(x, np.column_stack([v, grip]), rcond=1e-7)[0])
    stats.update(motor_pairs=n * len(heads))
    p.update(
        motor=np.stack(heads),
        schema=SCHEMA,
        params=np.array([0.694, 0.668, 0.000, 0.004, 0.0006, 0.0008, 0.002, 0.0016]),
    )
    return p


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("runs/instrument-data"))
    p.add_argument("--out", type=Path, default=Path("runs/instrument-prior"))
    p.add_argument("--steps", type=int, default=2100)
    p.add_argument("--seed", type=int, default=776)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    stats = {}
    np.savez_compressed(a.out / "skills.npz", **fit(a, stats))
    (a.out / "training.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(stats)
