"""Fit an RGB segmentation network, camera calibration and four action policies."""

import argparse
import json
from pathlib import Path

import numpy as np

from taku_live.workshop_vision import SCHEMA, design, pixels


def read(folder):
    for f in sorted(folder.glob("*.npz")):
        with np.load(f) as batch:
            yield from zip(*(batch[k] for k in ("rgb", "mask", "xy", "visible")))


def vision(a, stats):
    import torch
    from torch import nn

    torch.manual_seed(a.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Training on", device, flush=True)
    rng = np.random.default_rng(a.seed)
    data = []
    for j, (rgb, mask, _, _) in enumerate(read(a.data)):
        if j % 10 == 0:
            continue
        idx = rng.integers(0, mask.size, 320)
        fg = np.flatnonzero(mask)
        if len(fg):
            idx = np.r_[idx, rng.choice(fg, 160)]
        data.append(np.column_stack((rgb.reshape(-1, 3)[idx], mask.ravel()[idx])))
    train = torch.as_tensor(np.vstack(data), device=device)
    model = nn.Sequential(nn.Linear(3, 16), nn.ReLU(), nn.Linear(16, 6)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.021, weight_decay=1e-4)
    for k in range(a.steps):
        batch = train[torch.randint(len(train), (4096,), device=device)]
        x = (batch[:, :3].float() / 255 + torch.randn((4096, 3), device=device) * 0.012).clamp_(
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
    stats.update(
        device=device,
        steps=a.steps,
        training_pixels=len(train),
        final_batch_loss=float(loss.detach().cpu()),
    )
    bad = np.zeros(5, int)
    points = []
    for j, (rgb, mask, xy, visible) in enumerate(read(a.data)):
        uv = pixels(rgb, p)
        for i, u in enumerate(uv):
            if not visible[i]:
                continue
            if not np.isfinite(u).all():
                bad[i] += 1
                continue
            points.append((design(i, u), xy[i], j % 10 == 0, i))
    x, y, val, indices = map(np.stack, zip(*points))
    keep = ~val
    for _ in range(3):
        p["map"] = np.linalg.lstsq(x[keep], y[keep], rcond=1e-8)[0]
        err = np.linalg.norm(x @ p["map"] - y, axis=1) * 1000
        keep = (~val) & (err < 7)
    stats.update(
        images=j + 1,
        missing=bad.tolist(),
        validation_targets=int(sum(val)),
        p50_p95_max_mm={
            str(i): np.quantile(err[val & (indices == i)], [0.5, 0.95, 1.0]).round(3).tolist()
            for i in range(5)
        },
    )
    print(stats, flush=True)
    return p


def actions(rng, skill):
    # Three-dimensional relative goals plus a constant and a grip command.
    n = 24000
    ref = rng.uniform([0.125, -0.379, 0.661], [0.309, -0.014, 0.790], (n, 3))
    xy = rng.uniform([0.14, -0.369], [0.303, -0.022], (n, 2))
    direction = rng.choice([-1, 1], (n, 1))
    off = direction * np.array([0.103, 0.0, 0.0])
    depth = {"slide": 0.690, "lift": 0.684, "seat": 0.688, "press": 0.683}[skill]
    goal = np.column_stack((xy, np.zeros(n)))
    park = np.array([0.133, -0.232, 0.778])
    design = np.column_stack((goal - ref, park - ref, off, np.ones(n)))
    heads = []
    for phase in range(6):
        target = goal.copy()
        target[:, 2] = 0.778 if phase in (0, 4) else depth
        if phase == 5:
            target[:] = park
        elif skill == "slide" and phase in (3, 4):
            target += off
        elif skill == "press" and phase in (0, 1):
            target[:, 2] = 0.778 if phase == 0 else 0.701
        closed = {
            "slide": phase in (2, 3),
            "lift": phase >= 2,
            "seat": phase < 2,
            "press": phase <= 3,
        }[skill]
        delta = (target - ref) * rng.uniform(0.42, 0.57, (n, 1))
        labels = np.column_stack((delta, np.full(n, 0.003 if closed else 0.033)))
        labels += rng.normal(0, 0.0001, labels.shape)
        heads.append(np.linalg.lstsq(design, labels, rcond=1e-7)[0])
    return np.stack(heads)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("runs/workshop-data"))
    p.add_argument("--out", type=Path, default=Path("runs/workshop-prior"))
    p.add_argument("--steps", type=int, default=2200)
    p.add_argument("--seed", type=int, default=376)
    a = p.parse_args()
    a.out.mkdir(exist_ok=True, parents=True)
    stats = {"seed": a.seed, "control_pairs_per_phase": 24000}
    params = vision(a, stats)
    rng = np.random.default_rng(a.seed)
    for skill in ("slide", "lift", "seat", "press"):
        params[skill] = actions(rng, skill)
    np.savez_compressed(a.out / "skills.npz", **params, schema=SCHEMA, offset=np.zeros((4, 2)))
    (a.out / "training.json").write_text(json.dumps(stats, indent=2) + "\n")


if __name__ == "__main__":
    main()
