"""Distill camera-guided tray placement and learned reactive withdrawal from supervision."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import mujoco as mj
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from train_pick import fit_joints, ridge

from taku_live.adaptive import ORIGIN
from taku_live.transfer import SCHEMA, TRAYS, TransferNet, tray_descriptor


def visual(folder, device, stats):
    manifest = json.loads((folder / "manifest.json").read_text())
    stats["data"] = manifest
    rows = []
    misses = 0
    for item in manifest["shards"]:
        with np.load(folder / item["file"], allow_pickle=False) as data:
            for i, (image, idx, center, slot) in enumerate(
                zip(data["rgb"], data["index"], data["center"], data["slot"])
            ):
                obs = tray_descriptor(image, tuple(TRAYS)[idx])
                if obs is None:
                    misses += 1
                    continue
                rows.append((*obs, idx, center, slot, i % 10 != 0))
    spatial, occ, tray, xy, label, train = map(np.stack, zip(*rows))
    maps = []
    for i in range(2):
        take = train & (tray == i)
        maps.append(ridge(spatial[take], xy[take], 0.0002))
    pred = np.einsum("bi,bij->bj", spatial, np.stack(maps)[tray])
    error = np.linalg.norm(pred - xy, axis=1)
    x = torch.tensor(occ, device=device, dtype=torch.float32)
    y = torch.tensor(label, device=device, dtype=torch.float32)
    keep = torch.as_tensor(train, device=device)
    w = nn.Parameter(torch.zeros(73, 2, device=device))
    opt = torch.optim.Adam([w], lr=0.09)
    a, b = x[keep], y[keep]
    for _ in range(450):
        loss = F.binary_cross_entropy_with_logits(a @ w, b) + 0.00004 * w.square().sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
    weights = w.detach().cpu().numpy()
    stats["vision"] = {
        "missed": misses,
        "validation": int((~train).sum()),
        "center_p50_p95_mm": np.round(np.quantile(error[~train], [0.5, 0.95]) * 1000, 3).tolist(),
        "both_slots_correct": float(
            np.all((occ[~train] @ weights > 0) == label[~train], axis=1).mean()
        ),
    }
    print(stats["vision"], flush=True)
    return {"mapping": np.stack(maps), "occupancy": weights}


def fit_classifier(x, y, net, device, epochs, stats, key):
    net = net.to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.006)
    x = torch.as_tensor(x, device=device, dtype=torch.float32)
    y = torch.as_tensor(y, device=device, dtype=torch.long)
    for _ in range(epochs):
        idx = torch.randint(len(x) - 5000, (1024,), device=device)
        loss = F.cross_entropy(net(x[idx]), y[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        stats[key] = float((net(x[-5000:]).argmax(1) == y[-5000:]).float().mean().item())
    return [(l.weight.detach().cpu().numpy().T, l.bias.detach().cpu().numpy()) for l in net[::2]]


def fit_feedback(rng, device, stats):
    n = 160000
    mode = rng.integers(5, size=n)
    err = rng.uniform(0, 0.048, n)
    height = rng.uniform(0.665, 0.765, n)
    dist = rng.uniform(0, 0.067, n)
    opening = rng.uniform(0, 1, n)
    gap = rng.uniform(0.026, 0.069, n)
    speed = rng.uniform(0, 1.9, n)
    x = np.column_stack(
        [
            (height - 0.66) / 0.09,
            err / 0.03,
            dist / 0.04,
            gap / 0.066,
            opening,
            speed,
            np.eye(6)[mode],
        ]
    )
    y = np.select(
        [mode == 0, mode == 1, mode == 2, mode == 3, mode == 4],
        [
            np.where(err < 0.007, 1, 0),
            np.where(err > 0.018, 0, np.where((height < 0.696) & (err < 0.011), 2, 1)),
            np.where((opening > 0.83) & (gap > 0.061), 3, 2),
            np.where(height > 0.737, 4, 3),
            np.where(dist < 0.006, 5, 4),
        ],
    )
    router = nn.Sequential(
        nn.Linear(12, 48), nn.ReLU(), nn.Linear(48, 48), nn.ReLU(), nn.Linear(48, 6)
    )
    weights = {}
    for i, (w, b) in enumerate(
        fit_classifier(x, y, router, device, 2400, stats, "release_accuracy"), 1
    ):
        weights[f"w{i}"], weights[f"b{i}"] = w, b
    # During a disturbed descent, learn to regain vertical clearance before
    # trying to follow the moving object. The only signals are observed changes.
    z = rng.uniform(0.655, 0.765, n)
    gap = rng.uniform(0.061, 0.075, n)
    jump = rng.uniform(0, 0.04, n)
    closing = rng.choice([0.0, 0.0, 0.0, 0.25, 0.75, 1.0], n)
    active = rng.integers(2, size=n)
    x = np.column_stack([(z - 0.7) / 0.045, (gap - 0.066) / 0.004, jump / 0.02, closing, active])
    y = (closing < 0.1) & np.where(
        active == 1, z < 0.733, (z < 0.721) & ((gap > 0.0676) | (jump > 0.013))
    )
    net = nn.Sequential(nn.Linear(5, 24), nn.ReLU(), nn.Linear(24, 2))
    (w, b), (v, c) = fit_classifier(x, y, net, device, 1800, stats, "withdraw_accuracy")
    weights.update(aw=w, ab=b, bw=v[:, 1] - v[:, 0], bb=c[1:] - c[:1])
    pos = rng.uniform([0.20, -0.38, 0.665], [0.389, -0.005, 0.758], (5000, 3))
    xy = rng.uniform([0.28, -0.372], [0.38, -0.008], (len(pos), 2))
    design = np.column_stack([xy - pos[:, :2], ORIGIN - pos, np.ones(len(pos))])
    heads = []
    for i in range(7):
        target = pos.copy()
        if i < 2:
            target[:, :2] = xy
        target[:, 2] = 0.692 if i in (1, 2) else 0.746
        if i in (4, 5):
            target[:] = ORIGIN
        controls = np.column_stack(
            [
                0.50 * (target - pos),
                np.full(len(pos), 0.004 if i < 2 else 0.033),
                np.full(len(pos), float(i == 5)),
            ]
        )
        heads.append(ridge(design, controls))
    weights["heads"] = np.stack(heads[:6])
    weights["retreat"] = heads[6]
    return weights


def train(args):
    start = perf_counter()
    torch.manual_seed(args.seed)
    torch.set_num_threads(4)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    rng = np.random.default_rng(args.seed)
    stats = {
        "seed": args.seed,
        "engine": mj.mj_versionString(),
        "device": device,
        "torch": str(torch.__version__),
    }
    params = visual(args.data, device, stats)
    params.update(fit_joints(rng, stats, place=True))
    params.update(fit_feedback(rng, device, stats))
    args.out.mkdir(exist_ok=True, parents=True)
    path = args.out / "transfer.npz"
    np.savez_compressed(path, schema=SCHEMA, **params)
    TransferNet(path)
    stats["seconds"] = round(perf_counter() - start, 2)
    print(stats, flush=True)
    (args.out / "training.json").write_text(json.dumps(stats, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=61)
    p.add_argument("--data", type=Path, default=Path("runs/tray-data"))
    p.add_argument("--out", type=Path, default=Path("runs/transfer"))
    train(p.parse_args())
