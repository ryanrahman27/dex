"""Train the visual matcher, spatial readouts, recurrent router and joint decoder."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import mujoco as mj
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from taku_live.adaptive import (
    MODES,
    ORIGIN,
    QUADRATIC,
    QUARTIC,
    SCHEMA,
    SPAN,
    AdaptiveNet,
    basis,
    view_features,
)
from taku_live.sim import World


def ridge(x, y, l2=1e-6):
    return np.linalg.solve(x.T @ x + l2 * np.eye(x.shape[1]), x.T @ y)


def fit_eyes(folder, device, stats):
    manifest = json.loads((folder / "manifest.json").read_text())
    stats["collection"] = manifest
    pixels = []
    labels = []
    images = []
    poses = []
    goals = []
    for shard in manifest["shards"]:
        with np.load(folder / shard["file"], allow_pickle=False) as data:
            images.append(data["rgb"])
            labels.append(data["mask"])
            poses.append(np.column_stack([data["tip"], data["target"]]))
            goals.append(data["goal"])
    x = np.concatenate(poses)
    image = np.concatenate(images)
    mask = np.concatenate(labels)
    goal = np.concatenate(goals)
    train = np.arange(len(x)) % 10 != 0

    def batches():
        for start in range(0, len(image), 48):
            sl = slice(start, start + 48)
            rgb = torch.as_tensor(image[sl], device=device).float()
            prompt = torch.as_tensor(goal[sl], device=device, dtype=torch.float32)

            def norm(a):
                return F.normalize(a - a.mean(-1, keepdim=True), dim=-1, eps=1e-4)

            a = ((norm(rgb) * norm(prompt)[:, None, None, None, :]).sum(-1) - 1) * 30
            b = (rgb.amax(-1) - rgb.amin(-1)) / rgb.amax(-1).clamp_min(1)
            y = torch.as_tensor(mask[sl], device=device)
            yield sl, a, b, y

    for sl, a, b, y in batches():
        z = torch.stack([a, b, y.float()], -1)[torch.as_tensor(train[sl], device=device)].reshape(
            -1, 3
        )
        pixels.extend([z[::54], z[z[:, 2] > 0][::8]])
    sample = torch.cat(pixels)
    p = nn.Parameter(torch.tensor([3.0, 6.0, 0.3], device=device))
    opt = torch.optim.Adam([p], lr=0.09)
    for _ in range(500):
        batch = sample[torch.randint(len(sample), (4096,), device=device)]
        logit = batch[:, 0] * p[0] + batch[:, 1] * p[1] + p[2]
        loss = F.binary_cross_entropy_with_logits(logit, batch[:, 2])
        opt.zero_grad()
        loss.backward()
        opt.step()
    coords = []
    masses = []
    axis = (torch.arange(128, device=device) + 0.5) / 128 - 0.5
    for sl, a, b, y in batches():
        heat = (p[0] * a + p[1] * b + p[2]).detach().sigmoid().square()
        mass = heat.sum((-2, -1))
        uv = (
            torch.stack([heat.sum(-2) @ axis, heat.sum(-1) @ axis], -1)
            / mass.clamp_min(1)[..., None]
        )
        coords.append(uv.cpu().numpy())
        masses.append(mass.cpu().numpy())
    coords = np.concatenate(coords)
    masses = np.concatenate(masses)
    weights = {"matcher": p.detach().cpu().numpy()}
    stats["matcher"] = weights["matcher"].tolist()
    z = (x[:, 2] - 0.71) / 0.06
    for i, name in enumerate(("external", "wrist")):
        features = view_features(coords[:, i], z)
        target = x[:, 3:] if not i else x[:, 3:] - x[:, :2]
        good = (
            (masses[:, i] > 40) & (x[:, 2] > 0.688)
            if not i
            else ((masses[:, i] > 105) & (np.linalg.norm(target, axis=1) < 0.052))
        )
        keep = train & good
        for _ in range(4):
            reg = ridge(features[keep], target[keep], 0.0002)
            error = np.linalg.norm(features @ reg - target, axis=1)
            keep = train & good & (error < np.quantile(error[train & good], 0.95))
        weights[name] = reg
        val = error[~train & good]
        stats[name] = {
            "validation": len(val),
            "median_p90_mm": np.round(np.quantile(val, [0.5, 0.9]) * 1e3, 3).tolist(),
        }
    print("Vision", stats["matcher"], stats["external"], stats["wrist"], flush=True)
    return weights


def fit_joints(rng, stats, *, place=False):
    w = World()
    points = rng.uniform([0.138, -0.352, 0.653], [0.282, -0.031, 0.767], (3000, 3))
    if place:
        points = rng.uniform([0.203, -0.379, 0.685], [0.365, -0.002, 0.762], (5000, 3))
    poses = []
    accepted = []
    for x in points:
        try:
            poses.append(w.c.solve(x, w.home))
            accepted.append(x)
        except ValueError:
            if not place:
                raise
    if place:
        stats["outside_teacher_workspace"] = len(points) - len(accepted)
    poses = np.array(poses)
    points = np.array(accepted)
    decoder = ridge(basis((points - ORIGIN) / SPAN, QUARTIC), poses - w.home)
    joint = poses + rng.normal(0, 0.005, poses.shape)
    tip = []
    for row in joint:
        w.d.qpos[w.c.q] = row
        mj.mj_fwdPosition(w.m, w.d)
        tip.append(w.tip.copy())
    features = basis((joint - w.home) * 3, QUADRATIC)
    encoder = ridge(features, (np.array(tip) - ORIGIN) / SPAN)
    test = rng.uniform([0.143, -0.34, 0.66], [0.271, -0.04, 0.765], (350, 3))
    if place:
        test = rng.uniform([0.213, -0.366, 0.693], [0.345, -0.014, 0.753], (500, 3))
    residual = []
    for v, q in zip(test, w.home + basis((test - ORIGIN) / SPAN, QUARTIC) @ decoder):
        w.d.qpos[w.c.q] = q
        mj.mj_fwdPosition(w.m, w.d)
        residual.append(np.linalg.norm(w.tip - v))
    stats["joint_decoder_p50_p95_mm"] = np.round(
        np.quantile(residual, [0.5, 0.95]) * 1e3, 3
    ).tolist()
    print("Decoder error", stats["joint_decoder_p50_p95_mm"], flush=True)
    return {"q0": w.home, "encode": encoder, "decode": decoder}


def fit_router(rng, device, stats):
    # Supervise the previous hidden state and the next decision separately.
    # Examples include large offsets during descent and stalled/open grasps.
    n = 150000
    mode = rng.integers(5, size=n)
    error = rng.uniform(0, 0.04, n)
    height = rng.uniform(0.658, 0.769, n)
    distance = rng.uniform(0, 0.065, n)
    closing = rng.uniform(0, 1, n)
    gap = rng.uniform(0.02, 0.067, n)
    speed = rng.uniform(0, 1.5, n)
    inputs = np.column_stack(
        [
            (height - 0.66) / 0.09,
            error / 0.03,
            distance / 0.04,
            gap / 0.066,
            closing,
            speed,
            np.eye(MODES)[mode],
        ]
    )
    outputs = np.select(
        [mode == 0, mode == 1, mode == 2, mode == 3, mode == 4],
        [
            np.where(error < 0.008, 1, 0),
            np.where(error > 0.018, 0, np.where((height < 0.664) & (error < 0.011), 2, 1)),
            np.where((closing > 0.84) & (gap < 0.054), 3, 2),
            np.where(height > 0.737, 4, 3),
            np.where(distance < 0.006, 5, 4),
        ],
    )
    x = torch.as_tensor(inputs, device=device, dtype=torch.float32)
    y = torch.as_tensor(outputs, device=device, dtype=torch.long)
    net = nn.Sequential(
        nn.Linear(12, 48), nn.ReLU(), nn.Linear(48, 48), nn.ReLU(), nn.Linear(48, MODES)
    ).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.006)
    for _ in range(2400):
        ids = torch.randint(n - 5000, (1024,), device=device)
        loss = F.cross_entropy(net(x[ids]), y[ids])
        opt.zero_grad()
        loss.backward()
        opt.step()
    stats["router_validation_accuracy"] = float(
        (net(x[-5000:]).argmax(1) == y[-5000:]).float().mean().item()
    )
    result = {}
    for i, l in enumerate(net[::2], 1):
        result[f"w{i}"] = l.weight.detach().cpu().numpy().T
        result[f"b{i}"] = l.bias.detach().cpu().numpy()
    return result


def fit_heads(rng):
    # Local feedback demonstrations. Each head regresses the full vector field,
    # jaw and terminal output. The policy chooses among them without time input.
    tip = rng.uniform([0.14, -0.345, 0.655], [0.275, -0.035, 0.766], (4000, 3))
    xy = rng.uniform([0.145, -0.345], [0.212, -0.035], (len(tip), 2))
    x = np.column_stack([xy - tip[:, :2], ORIGIN - tip, np.ones(len(tip))])
    heads = []
    for i in range(MODES):
        goal = np.empty_like(tip)
        goal[:, :2] = xy if i < 2 else tip[:, :2]
        goal[:, 2] = 0.661 if i in (1, 2) else 0.742
        if i >= 4:
            goal[:] = ORIGIN
        actions = np.column_stack(
            [
                (goal - tip) * 0.52,
                np.full(len(tip), 0.033 if i < 2 else 0.004),
                np.full(len(tip), float(i == 5)),
            ]
        )
        heads.append(ridge(x, actions))
    return {"heads": np.stack(heads)}


def train(args):
    start = perf_counter()
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    stats = {
        "seed": args.seed,
        "device": device,
        "torch": str(torch.__version__),
        "engine": mj.mj_versionString(),
    }
    print(device, flush=True)
    weights = fit_eyes(args.data, device, stats)
    weights.update(fit_joints(rng, stats))
    weights.update(fit_router(rng, device, stats))
    weights.update(fit_heads(rng))
    stats["elapsed_s"] = round(perf_counter() - start, 3)
    if device == "cuda":
        stats["peak_tensor_mib"] = round(torch.cuda.max_memory_allocated() / 2**20, 1)
    args.out.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(args.out / "pick.npz", schema=SCHEMA, **weights)
    AdaptiveNet(args.out / "pick.npz")
    (args.out / "training.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(stats, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=812)
    parser.add_argument("--data", type=Path, default=Path("runs/pick-data"))
    parser.add_argument("--out", type=Path, default=Path("runs/adaptive"))
    train(parser.parse_args())
