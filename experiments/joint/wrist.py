"""Collect tilted, off-center grasp images and adapt the polar angle reader."""

import argparse
from pathlib import Path

import mujoco as mj
import numpy as np
import torch
import torch.nn.functional as F

from experiments.joint.motor import Chain
from experiments.rotary.vision import Reader
from taku_live.joint_scene import Station, set_rotation
from taku_live.joint_vision import Lens, frame
from taku_live.rotary import WEIGHTS
from taku_live.scene import FINGERS


def samples(a):
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    chain = Chain()
    bank = []
    for _ in range(4):
        q, p, r, err = chain.postures(16384)
        keep = (err < 0.003) & (p[:, 2] > 0.695) & (p[:, 2] < 0.727) & (r[:, 2, 2] > 0.992)
        bank.extend(q[keep].cpu().numpy())
    print(len(bank), "near-grasp postures")
    images, offsets, angles, scales = [], [], [], []
    with np.load(a.root / "starts.npz") as d:
        starts = d["q"]
    with Station(a.design) as b:
        for i in range(a.count):
            theta = rng.uniform(-1.68, 1.68)
            b.reset(a.seed + i, starts, start=np.rad2deg(theta))
            q = bank[rng.integers(len(bank))]
            p, r = b.arm.pose(q)
            axes = frame(r[:, 2] + rng.normal(0, 0.016, 3))
            position = p - axes[:, 2] * 0.025 + rng.normal(0, 0.0013, 3)
            mount = b.m.body("panel")
            mount.pos[:] = position
            set_rotation(mount.quat, axes)
            top = position + axes[:, 2] * 0.06
            cam = Lens(p + r @ b.palm.origin, r @ b.palm.rotation, b.palm.tangent)
            b.d.qpos[b.arm.q] = q
            gap = min(0.034, b.m.geom("drum").size[0] + rng.uniform(0, 0.012))
            b.d.joint(FINGERS[0]).qpos[0] = -gap
            b.d.joint(FINGERS[1]).qpos[0] = gap
            mj.mj_forward(b.m, b.d)
            images.append(b.image("palm"))
            direction = axes.T @ cam.rotation[:, 0]
            angles.append(theta - np.arctan2(direction[1], direction[0]))
            offsets.append(cam.project(top) * 2)
            scales.append(0.0385 / (cam.tangent * ((cam.origin - top) @ cam.rotation[:, 2])))
            if i % 500 == 0:
                print(i, flush=True)
    np.savez(
        a.root / ("wrist-" + a.design + ".npz"),
        rgb=images,
        offset=offsets,
        theta=angles,
        scale=scales,
    )


def fit(a):
    torch.manual_seed(a.seed)
    data = [np.load(a.root / f"wrist-{name}.npz") for name in ("graphite", "ceramic", "brass")]
    rgb, offset, theta, scale = [
        torch.from_numpy(np.concatenate([f[k] for f in data])).float().cuda()
        for k in ("rgb", "offset", "theta", "scale")
    ]
    x = rgb.mean(-1).unsqueeze(1) / 255
    net = Reader().cuda()
    with np.load(WEIGHTS) as original:
        net.load_state_dict(
            {k[7:]: torch.from_numpy(original[k]) for k in original if k.startswith("reader.")}
        )
    test, train = torch.randperm(len(x), device="cuda").split([len(x) // 10, len(x) - len(x) // 10])
    opt = torch.optim.AdamW(net.parameters(), lr=0.0015)
    decay = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs, eta_min=0.00004)
    labels = ((torch.stack([theta.cos(), theta.sin()], 1) @ net.rays.T) * 550).softmax(-1)

    def score(ids, aug=False):
        grid = net.grid[None] * scale[ids, None, None, None]
        image = x[ids]
        if aug:
            grid = grid * torch.empty_like(grid[:, :1, :1, :1]).uniform_(0.96, 1.04)
            grid = grid + torch.randn_like(grid[:, :1, :1]) * 0.007
            image = image + torch.randn_like(image) * 0.037
        signal = F.grid_sample(image, grid + offset[ids, None, None, :], align_corners=False)[:, 0]
        signal = signal - signal.mean(-1, keepdim=True)
        signal = signal / (signal.square().mean((1, 2), keepdim=True) + 0.0003).sqrt()
        return net.conv(torch.cat([signal, signal.abs()], 1))[:, 0]

    for epoch in range(a.epochs):
        for ids in train[torch.randperm(len(train), device="cuda")].split(256):
            loss = F.cross_entropy(score(ids, True), labels[ids])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        decay.step()
        if (epoch + 1) % 5 == 0 or epoch == 0:
            with torch.no_grad():
                pred = score(test).softmax(-1) @ net.rays
                err = torch.atan2(pred[:, 1], pred[:, 0]) - theta[test]
                err = torch.atan2(err.sin(), err.cos()).abs().rad2deg()
                print(
                    epoch + 1,
                    err.median().item(),
                    err.quantile(0.95).item(),
                    err.max().item(),
                    flush=True,
                )
            np.savez_compressed(
                a.root / "reader.npz",
                **{"reader." + k: v.cpu().numpy() for k, v in net.state_dict().items()},
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("design", choices=["graphite", "ceramic", "brass", "fit"])
    p.add_argument("--seed", type=int, default=413)
    p.add_argument("--count", type=int, default=4200)
    p.add_argument("--epochs", type=int, default=35)
    p.add_argument("--root", type=Path, default=Path("runs/joint"))
    args = p.parse_args()
    if args.design == "fit":
        fit(args)
    else:
        samples(args)
