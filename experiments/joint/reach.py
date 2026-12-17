"""Distill collision-clearing approach and escape demonstrations into the joint actor."""

import argparse
from pathlib import Path

import torch
from motor import device, model, save


def examples(n):
    # Offset to the grasp in the estimated face frame. Lengths in mm.
    d = torch.rand(n, 3, device="cuda") * 2 - 1
    d *= device([280, 280, 165])
    d[:, 2] = -d[:, 2].abs() + 6
    d[::2, :2] *= 0.10
    d[1::4, :2] *= 0.015
    d[2::4] = torch.randn_like(d[2::4]) * 2
    d[3::8] = torch.randn_like(d[3::8]) * 0.65
    d[7::8] = torch.randn_like(d[7::8]) * 10
    # Offline demonstrator, including off-path samples for recovery.
    lift = torch.rand(n, 1, device="cuda") < 0.19
    # Include completed exits in every batch for the release classifier.
    lift[::8] = True
    d[::8, :2] = torch.randn_like(d[::8, :2]) * 1.2
    d[::8, 2] = torch.randn_like(d[::8, 2]) * 7.0 - 47.0
    xy = d[:, :2]
    radius = xy.norm(dim=1, keepdim=True)
    clearance = 58 * (1 - torch.exp(-(radius / 12).square()))
    vertical = d[:, 2:3] + torch.where(lift, 50.0, clearance)
    lateral = xy * 0.36
    thrust = torch.cat([lateral, vertical * 0.24], dim=1)
    delta = thrust / (1 + (thrust.norm(dim=1, keepdim=True) / 7.5) ** 4).pow(0.25)
    ready = torch.where(lift, d[:, 2:3] < -43.0, ((d[:, 2:3].abs() < 0.85) & (radius < 0.45)))
    return torch.cat((torch.asinh(d / 3), lift.float()), 1), delta / 7.5, ready.float()


def train(args):
    torch.manual_seed(674)
    net = model(4, 96, 3, 4)
    opt = torch.optim.AdamW(net.parameters(), lr=0.003, fused=True)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps, eta_min=0.00004)
    for step in range(args.steps):
        x, y, ready = examples(2048)
        out = net(x)
        err = out[:, :3] - y
        motion = err.square().sum(-1) / (y.norm(dim=1) + 0.1)
        gate = torch.nn.functional.binary_cross_entropy_with_logits(out[:, 3:], ready)
        loss = motion.mean() + gate * 0.01
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        scheduler.step()
        if step % 2000 == 0 or step == args.steps - 1:
            print(
                step,
                (err.abs().mean() * 7.5).item(),
                gate.item(),
                net(device([[0, 0, 0, 0]])).tolist(),
            )
            save(net, device([0.0] * 4), device([1.0] * 4), args.out / "reach.npz")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=14000)
    p.add_argument("--out", type=Path, default=Path("runs/joint"))
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    train(args)
