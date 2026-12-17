"""Fit one contact policy through short differentiable rollouts, without object IDs."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def batch(n):
    # Lengths are mm. Randomized first-order driver, lag and contact saturation.
    def rand():
        return torch.rand(n, 1, device="cuda")

    goal = (rand() * 2 - 1) * 78
    goal[::2] *= 0.16
    goal[1::4] *= 0.025
    goal[2::8] = 0
    width = rand() * 16 + 10
    squeeze = rand() * 9 + 4
    jaw = width + rand() * (34 - width)
    limit = torch.where(rand() < 0.3, 0.0, width)
    release = rand() < 0.29
    setpoint = torch.where(release, 34.0, (limit - squeeze).clamp(-3, 30))
    jaw[::3] = limit[::3]
    jaw[1::5] = 34
    requested = torch.maximum(setpoint, limit)
    gain = 0.35 + rand() * 0.28
    drive = 0.78 + rand() * 0.24
    return goal, limit, jaw, setpoint, requested, gain, drive


def train(out, steps):
    torch.manual_seed(731)
    net = nn.Sequential(
        nn.Linear(6, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 3)
    ).cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=0.003, fused=True)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.00005)
    for i in range(steps):
        goal, limit, gap, command, expect, lag, gain = batch(1024)
        loss = 0.0
        for tick in range(6):
            data = torch.cat(
                [
                    goal / 40,
                    torch.tanh(goal / 3),
                    gap / 34,
                    command / 34,
                    expect / 34,
                    torch.tanh((gap - expect) / 2),
                ],
                dim=1,
            )
            pred = net(data)
            speed = pred[:, :1].tanh() * 3.0
            jaw = pred[:, 1:2] * 20
            ready = (goal.abs() < 0.55) & ((gap - expect).abs() < 0.95)
            cls = F.binary_cross_entropy_with_logits(pred[:, 2:], ready.float())
            # Fit grip effort to the requested load, including open release.
            effort = ((jaw - command) / 5).square().mean()
            gap = torch.maximum(gap + (jaw - gap) * lag, limit)
            goal = goal - speed * gain
            distance = F.smooth_l1_loss(goal, torch.zeros_like(goal), beta=0.6)
            loss = (
                loss
                + distance
                + 0.035 * speed.square().mean()
                + 0.25 * effort
                + 0.05 * cls
                + 0.006 * (gap - expect).square().mean()
            )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if i % 500 == 0 or i + 1 == steps:
            print(
                i, round(loss.item(), 3), round(effort.item(), 5), round(cls.item(), 4), flush=True
            )
            tensors = {"n": 3, "center": np.zeros(6), "scale": np.ones(6)}
            for k, layer in enumerate(net[::2]):
                tensors["w" + str(k)] = layer.weight.detach().cpu().numpy()
                tensors["b" + str(k)] = layer.bias.detach().cpu().numpy()
            out.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(out, **tensors)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=8500)
    parser.add_argument("--out", type=Path, default=Path("runs/console/contact.npz"))
    args = parser.parse_args()
    train(args.out, args.steps)
