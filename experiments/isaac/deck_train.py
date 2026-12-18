"""Fit an RGB-only detector plus a shared, learned image-to-reach mapping."""

import argparse
from pathlib import Path

import numpy as np
import torch
from deck_net import NAMES, Finder, polynomial


def data(root, device):
    xs, ys = [], []
    for file in sorted(root.glob("*.npz")):
        with np.load(file) as batch:
            xs.append(torch.from_numpy(batch["images"]).to(device))
            idx = [batch["keys"].tolist().index(k) for k in NAMES]
            ys.append(torch.from_numpy(batch["targets"][:, idx]).to(device))
    x = torch.cat(xs).permute(0, 3, 1, 2)
    return x, torch.cat(ys)


def calibrate(model, y):
    # Pool controls at similar elevations so the fitted regression has no
    # per-control address. An identical pixel on A and B maps to the same point.
    for dial in (False, True):
        idx = [
            j
            for j, k in enumerate(NAMES)
            if k.startswith(("filter", "jog", "pitch", "cross")) == dial
        ]
        v = y[:, idx].flatten(0, 1).double().cpu()
        m = torch.linalg.lstsq(polynomial(v[:, :2]), v[:, 2:5]).solution
        model.map[idx] = m.float().to(y.device)


def train(args):
    torch.manual_seed(args.seed)
    torch.backends.cudnn.allow_tf32 = True
    model = Finder().cuda().to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=0.002, fused=True)
    schedule = torch.optim.lr_scheduler.OneCycleLR(opt, 0.0025, args.steps, pct_start=0.08)
    x, y = data(args.data, "cuda")
    print("training images", len(x), flush=True)
    calibrate(model, y)
    centers = (
        torch.stack(torch.meshgrid(torch.arange(96), torch.arange(144), indexing="ij")[::-1], -1)
        .cuda()
        .float()
        .view(-1, 2)
        * 4
        + 2
    )
    target = (-(torch.cdist(y[:, :, :2], centers) ** 2) / (2 * 4.1**2)).softmax(-1)
    for i in range(1, args.steps + 1):
        ii = torch.randint(len(x), (args.batch,), device="cuda")
        im = x[ii].float()
        gain = torch.rand((len(ii), 3, 1, 1), device="cuda") * 0.48 + 0.76
        im = (im * gain + torch.randn_like(im) * 5).clamp_(0, 255)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            heat, yaw = model(im.contiguous(memory_format=torch.channels_last))
        loc = -(target[ii] * heat.flatten(2).log_softmax(-1)).sum(-1).mean()
        ang = (yaw - y[ii, 0, -1] * 10).square().mean()
        loss = loc + ang * 0.55
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
        opt.step()
        schedule.step()
        if i % 200 == 0 or i == args.steps:
            print(
                i,
                "loss",
                round(loc.item(), 4),
                "yaw deg",
                round(ang.sqrt().item() * 5.73, 3),
                flush=True,
            )
            tmp = args.out.with_suffix(".tmp")
            torch.save(model.state_dict(), tmp)
            tmp.replace(args.out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--steps", type=int, default=3600)
    p.add_argument("--batch", type=int, default=24)
    p.add_argument("--seed", type=int, default=798)
    train(p.parse_args())
