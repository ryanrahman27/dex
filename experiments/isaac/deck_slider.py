"""Fit on cap-relative RGB crops, including detector error."""

import argparse
from pathlib import Path

import torch
from deck_net import NAMES, RAILS, Slider
from deck_train import data


def train(args):
    torch.manual_seed(294)
    model = Slider().cuda().to(memory_format=torch.channels_last)
    if args.pretrain:
        model.load_state_dict(torch.load(args.pretrain, weights_only=True, map_location="cuda"))
        model.augment = True
    lr = 0.00065 if args.pretrain else 0.002
    opt = torch.optim.AdamW(model.parameters(), lr=lr, fused=True)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, args.steps, pct_start=0.10)
    x, y = data(args.data, "cuda")
    y = y[:, [NAMES.index(k) for k in RAILS]]
    print("training", len(x), flush=True)
    for i in range(1, args.steps + 1):
        ix = torch.randint(len(x), (32,), device="cuda")
        t = y[ix]
        uv = t[:, :, :2] + torch.randn_like(t[:, :, :2]) * 1.35
        with torch.autocast("cuda", dtype=torch.bfloat16):
            value = model(x[ix], uv)
        err = value.float() - t[:, :, 5] / 0.033
        loss = (
            torch.nn.functional.smooth_l1_loss(err, torch.zeros_like(err), beta=0.03)
            if args.pretrain
            else err.square().mean()
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if i % 400 == 0 or i == args.steps:
            print(i, round(err.abs().mean().item() * 33, 3), flush=True)
            torch.save(model.state_dict(), args.out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--pretrain", type=Path)
    p.add_argument("--steps", type=int, default=3200)
    train(p.parse_args())
