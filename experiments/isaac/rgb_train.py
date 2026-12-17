"""Train on Isaac RGB. Shards are added atomically while the renderer is running."""

import argparse
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from rgb_net import Encoder


def data(root, kind, fine=None, limit=None):
    frames, labels, tasks = [], [], []
    files = sorted(root.glob("*.npz"))
    if fine and kind != "survey":
        files += sorted(
            p
            for p in fine.glob("studio-*.npz" if limit else "*.npz")
            if not p.name.endswith(".tmp.npz")
        )[:limit]
    for path in files:
        if path.name.endswith(".tmp.npz"):
            continue
        with np.load(path) as d:
            t = d["task"]
            y = d["y"]
            mask = t < 0 if kind == "survey" else t >= 0
            if kind == "turn":
                mask = (t == 2) & (y[:, 11] < 0.018) & (np.linalg.norm(y[:, :2], axis=1) < 0.009)
            if kind == "rail":
                mask = (t == 1) & (y[:, 11] > 0.013)
                # The second label is the wrist-relative rail midpoint.
                center = y[:, 1] - y[:, 4] * np.sqrt(1 - y[:, 7] ** 2)
                y = np.stack((y[:, 4], center, y[:, 7]), axis=-1)
            if kind == "hand":
                y = y[:, [0, 1, 2, 3, 4, 7, 8, 9]]
            elif kind == "turn":
                y = y[:, 5:7]
            frames.append(d["rgb"][mask])
            labels.append(y[mask])
            tasks.append(t[mask])
    x, y, t = (torch.from_numpy(np.concatenate(v)).cuda() for v in [frames, labels, tasks])
    return x, y.float(), t.long()


def augment(x, y, t, kind):
    n = x.shape[0]

    def u(*shape):
        return torch.rand(n, *shape, device="cuda")

    x = x.permute(0, 3, 1, 2).float()
    x = x * (0.68 + 0.64 * u(1, 1, 1)) * (0.76 + 0.48 * u(3, 1, 1))
    x += 28 * (u(3, 1, 1) - 0.5) + torch.randn_like(x) * (u(1, 1, 1) * 7)
    x = x * (1 - u(1, 1, 1) * 0.45) + x.mean(1, keepdim=True) * 0.16
    x = x.clamp(0, 255)
    if kind == "turn":
        # Uniform rotations about the optical axis, including angle wraparound.
        a = u().mul(6.283)
        c, s = a.cos(), a.sin()
        rot = torch.stack([c, -s, s, c], 1).reshape(n, 2, 2)
        y = (rot @ y[..., None]).squeeze(-1)
        theta = torch.cat((rot * (0.88 + 0.24 * u(1, 1)), 0.05 * (u(2, 1) - 0.5)), 2)
        x = F.grid_sample(
            x,
            F.affine_grid(theta, x.shape, align_corners=False),
            align_corners=False,
            padding_mode="border",
        )
    elif kind == "rail":
        flip = u() > 0.5
        x = torch.where(flip[:, None, None, None], x.flip(3), x)
        y[:, 2] *= 1.0 - 2.0 * flip
    elif kind == "hand":
        # Horizontal reflection preserves vertical rail travel.
        flip = u() > 0.5
        x = torch.where(flip[:, None, None, None], x.flip(3), x)
        y[:, [0, 5, 6]] *= 1.0 - 2.0 * flip[:, None]
    return x.contiguous(memory_format=torch.channels_last), y


def select(z, t, kind):
    if kind != "hand":
        return z
    return z.view(-1, 4, 8)[torch.arange(len(t), device=t.device), t]


def train(args):
    torch.manual_seed(args.seed)
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    kind = args.kind
    model = Encoder(kind).cuda().to(memory_format=torch.channels_last)
    if args.pretrain:
        model.load_state_dict(torch.load(args.pretrain, weights_only=True, map_location="cuda"))
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.002, fused=True)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        opt, args.lr, args.steps, pct_start=0.09, div_factor=8.0
    )
    root = args.out
    root.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    last = 0
    for i in range(args.steps):
        if i % 800 == 0:
            limit = None
            if args.rail_schedule:
                # Replay the order in which the 200-image refresh shards arrived.
                limit = 5 + int(i >= 800) + int(i >= 6400)
            count = sum(1 for p in args.data.glob("*.npz") if not p.name.endswith(".tmp.npz"))
            if args.fine:
                count += len(
                    [p for p in args.fine.glob("*.npz") if not p.name.endswith(".tmp.npz")][:limit]
                )
            if not count:
                raise ValueError("No training shards")
            if count != last:
                x, y, t = data(args.data, kind, args.fine, limit)
                last = count
                ids = torch.arange(len(t), device="cuda")
                val = ids[ids % 19 == 0]
                bank = ids[ids % 19 != 0]
                print("data", kind, len(x), len(val), flush=True)
                if i == 0 and not args.pretrain and kind != "turn":
                    yy = y[bank]
                    if kind in ("survey", "rail"):
                        model.mean.copy_(yy.mean(0))
                        model.scale.copy_(yy.std(0).clamp_min(0.005))
                    else:
                        model.mean.copy_(
                            torch.tensor(
                                [0.0, 0.0, -0.022, 0.020, 0.0, 0.0, 0.0, 0.0], device="cuda"
                            ).repeat(4)
                        )
                        model.scale.copy_(
                            torch.tensor(
                                [0.01, 0.01, 0.025, 0.004, 0.02, 0.09, 0.045, 0.045], device="cuda"
                            ).repeat(4)
                        )
        model.train()
        idx = bank[torch.randint(len(bank), (args.batch,), device="cuda")]
        tags = t[idx]
        img, label = augment(x[idx], y[idx], tags, kind)
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            z = model(img)
        error = (select(z.float() * model.scale + model.mean, tags, kind) - label) / select(
            model.scale.expand(len(tags), -1), tags, kind
        )
        cost = F.smooth_l1_loss(error, torch.zeros_like(error), beta=0.25, reduction="none")
        if kind == "hand":
            cost[:, 0:2] *= 2.0
            cost[:, 2] *= 1.5
            cost[:, 4] *= (tags == 1) * 3.0
            cost[:, 5:] *= 0.27
            cost[tags == 2, 5] = 0
        if kind == "rail":
            cost[:, 1] *= 3.0
        loss = cost.mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
        opt.step()
        scheduler.step()
        if i in (0, 99) or (i + 1) % 400 == 0 or i + 1 == args.steps:
            model.eval()
            with torch.no_grad():
                ids = val[:512]
                pred = torch.cat([model.predict(x[j].permute(0, 3, 1, 2)) for j in ids.split(64)])
                pred = select(pred, t[ids], kind)
                delta = pred - y[ids]
                if kind == "turn":
                    deg = torch.rad2deg(
                        torch.atan2(pred[:, 1], pred[:, 0]) - torch.atan2(y[ids, 1], y[ids, 0])
                    )
                    metric = (
                        ((deg + 180) % 360 - 180)
                        .abs()
                        .quantile(torch.tensor([0.5, 0.9], device="cuda"))
                    )
                elif kind == "rail":
                    metric = delta.abs().mean(0) * 1000
                elif kind == "survey":
                    metric = (delta.abs().mean(0) * 1000).view(4, 3)
                else:
                    metric = delta.abs().mean(0)[:5] * 1000
                    metric[4] = delta[t[ids] == 1, 4].abs().mean() * 1000
                print(
                    "FIT",
                    kind,
                    i + 1,
                    round(time.monotonic() - started, 1),
                    round(loss.item(), 4),
                    metric.flatten().cpu().numpy().round(2),
                    flush=True,
                )
                name = "axis" if args.axis else kind
                tmp = root / (name + ".tmp")
                torch.save(model.state_dict(), tmp)
                tmp.replace(root / (name + ".pt"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("kind", choices=["survey", "hand", "turn", "rail"])
    parser.add_argument("--fine", type=Path)
    parser.add_argument("--data", type=Path, default=Path("runs/rgb/data"))
    parser.add_argument("--out", type=Path, default=Path("runs/rgb/weights"))
    parser.add_argument("--steps", type=int, default=7200)
    parser.add_argument("--batch", type=int, default=96)
    parser.add_argument("--seed", type=int, default=845)
    parser.add_argument("--lr", type=float, default=0.002)
    parser.add_argument("--pretrain", type=Path)
    parser.add_argument(
        "--rail-schedule", action="store_true", help="Replay the film rail training schedule"
    )
    parser.add_argument("--axis", action="store_true", help="Save the second rail model as axis.pt")
    args = parser.parse_args()
    if args.axis and args.kind != "rail":
        parser.error("Only a rail model can be the second rail reader")
    train(args)
