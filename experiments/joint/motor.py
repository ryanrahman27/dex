"""Learn the joint head using a forward-motion loss on perturbed Taku postures."""

import argparse
from pathlib import Path

import mujoco as mj
import numpy as np
import torch
from torch import nn

from taku_live.arm_kinematics import VerticalArm
from taku_live.arm_scene import build
from taku_live.scene import ARM


def device(x):
    return torch.as_tensor(x, device="cuda", dtype=torch.float32)


def save(net, center, scale, path):
    layers = [m for m in net if isinstance(m, nn.Linear)]
    params = {"n": len(layers), "center": center.cpu().numpy(), "scale": scale.cpu().numpy()}
    for i, layer in enumerate(layers):
        params["w" + str(i)] = layer.weight.detach().cpu().numpy()
        params["b" + str(i)] = layer.bias.detach().cpu().numpy()
    np.savez_compressed(path, **params)


def model(dim, size, depth, out):
    modules = []
    for _ in range(depth):
        modules.extend([nn.Linear(dim, size), nn.SiLU()])
        dim = size
    return nn.Sequential(*modules, nn.Linear(dim, out)).cuda()


class Chain:
    def __init__(self):
        m = build("graphite")
        d = mj.MjData(m)
        mj.mj_forward(m, d)
        arm = VerticalArm(m)
        joints = [m.joint(k) for k in ARM]
        bodies = [m.body(j.bodyid[0]) for j in joints]
        self.axes = device(np.stack([j.axis for j in joints]))
        self.identity = torch.eye(3, device="cuda")
        self.skew = torch.linalg.cross(
            self.axes[:, None, :], self.identity[None], dim=-1
        ).transpose(1, 2)
        self.outer = self.skew @ self.skew
        self.origin = device(d.xpos[bodies[0].parentid[0]])
        self.base = device(d.xmat[bodies[0].parentid[0]].reshape(3, 3))
        self.limits = device(arm.limits[:7])
        self.offsets = device(np.stack([b.pos for b in bodies] + [arm.point]))
        self.seed = device(arm.seed)
        q = arm.seed.copy()
        p, r, _ = self.evaluate(device(q[None]))
        pos, rot = arm.pose(q)
        np.testing.assert_allclose(p[0].cpu(), pos, atol=1e-6)
        np.testing.assert_allclose(r[0].cpu(), rot, atol=1e-6)

    def evaluate(self, q):
        matrices = (
            self.identity
            + self.skew * torch.sin(q)[..., None, None]
            + self.outer * (1 - torch.cos(q))[..., None, None]
        )
        rot = self.base.expand(len(q), -1, -1)
        pos = self.origin.expand(len(q), -1)
        axes, origins = [], []
        for i in range(7):
            pos = pos + rot @ self.offsets[i]
            origins.append(pos)
            axes.append(rot @ self.axes[i])
            rot = rot @ matrices[:, i]
        tip = pos + rot @ self.offsets[-1]
        angular = torch.stack(axes, dim=1)
        linear = torch.linalg.cross(angular, tip[:, None] - torch.stack(origins, dim=1))
        return tip, rot, torch.cat([linear * 5, angular], dim=2).transpose(1, 2)

    def postures(self, n):
        # Offline state sampler only. No joint targets are supplied to the loss.
        goal = device([0.26, -0.203, 0.739]) + (torch.rand(n, 3, device="cuda") * 2 - 1) * device(
            [0.115, 0.156, 0.073]
        )
        rv = (torch.rand(n, 3, device="cuda") * 2 - 1) * device([0.19, 0.19, 1.31])
        cross = torch.linalg.cross(rv[:, None, :], self.identity[None], dim=-1).transpose(1, 2)
        target = torch.matrix_exp(cross)
        q = self.seed + torch.randn(n, 7, device="cuda") * 0.24
        low, high = self.limits.T
        for _ in range(17):
            p, r, j = self.evaluate(q)
            dr = target @ r.transpose(1, 2)
            err = (dr - dr.transpose(1, 2))[:, [2, 0, 1], [1, 2, 0]] * 0.5
            task = torch.cat([(goal - p) * 5, err], dim=-1)
            room = torch.minimum(q - low, high - q).clip(min=0)
            weight = 1 - torch.exp(-10 * room - 0.02)
            mass = j * weight[:, None]
            sol = torch.linalg.solve_ex(
                mass @ j.transpose(1, 2) + torch.eye(6, device="cuda") * 0.003, task[:, :, None]
            ).result
            q = (q + (mass.transpose(1, 2) @ sol).squeeze(2).clip(-0.23, 0.23)).clamp(
                low + 0.002, high - 0.002
            )
        return q, p, r, task.norm(dim=1)


def train(args):
    torch.manual_seed(433)
    chain = Chain()
    chunks = [chain.postures(16384) for _ in range(12)]
    q, p, r, err = [torch.cat(x) for x in zip(*chunks, strict=True)]
    lo, hi = chain.limits.T
    room = torch.minimum(q - lo, hi - q).amin(1)
    good = (
        (err < 0.002)
        & (p[:, 2] > 0.762)
        & (p[:, 2] < 0.805)
        & (r[:, 2, 2] > 0.996)
        & (r[:, 0, 0] > 0.89)
        & (room > 0.035)
    )
    print("sampler", len(q), good.sum().item(), err.median().item())
    np.savez_compressed(args.out / "starts.npz", q=q[good][:2048].cpu().numpy())
    q = q[err < 0.08].repeat(3, 1)
    q = (q + torch.randn_like(q) * torch.rand_like(q[:, :1]) * 0.13).clamp(lo, hi)
    j = torch.cat([chain.evaluate(x)[2] for x in q.split(32768)])
    center = q.mean(0)
    scale = 1 / q.std(0)
    features = (q - center) * scale
    # Smoothly discourage recruiting a joint close to either stop.
    room = torch.minimum(q - lo, hi - q)
    cost = 0.001 + 0.28 * torch.exp(-38 * room)
    eye = torch.eye(6, device="cuda")
    torch.set_float32_matmul_precision("high")
    net = model(7, 192, 4, 42)
    opt = torch.optim.AdamW(net.parameters(), lr=0.002, fused=True)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps, eta_min=0.00006)
    for step in range(args.steps):
        i = torch.randint(len(q), (2048,), device="cuda")
        pred = net(features[i]).view(-1, 7, 6)
        error = j[i] @ pred - eye
        loss = error.square().sum((1, 2)) + (cost[i, :, None] * pred.square()).sum((1, 2))
        opt.zero_grad(set_to_none=True)
        loss.mean().backward()
        opt.step()
        sched.step()
        if step % 1000 == 0 or step + 1 == args.steps:
            print(
                step,
                loss.mean().item(),
                error.detach().abs().mean().item(),
                error.detach().abs().quantile(0.99).item(),
            )
            save(net, center, scale, args.out / "motor.npz")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("runs/joint"))
    parser.add_argument("--steps", type=int, default=24000)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    train(args)
