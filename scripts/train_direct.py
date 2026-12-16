"""On-policy asymmetric actor-critic fine-tuning of the direct motor policy."""

import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from taku_live.neural import HORIZON, LABELS, POWERS, SCHEMA, DirectNet, clock_features
from taku_live.scene import COLORS, TABLE
from taku_live.sensors import proprioception
from taku_live.servo import AXIS, SIZE, servo_view
from taku_live.sim import World

STD = np.array([0.002] * 7 + [0.0007, 0.08], np.float32)


class Actor(nn.Module):
    """Differentiable equivalent of DirectNet, unrolled over one complete skill."""

    def __init__(self, net):
        super().__init__()
        self.p = nn.ParameterDict({k: nn.Parameter(torch.tensor(v)) for k, v in net.params.items()})
        self.register_buffer("axis", torch.tensor(AXIS))
        self.register_buffer("powers", torch.tensor(POWERS))
        self.register_buffer(
            "clock", torch.tensor(clock_features(np.arange(HORIZON)), dtype=torch.float32)
        )

    def forward(self, images, sensors, target):
        p = self.p
        i = LABELS.index(target)
        s = int(i >= 3)
        n = len(images)
        ones = sensors.new_ones(n)
        x = images.permute(0, 3, 1, 2).float() / 255
        w = p["conv"].reshape(3, 3, 3, 16).permute(3, 2, 0, 1)
        x = F.leaky_relu(F.conv2d(x, w, p["bias"], padding=1), 0.1)
        logits = F.conv2d(x, p["head"].T[:, :, None, None], p["offset"])
        heat = logits.softmax(1)[:, :5].square()
        if s:
            cells = F.avg_pool2d(heat[:, :3].sum(1, keepdim=True), 16).flatten(1)
            z = torch.cat([cells, ones[:, None]], dim=1) @ p["readout"][i - 3]
            code = torch.stack([z[:, 0].tanh(), ones * (1 if i == 3 else -1)], 1)
        else:
            selected = heat[:, i]
            mass = selected.sum((1, 2)).clamp_min(1)
            u = (selected.sum(1) @ self.axis) / mass
            v = (selected.sum(2) @ self.axis) / mass
            xy = torch.stack([u, v, u * v, v * v, ones], 1) @ p["action"][0]
            code = (xy - xy.new_tensor([0.18, -0.19])) / xy.new_tensor([0.04, 0.12])
        code = code.clamp(-1.4, 1.4)
        t = torch.arange(n, device=x.device) / 100
        gate = torch.sigmoid(torch.cat([ones[:, None], t[:, None], sensors], 1) @ p["memory"][s])
        memory = [code[0]]
        for j in range(1, n):
            memory.append(memory[-1] + gate[j] * (code[j] - memory[-1]))
        state = torch.stack(memory)
        # Integer powers have finite derivatives at zero, including the constant term.
        xp = torch.stack([ones, *[state[:, 0] ** k for k in range(1, 5)]], 1)
        yp = torch.stack([ones, *[state[:, 1] ** k for k in range(1, 5)]], 1)
        basis = xp[:, self.powers[:, 0]] * yp[:, self.powers[:, 1]]
        nominal = torch.einsum("ti,tj,ijh->th", self.clock[:n], basis, p["motor"][s])
        fb = torch.cat([nominal[:, :7] - sensors[:, :7], sensors[:, 7:], ones[:, None]], 1)
        return nominal + fb @ p["feedback"][s]

    def export(self, net):
        net.params = {k: x.detach().cpu().numpy().copy() for k, x in self.p.items()}


def privileged(w, block, slot, place, t):
    """Critic observation and shaped potential. Neither is supplied to the actor."""
    obj = w.pos(block)
    held = w.held == block
    delta = obj[:2] - slot
    offset = w.tip - obj
    lift = np.clip((obj[2] - TABLE - 0.021) / 0.073, 0, 1)
    if place:
        potential = -4 * np.linalg.norm(delta) + 0.4 * (not held)
    else:
        potential = -3 * np.linalg.norm(offset) + 0.5 * held + 0.7 * lift
    state = np.r_[offset, delta, lift, float(held), w.contacts(block) / 2, t / 100, float(place)]
    return state, potential


def episode(w, renderer, net, block, dest, rng, disturb):
    place = dest is not None
    target = dest if place else block
    slot = w.free_slot(dest) if place else np.zeros(2)
    memory = None
    frames = []
    end = False
    for tick in range(HORIZON):
        if tick == 10 and disturb and not place:
            w.d.joint(block).qvel[1] = float(rng.choice([-0.55, 0.55]))
        rgb = servo_view(renderer, w.d)
        sensors = proprioception(w)
        mean, memory, _, _, _ = net.forward(rgb, sensors, target, tick, memory)
        sample = mean + rng.normal(size=9) * STD
        critic, before = privileged(w, block, slot, place, tick)
        end = sample[8] > 0.5
        if not end and tick + 1 < HORIZON:
            w.desired = np.clip(sample[:8], *w.c.limits.T)
            for _ in range(4):
                w.step()
        _, after = privileged(w, block, slot, place, tick + 1)
        reward = after - before - 0.003
        frames.append([rgb, sensors, mean, sample, critic, reward])
        if end:
            break
    w.hold()
    for _ in range(12):
        w.step()
    if place:
        success = w.location(block) == dest and w.held is None
    else:
        success = w.held == block and w.pos(block)[2] > TABLE + 0.065
    success = bool(success and end)
    frames[-1][-1] += 3.0 if success else -3.0
    return target, frames, success


def improve(actor, critic, policy_opt, value_opt, episodes, device):
    """Monte Carlo policy gradient with a fitted value baseline and Gaussian exploration."""

    def tensor(a):
        return torch.as_tensor(np.asarray(a), device=device, dtype=torch.float32)

    td = []
    obs = []
    for _, trajectory, _ in episodes:
        ret = 0.0
        returns = []
        for *_, reward in reversed(trajectory):
            ret = reward + 0.985 * ret
            returns.append(ret)
        td.extend(reversed(returns))
        obs.extend(row[4] for row in trajectory)
    returns = tensor(td)
    states = tensor(obs)
    with torch.no_grad():
        advantage = returns - critic(states).flatten()
        advantage = (advantage - advantage.mean()) / advantage.std().clamp_min(0.05)
    for _ in range(40):
        error = F.mse_loss(critic(states).flatten(), returns)
        value_opt.zero_grad(set_to_none=True)
        error.backward()
        value_opt.step()
    policy_opt.zero_grad(set_to_none=True)
    start = 0
    max_diff = 0.0
    for target, trajectory, _ in episodes:
        images, sensors, old, sampled, _, _ = zip(*trajectory)
        mu = actor(torch.as_tensor(np.stack(images), device=device), tensor(sensors), target)
        diff = float((mu.detach() - tensor(old)).abs().max().item())
        max_diff = max(max_diff, diff)
        if diff > 0.0002:
            raise ValueError(f"Training and inference actions differ by {diff}")
        # This is one on-policy update. Samples and advantages are detached.
        logp = -0.5 * ((tensor(sampled) - mu) / tensor(STD)).square().sum(1)
        loss = -(advantage[start : start + len(mu)] * logp).sum() / len(returns)
        loss.backward()
        start += len(mu)
    grads = {k: float(v.grad.norm().item()) for k, v in actor.p.items() if v.grad is not None}
    torch.nn.utils.clip_grad_norm_(actor.parameters(), 10.0, error_if_nonfinite=True)
    policy_opt.step()
    return {
        "value_mse": float(error.item()),
        "mean_return": float(returns.mean().item()),
        "max_export_error": max_diff,
        "gradient_norms": grads,
    }


def train(args):
    if args.updates < 1 or args.scenes < 1 or args.seed < 0:
        raise ValueError("Choose positive training counts and a nonnegative seed")
    net = DirectNet(args.prior)
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(4)
    torch.backends.cudnn.allow_tf32 = False
    device = "cuda" if torch.cuda.is_available() else "cpu"
    actor = Actor(net).to(device)
    critic = nn.Sequential(
        nn.Linear(10, 48), nn.Tanh(), nn.Linear(48, 32), nn.Tanh(), nn.Linear(32, 1)
    ).to(device)
    rates = {
        "memory": 0.005,
        "readout": 0.002,
        "motor": 0.000012,
        "feedback": 0.000018,
        "action": 0.000025,
    }
    policy_opt = torch.optim.Adam(
        [{"params": [p], "lr": rates.get(k, 0.0003)} for k, p in actor.p.items()]
    )
    value_opt = torch.optim.Adam(critic.parameters(), lr=0.004)
    print("Device", device, "MuJoCo", mj.mj_versionString(), flush=True)
    w = World()
    history = []
    args.out.mkdir(exist_ok=True, parents=True)
    with mj.Renderer(w.m, height=SIZE, width=SIZE) as renderer:
        for update in range(args.updates):
            batch = []
            seeds = rng.integers(0, 10000, args.scenes).tolist()
            for j, seed in enumerate(seeds):
                w.reset(seed)
                dest = ("left", "right")[(update + j) % 2]
                for k, block in enumerate(rng.permutation(list(COLORS))[:2]):
                    batch.append(
                        episode(w, renderer, net, str(block), None, rng, (update + k + j) % 2 == 0)
                    )
                    if not batch[-1][2]:
                        break
                    batch.append(episode(w, renderer, net, str(block), dest, rng, False))
                    if not batch[-1][2]:
                        break
            metrics = improve(actor, critic, policy_opt, value_opt, batch, device)
            actor.export(net)
            row = {
                "update": update + 1,
                "seeds": seeds,
                "episodes": len(batch),
                "successful": sum(e[2] for e in batch),
                "frames": sum(len(e[1]) for e in batch),
                **metrics,
            }
            history.append(row)
            print(
                update + 1,
                row["successful"],
                "/",
                len(batch),
                "skills",
                row["frames"],
                "frames",
                "conv grad",
                round(metrics["gradient_norms"]["conv"], 4),
                "motor grad",
                round(metrics["gradient_norms"]["motor"], 4),
                flush=True,
            )
            np.savez_compressed(args.out / "direct.npz", schema=SCHEMA, labels=LABELS, **net.params)
            report = {
                "algorithm": "on-policy Monte Carlo actor-critic",
                "engine": mj.mj_versionString(),
                "seed": args.seed,
                "updates": history,
            }
            (args.out / "training.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--prior", type=Path, default=Path("runs/direct-prior.npz"))
    parser.add_argument("--out", type=Path, default=Path("runs/direct"))
    parser.add_argument("--seed", type=int, default=141)
    parser.add_argument("--scenes", type=int, default=2)
    parser.add_argument("--updates", type=int, default=8)
    train(parser.parse_args())
