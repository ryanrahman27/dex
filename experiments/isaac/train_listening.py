"""Train three small policies on the GPU. No commercial recordings or simulator labels as inputs."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

D = "cuda"


def uniform(shape, low=0.0, high=1.0):
    return torch.empty(shape, device=D).uniform_(low, high)


def save(net, dest):
    np.savez(dest, **{f"w{i}": p.detach().cpu().numpy() for i, p in enumerate(net.parameters())})


def rollout(weights, replicas=10, test=False):
    # Measured wrist dynamics are close to a velocity integrator. Randomize lag,
    # gain and feedback. Optimize a whole stroke, without a reference trajectory.
    k = weights.shape[0]
    w = weights[:, :48].view(k, 6, 8)
    v = weights[:, 48:56].view(k, 8, 1)
    bias = weights[:, 56:57]
    shape = (k, replicas)
    resistance = uniform(shape, -1, 1)
    gain = uniform(shape, 0.92, 1.07) - 0.025 * resistance
    lag = uniform(shape, 0.005, 0.14) + 0.02 * resistance
    if test:
        gain = uniform(shape, 0.87, 1.10)
    yaw = uniform(shape, -0.035, 0.035)
    velocity = torch.zeros_like(yaw)
    path = velocity
    past = []
    for t in range(32):
        state = torch.stack(
            [
                yaw + uniform(shape, -0.002, 0.002),
                velocity * 10,
                path * 0.5,
                torch.full_like(yaw, t / 16 - 1),
                resistance * 0.1,
                torch.ones_like(yaw),
            ],
            -1,
        )
        cmd = (state.bmm(w).tanh().bmm(v).squeeze(-1) + bias).tanh() * 0.091
        velocity = lag * velocity + (1 - lag) * cmd * gain
        yaw = yaw + velocity
        path = path + velocity.abs()
        past.append(yaw)
    pos = torch.stack(past, 2)
    down = -pos.amin(2)
    up = pos.amax(2)
    # Reward bidirectional travel, negative sweep first, no chatter, release at neutral.
    order = pos.argmin(2) < pos.argmax(2)
    score = -3.5 * ((down - 0.56).abs() + (up - 0.56).abs()) - 7 * yaw.abs() - 2 * velocity.abs()
    score = score + order.float() * 1.5 - 1.2 * (path - 2 * (down + up)).abs()
    score = score - 4 * ((down < 0.40) | (up < 0.40) | (pos.abs().amax(2) > 0.77)).float()
    if test:
        ok = order & (yaw.abs() < 0.14) & (down > 0.36) & (up > 0.36) & (pos.abs().amax(2) < 0.78)
        return {
            "rollouts": replicas,
            "successes": int(ok.sum()),
            "end_abs_degrees": float(yaw.abs().mean() * 57.29578),
            "min_degrees": float(-down.mean() * 57.29578),
            "max_degrees": float(up.mean() * 57.29578),
        }
    return score.mean(1) + 0.18 * score.amin(1)


@torch.no_grad()
def scratch(out):
    # Cross-entropy policy search. Only the episode reward selects networks.
    mu = torch.zeros(57, device=D)
    sig = torch.ones_like(mu) * 1.15
    best = -1.0e6
    for it in range(130):
        candidates = mu + sig * torch.randn(2048, 57, device=D)
        scores = rollout(candidates)
        elite = candidates[scores.topk(48).indices]
        mu = mu.lerp(elite.mean(0), 0.72)
        sig = sig.lerp(elite.std(0), 0.65).clamp(min=0.012)
        finalists = torch.cat([elite[:4], mu[None]])
        result = rollout(finalists, 256)
        i = int(result.argmax())
        if float(result[i]) > best:
            best = float(result[i])
            policy = finalists[i].clone()
        if it % 20 == 0:
            print("scratch", it, best, flush=True)
    np.savez(out / "scratch.npz", actor=policy.cpu().numpy())
    return rollout(policy[None], 4096, True)


def follow(out):
    # Policy gradient through a stochastic pitch-bend model, quarter-second decisions.
    net = nn.Sequential(nn.Linear(2, 16), nn.Tanh(), nn.Linear(16, 1), nn.Tanh()).to(D)
    opt = torch.optim.Adam(net.parameters(), lr=0.006)
    for i in range(760):
        n = (1024,)
        speed = uniform(n, -0.10, 0.10)
        phase = uniform(n, -0.5, 0.5)
        beats = uniform(n, 1.6, 2.5)
        prev = torch.zeros_like(speed)
        loss = 0.0
        for t in range(14):
            features = torch.stack(
                [10 * speed + uniform(n, -0.004, 0.004), 2 * phase + uniform(n, -0.009, 0.009)], 1
            )
            delta = net(features).squeeze(1) * 0.12
            phase = phase + (speed + delta) * beats * 0.25
            loss = loss + (
                (
                    phase * phase * 8
                    + (speed + delta).square() * (1 if t < 8 else 12)
                    + 0.11 * (prev - delta).square()
                ).mean()
            )
            prev = delta
        opt.zero_grad()
        loss.backward()
        opt.step()
    save(net, out / "bend.npz")
    return {"episodes": 760 * 1024, "final_cost": float(loss.detach())}


def percussion(n):
    # 200 Hz band onset features. Simulate kick, snare, subdivisions, ghost
    # hits, dropouts, frequency response and varying rhythmic density.
    t = torch.arange(384, device=D)[None, :]
    period = uniform((n, 1), 82, 139)
    phase = (t + uniform((n, 1)) * period) / period
    label = torch.exp(-0.5 * ((phase - phase.round()) * period / 2.7).square())
    audio = uniform((n, 384, 8), 0, 0.09)
    for div, base, prob in [
        (1, [1.0, 1.0, 0.80, 0.54, 0.42, 0.36, 0.31, 0.22], 0.83),
        (2, [0.04, 0.10, 0.27, 0.39, 0.69, 0.86, 0.78, 0.65], 0.49),
        (4, [0.01, 0.02, 0.06, 0.20, 0.38, 0.58, 0.72, 0.94], 0.63),
        (4, [0.52, 0.59, 0.52, 0.38, 0.26, 0.13, 0.12, 0.15], 0.13),
    ]:
        slot = (phase * div).round()
        idx = slot.long().clamp(0, 29)

        def hit(lo, hi, idx=idx):
            return uniform((n, 30), lo, hi).gather(1, idx)

        dt = (phase - slot / div) * period - hit(-1.5, 1.5)
        pulse = (
            torch.exp(-0.5 * (dt / hit(1.3, 3.4)).square()) * hit(0.36, 1.1) * (hit(0, 1) < prob)
        )
        audio = audio + pulse.unsqueeze(2) * torch.tensor(base, device=D)[None, None, :] * uniform(
            (n, 1, 8), 0.45, 1.3
        )
    x = audio / (audio.amax(1, keepdim=True) + 0.001)
    return x.transpose(1, 2), label


def ears(out):
    net = nn.Sequential(
        nn.Conv1d(8, 16, 7, padding=3), nn.ReLU(), nn.Conv1d(16, 1, 7, padding=3)
    ).to(D)
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    for i in range(1500):
        x, y = percussion(128)
        loss = nn.functional.binary_cross_entropy_with_logits(
            net(x).squeeze(1), y, pos_weight=x.new_tensor(3.0)
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    save(net, out / "ears.npz")
    return {"windows": 1500 * 128, "final_bce": float(loss.detach())}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("runs/listen/weights"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    result = {}
    for i, train in enumerate([scratch, ears, follow]):
        torch.manual_seed(2841 + i)
        result[train.__name__] = train(args.out)
        print(result, flush=True)
        (args.out / "training.json").write_text(json.dumps(result, indent=2))
