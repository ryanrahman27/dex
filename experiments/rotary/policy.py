"""Train a stochastic feedback policy with clipped PPO, then test its deterministic mean."""

import json
import math
import time

import torch
from bench import options, world
from torch import nn


def actor():
    return nn.Sequential(
        nn.Linear(8, 128), nn.ELU(), nn.Linear(128, 128), nn.ELU(), nn.Linear(128, 2)
    )


def observation(proprio, target, previous, ref, estimate):
    # At evaluation the last argument comes from RGB, or from the shaft encoder
    # for the separately reported privileged upper bound.
    yaw, velocity, gap = proprio.T
    residual = target - estimate
    return torch.stack(
        [
            residual,
            residual.mul(8).tanh(),
            yaw,
            velocity * 0.2,
            (gap - 0.024) * 90,
            (ref - yaw) * 10,
            previous[:, 0],
            previous[:, 1],
        ],
        1,
    )


def command(samples, ref):
    u = samples.clamp(-1.0, 1.0)
    yaw = (ref + 0.108 * u[:, 0]).clamp(-2.8, 2.8)
    inward = (u[:, 1] + 1) * 0.0115
    return yaw, inward, u


def initial(b, scale, generator=None):
    def rand():
        return torch.rand(b.count, device=b.device, generator=generator) * 2 - 1

    start = rand() * 1.35
    target = (start + rand() * scale).clamp(-1.55, 1.55)
    b.reset(start)
    zero = torch.zeros_like(start)
    s = b.step(zero, zero, b.args.lens != "none")
    return s, target, zero, torch.zeros(b.count, 2, device=b.device)


def mean_reward(s, target, before, u):
    e = (target - s[:, 3]).abs()
    closeness = (-e * 14).exp()
    released = ((s[:, 2] - 0.027) * 150).clamp(0, 1)
    return (
        6.0 * (before - e)
        + 0.44 * closeness
        + 0.59 * closeness * released
        - 0.012 * u[:, 0].square()
        - 0.013 * s[:, 4].abs().clamp(max=5)
    )


def logprob(sample, mean, logstd):
    return (-0.5 * ((sample - mean) * (-logstd).exp()).square() - logstd).sum(1)


@torch.no_grad()
def evaluate(b, net, episodes=1, vision=None, horizon=42, trace=None, kick=0.0):
    metrics = []
    generator = torch.Generator(device=b.device).manual_seed(b.args.seed + 101)
    for _ in range(episodes):
        s, target, ref, prev = initial(b, 1.55, generator)
        start = s[:, 3].clone()
        low = s[:, 2].clone()
        errors = []
        for t in range(horizon):
            if vision is None:
                estimate = s[:, 3]
            else:
                estimate = vision(b.image())
                errors.append((estimate - s[:, 3]).abs())
            obs = observation(s[:, :3], target, prev, ref, estimate)
            ref, inward, prev = command(net(obs), ref)
            if trace is not None:
                trace(b, s, target, t, prev, estimate)
            if t == 20 and kick:
                # Unannounced impulse after action selection. The next frame shows its effect.
                v = b.dial.data.joint_vel.torch.clone()
                v[:, 0] += torch.where(start > target, kick, -kick)
                b.dial.write_joint_velocity_to_sim_index(velocity=v)
            s = b.step(ref, inward, vision is not None)
            low = torch.minimum(low, s[:, 2])
        # Hold the final jaw command for another 200 ms. Do not force release.
        for _ in range(6):
            s = b.step(ref, inward)
        row = torch.stack(
            [
                start,
                target,
                s[:, 3],
                s[:, 4],
                s[:, 2],
                low,
                torch.stack(errors).mean(0) if errors else torch.zeros_like(low),
            ],
            1,
        )
        metrics.append(row)
    data = torch.cat(metrics).cpu()
    start, goal, actual, velocity, gap, low, vision_err = data.T
    moving = (goal - start).abs() > 0.18
    err = (goal - actual).abs() * 180 / math.pi
    ok = (err <= 5) & (velocity.abs() < 0.1)
    released = gap > b.radii.cpu().repeat(episodes) + 0.002
    result = {
        "episodes": len(data),
        "turns": int(moving.sum()),
        "within_5_and_settled": int(ok.sum()),
        "turn_pass": int((moving & ok).sum()),
        "turn_released_pass": int((moving & ok & released).sum()),
        "median_deg": round(float(err.median()), 3),
        "p95_deg": round(float(err.quantile(0.95)), 3),
        "mean_perception_deg": round(float(vision_err.mean() * 180 / math.pi), 3)
        if vision
        else None,
    }
    return result, data


def train(b, a):
    policy = actor().to(b.device)
    critic = nn.Sequential(
        nn.Linear(8, 128), nn.ELU(), nn.Linear(128, 128), nn.ELU(), nn.Linear(128, 1)
    ).to(b.device)
    logstd = nn.Parameter(torch.tensor([-0.55, -0.42], device=b.device))
    params = list(policy.parameters()) + list(critic.parameters()) + [logstd]
    opt = torch.optim.Adam(params, lr=0.0015, eps=1.0e-5)
    clock = time.monotonic()
    for it in range(a.updates):
        with torch.no_grad():
            horizon = 42
            if a.randomize:
                b.randomize()
            s, target, ref, previous = initial(b, min(0.55 + it * 0.026, 1.55))
            bias = torch.randn_like(target) * 0.015
            noise = torch.rand_like(target) * 0.03 + 0.003
            history = []
            for t in range(horizon):
                estimate = s[:, 3] + bias + torch.randn_like(target) * noise
                obs = observation(s[:, :3], target, previous, ref, estimate)
                mean = policy(obs)
                sigma = logstd.clamp(-2.6, -0.3)
                samples = mean + torch.randn_like(mean) * sigma.exp()
                logp = logprob(samples, mean, sigma)
                val = critic(obs)[:, 0]
                before = (target - s[:, 3]).abs()
                ref, inward, previous = command(samples, ref)
                s = b.step(ref, inward)
                reward = mean_reward(s, target, before, previous)
                history.append((obs, samples, logp, val, reward))
            obs, samples, logp, value, reward = [torch.stack(x) for x in zip(*history)]
            adv = torch.zeros_like(value)
            next_value = carry = torch.zeros_like(target)
            for t in range(horizon - 1, -1, -1):
                delta = reward[t] + 0.97 * next_value - value[t]
                carry = delta + 0.97 * 0.94 * carry
                adv[t] = carry
                next_value = value[t]
            returns = (value + adv).flatten()
            adv = ((adv - adv.mean()) / (adv.std() + 1.0e-6)).flatten()
            obs, samples, logp = obs.flatten(0, 1), samples.flatten(0, 1), logp.flatten()
        for group in opt.param_groups:
            group["lr"] = 0.0014 * (1 - it / a.updates) + 0.00012
        for epoch in range(4):
            order = torch.randperm(len(obs), device=b.device)
            for j in order.split(max(512, len(obs) // 8)):
                mu = policy(obs[j])
                sigma = logstd.clamp(-2.6, -0.3)
                ratio = (logprob(samples[j], mu, sigma) - logp[j]).exp()
                objective = torch.minimum(adv[j] * ratio, adv[j] * ratio.clamp(0.8, 1.2))
                value_loss = (returns[j] - critic(obs[j])[:, 0]).square().mean()
                loss = (
                    -objective.mean()
                    + 0.25 * value_loss
                    - 0.001 * sigma.sum()
                    + 0.004 * mu.square().mean()
                )
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(params, 0.85)
                opt.step()
        if it % 10 == 0 or it + 1 == a.updates:
            row, validation = evaluate(b, policy)
            if a.randomize:
                # Require clearance above the largest possible dial during training.
                row["open_28mm"] = int((validation[:, 4] > 0.028).sum())
            row.update(
                update=it + 1,
                seconds=round(time.monotonic() - clock, 1),
                reward=round(float(reward.sum(0).mean()), 3),
            )
            print("PPO", json.dumps(row), flush=True)
            torch.save(policy.state_dict(), a.out / f"actor-{it + 1}.pt")
    return policy


if __name__ == "__main__":
    p = options()
    p.add_argument("--updates", type=int, default=401)
    p.add_argument("--randomize", action="store_true")
    p.add_argument("--seed", type=int, default=1207)
    p.add_argument("--actor")
    a = p.parse_args()
    torch.manual_seed(a.seed)
    with world(a) as b:
        if a.actor:
            net = actor().to(b.device)
            net.load_state_dict(torch.load(a.actor, map_location=b.device, weights_only=True))
        else:
            net = train(b, a)
        stats, data = evaluate(b, net, episodes=2)
        print("FINAL", json.dumps(stats))
        (a.out / "results.json").write_text(json.dumps(stats, indent=2) + "\n")
