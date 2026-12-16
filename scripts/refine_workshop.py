"""Reward-based feedback refinement. Candidates within each generation share physics seeds."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np

from taku_live.workshop import SCHEMA, Policy
from taku_live.workshop_orders import plan
from taku_live.workshop_scene import TRAIN, TRAVEL
from taku_live.workshop_trials import laboratory, mission


def adapt(policy, x):
    p = policy.p
    p["offset"] += x[:8].reshape(4, 2) * 0.00062
    for i, key in enumerate(("slide", "lift", "seat", "press")):
        p[key][2:4, -1, 2] += x[8 + i] * 0.00035
        if key != "press":
            p[key][1, -1, 2] += x[8 + i] * 0.00035
    p["slide"][3:5, 6, 0] *= 1 + 0.012 * x[12]
    p["lift"][2:5, -1, 3] += x[13] * 0.00062
    p["seat"][:2, -1, 3] += x[13] * 0.00062
    return policy


def score(row):
    if not row["success"]:
        return -35.0 + len(row["steps"])
    reward = 25.0
    for step in row["steps"]:
        reward -= 0.008 * step["frames"]
        if "travel_mm" in step:
            target = TRAVEL * 1000 if step["action"] == "open_drawer" else 0.0
            reward -= 0.6 * abs(step["travel_mm"] - target)
        if "landing_mm" in step:
            reward -= step["landing_mm"] + 0.25 * step["max_error_mm"]
        if "stroke_mm" in step:
            reward -= abs(step["stroke_mm"] - 7.0)
    return reward


def episode(job):
    path, profile, seed, start, goal, group = job
    scores = []
    with laboratory(profile) as lab:
        order = plan(start, goal)
        for x in group:
            policy = adapt(Policy(path), x)
            row = mission(lab, policy, seed, start, order)
            scores.append([score(row), float(row["success"]), len(row["steps"])])
    return scores


def scenario(i):
    color = "RGB"[(i // 3 + i) % 3]
    j = (i // 2) % 3
    one = "-" * j + color + "-" * (2 - j)
    if i % 4 == 3:
        return "BRG", "BRG"
    if i % 4 == 1:
        return one, "---"
    return "---", one


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--weights", type=Path, default=Path("runs/workshop-prior/skills.npz"))
    p.add_argument("--out", type=Path, default=Path("runs/workshop-refined"))
    p.add_argument("--generations", type=int, default=7)
    p.add_argument("--population", type=int, default=9)
    p.add_argument("--trials", type=int, default=8)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=250000)
    a = p.parse_args()
    if a.population < 5 or a.generations < 1 or a.trials < 4:
        p.error("Increase training counts")
    a.out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    mean = np.zeros(14)
    std = np.ones(14)
    start = perf_counter()
    history = []
    count = 0
    with ProcessPoolExecutor(a.workers) as pool:
        for gen in range(a.generations):
            group = np.clip(rng.normal(mean, std, (a.population, 14)), -1.8, 1.8)
            group[0] = 0
            group[1] = mean
            jobs = []
            for j in range(a.trials):
                i = gen * a.trials + j
                jobs.append((a.weights, TRAIN[(i + i // 4) % 3], a.seed + i, *scenario(i), group))
            scores = np.array(list(pool.map(episode, jobs)))
            count += int(scores[:, :, 2].sum())
            rewards = scores[:, :, 0].mean(0)
            elite = np.argsort(-rewards)[: max(2, a.population // 3)]
            mean = 0.28 * mean + 0.72 * group[elite].mean(0)
            std = np.maximum(0.085, 0.25 * std + 0.75 * group[elite].std(0))
            history.append(
                {
                    "generation": gen,
                    "prior": float(rewards[0]),
                    "elite": float(rewards[elite].mean()),
                    "success": float(scores[:, :, 1].mean()),
                    "mean": mean.tolist(),
                    "std": std.tolist(),
                }
            )
            print(
                gen,
                round(perf_counter() - start, 1),
                rewards[0],
                rewards[elite].mean(),
                count,
                flush=True,
            )
    net = adapt(Policy(a.weights), mean)
    np.savez_compressed(a.out / "skills.npz", schema=SCHEMA, **net.p)
    stats = {
        "seed": a.seed,
        "generations": a.generations,
        "population": a.population,
        "trials": a.trials,
        "missions": a.generations * a.population * a.trials,
        "calls": count,
        "history": history,
        "seconds": round(perf_counter() - start, 2),
    }
    (a.out / "refinement.json").write_text(json.dumps(stats, indent=2) + "\n")


if __name__ == "__main__":
    main()
