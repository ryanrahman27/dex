"""Cross-entropy policy search over paired physical grasp and landing trials."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np

from taku_live.hanoi import SCHEMA, HanoiNet, moved, plan
from taku_live.hanoi_scene import TRAIN
from taku_live.hanoi_trials import laboratory, mission


def perturb(net, x):
    # Bounded corrections to both learned servo heads, in normalized search units.
    net.p["offset"] += x[:4].reshape(2, 2) * 0.00085
    for index, name in enumerate(("lift", "stack")):
        heads = net.p[name]
        heads[1:3, -1, 2] += x[4 + index] * 0.00045
        heads[:, :, :3] *= 1 + x[6 + index] * 0.10
    net.p["lift"][2:4, -1, 3] += x[8] * 0.0008
    net.p["stack"][:2, -1, 3] += x[8] * 0.0008
    return net


def example(k):
    a = k % 3
    b = (a + 1 + k // 3 % 2) % 3
    state = (a,) * 3
    for i, action in enumerate(plan(state, (b,) * 3)):
        nxt = moved(state, *action)
        if i == k // 6 % 7:
            return state, nxt
        state = nxt
    raise AssertionError


def trial(args):
    path, profile, seed, k, group = args
    start, goal = example(k)
    rewards = []
    with laboratory(profile) as lab:
        for x in group:
            net = perturb(HanoiNet(path), x)
            row = mission(lab, net, seed, start, [goal])
            calls = [s for move in row["moves"] for s in move["calls"]]
            # Use simulator contacts and distances for training rewards only.
            score = 0.0
            for s in calls:
                if s["status"] == "SUCCESS" and s["physical"]:
                    score += 20 - min(s["error_mm"], 14) * (0.22 if s["skill"] == "lift" else 1.0)
                score -= 0.018 * s["frames"]
            rewards.append([score, float(row["success"])])
    return rewards


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--policy", type=Path, default=Path("runs/hanoi-prior/skills.npz"))
    p.add_argument("--out", type=Path, default=Path("runs/hanoi-refined"))
    p.add_argument("--seed", type=int, default=140000)
    p.add_argument("--generations", type=int, default=8)
    p.add_argument("--population", type=int, default=12)
    p.add_argument("--trials", type=int, default=12)
    p.add_argument("--workers", type=int, default=6)
    a = p.parse_args()
    if a.population < 5 or a.generations < 1 or a.trials < 3:
        p.error(
            "Use a population of at least five, one or more generations and at least three trials"
        )
    a.out.mkdir(parents=True, exist_ok=True)
    start = perf_counter()
    rng = np.random.default_rng(a.seed)
    mean = np.zeros(9)
    sigma = np.ones_like(mean)
    history = []
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for gen in range(a.generations):
            x = np.clip(rng.normal(mean, sigma, (a.population, len(mean))), -2, 2)
            x[0] = 0
            x[1] = mean
            # Every candidate faces identical scenes. Rotate directions and heights.
            jobs = []
            for j in range(a.trials):
                index = gen * a.trials + j
                jobs.append(
                    (a.policy, TRAIN[index % 3], a.seed + index, (index * 17 + index // 42) % 42, x)
                )
            values = np.array(list(pool.map(trial, jobs))).mean(0)
            elite = np.argsort(-values[:, 0])[: max(2, a.population // 4)]
            mean = 0.25 * mean + 0.75 * x[elite].mean(0)
            sigma = np.maximum(0.10, 0.35 * sigma + 0.65 * x[elite].std(0))
            history.append(
                {
                    "gen": gen,
                    "baseline": values[0].tolist(),
                    "elite": values[elite].mean(0).tolist(),
                    "population_success": float(values[:, 1].mean()),
                    "mean": mean.tolist(),
                    "sigma": sigma.tolist(),
                }
            )
            print(
                gen,
                round(perf_counter() - start, 1),
                history[-1]["baseline"],
                history[-1]["elite"],
                flush=True,
            )
    net = perturb(HanoiNet(a.policy), mean)
    np.savez_compressed(a.out / "skills.npz", schema=SCHEMA, **net.p)
    stats = {
        "seed": a.seed,
        "population": a.population,
        "trials": a.trials,
        "generations": a.generations,
        "rollouts": a.population * a.trials * a.generations,
        "history": history,
        "seconds": round(perf_counter() - start, 2),
    }
    (a.out / "refinement.json").write_text(json.dumps(stats, indent=2) + "\n")


if __name__ == "__main__":
    main()
