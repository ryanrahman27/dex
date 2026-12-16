"""Cross-entropy policy search on noisy MuJoCo rollouts, with disjoint ranking seeds."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from taku_live.instrument import Actor, Policy
from taku_live.instrument_scene import TRAIN
from taku_live.instrument_trials import execute, lab, scan, score

# Grip heights, apertures, tangential and linear compensation, insertion overtravel in mm.
LIMITS = np.array(
    [[691, 699], [665, 673], [-3, 6], [-2, 9], [-0.4, 2.6], [-0.4, 2.8], [0.4, 4.5], [-1.0, 3.5]]
)
GROUPS = ((0, 2, 4, 5), (1, 3, 6, 7))


def reward(value, kind):
    if kind == "plug":
        cost = (
            abs(value["depth_mm"] - 27.7) * 0.19
            + abs(value["cross_mm"]) * 0.12
            + abs(value["yaw_deg"]) * 0.025
        )
    else:
        cost = value["error"] * 0.52
    return float(value["passed"]) - min(cost, 3)


def simulate(job):
    profile, prior, seed, choices = job
    net = Policy(prior)
    scores = []
    with lab(profile) as env:
        for k in range(2):
            scenario = seed + k
            rng = np.random.default_rng(scenario)
            for index, kind in enumerate(("dial", "fader", "plug")):
                target = 100 if kind == "plug" else int(rng.integers(101))
                for j, choice in enumerate(choices):
                    net.p["params"] = choice * 0.001
                    b, _ = env
                    b.reset(scenario)
                    try:
                        points, _ = scan(env, net, kind, True)
                        actor = Actor(net, points, kind, target)
                        roll = execute(env, actor, stress=True, kick=kind == "plug" and k == 1)
                        value = score(b, kind, target)
                        result = reward(value, kind) - 0.3 * (roll["status"] != "DONE")
                    except ValueError:
                        result = -4.0
                    scores.append((k, index, j, result))
    return np.asarray(scores).reshape(2, 3, len(choices), 4)[:, :, :, 3]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--prior", type=Path, default=Path("runs/instrument-prior/skills.npz"))
    p.add_argument("--out", type=Path, default=Path("runs/instrument-refined"))
    p.add_argument("--seed", type=int, default=382000)
    p.add_argument("--population", type=int, default=8)
    p.add_argument("--iterations", type=int, default=3)
    a = p.parse_args()
    a.out.mkdir(exist_ok=True, parents=True)
    if not 4 <= a.population <= 64:
        p.error("Use a population of 4 to 64")
    rng = np.random.default_rng(a.seed)
    params = Policy(a.prior).p
    initial = params["params"] * 1000
    center = initial.copy()
    sigma = np.array([2, 2, 2.5, 3, 0.8, 0.8, 1, 0.95])
    candidates = [initial]
    log = []
    with ProcessPoolExecutor(3) as pool:
        for gen in range(a.iterations + 1):
            rank = gen == a.iterations
            if rank:
                choices = np.stack(candidates)
            else:
                choices = np.clip(rng.normal(center, sigma, (a.population, len(center))), *LIMITS.T)
                choices[0] = center
            start = a.seed + gen * 6
            jobs = [(profile, a.prior, start + 2 * i, choices) for i, profile in enumerate(TRAIN)]
            scores = np.stack(list(pool.map(simulate, jobs))).mean((0, 1))
            utility = np.stack([scores[:2].mean(0), scores[2]])
            for which, group in enumerate(GROUPS):
                idx = list(group)
                elite = choices[utility[which].argsort()[::-1][: 1 if rank else 3]][:, idx]
                center[idx] = elite.mean(0)
                sigma[idx] = 0.42 * sigma[idx] + 0.58 * elite.std(0)
            candidates.append(center.copy())
            row = {
                "seed": start,
                "ranking": rank,
                "params_mm": center.round(5).tolist(),
                "candidates_mm": choices.round(5).tolist(),
                "returns": scores.round(4).tolist(),
            }
            log.append(row)
            print(gen, center.round(3), utility.round(2), flush=True)
            params["params"] = center * 0.001
            np.savez_compressed(a.out / "skills.npz", **params, schema="taku-instrument-v1")
            (a.out / "refinement.json").write_text(json.dumps(log, indent=2) + "\n")
