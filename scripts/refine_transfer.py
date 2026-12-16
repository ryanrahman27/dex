"""Reward-based refinement with shared training scenes for every candidate."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np

from taku_live.adaptive import AdaptiveNet
from taku_live.transfer import SCHEMA, TransferNet
from taku_live.transfer_trials import laboratory, trial
from taku_live.workcells import TRAIN


def perturb(net, vector):
    x, y, z, reach, return_gain = vector
    p = net.params
    p["mapping"][:, 0, :] += np.array([x, y]) * 0.002
    p["heads"][1:3, -1, 2] += z * 0.001
    p["heads"][:2, :, :3] *= 1 + 0.12 * reach
    p["heads"][3:5, :, :3] *= 1 + 0.12 * return_gain
    return net


def score(job):
    profile, seed, case, path, candidates = job
    picker = AdaptiveNet()
    results = []
    with laboratory(profile) as lab:
        for vector in candidates:
            net = perturb(TransferNet(path), vector)
            # Compare the learned weights before applying the separate reach correction.
            row = trial(lab, picker, net, seed, case, projection="off")
            end = row["steps"][-1]
            error = min(50, end.get("slot_error_mm", 50))
            reward = 5 * row["success"] - 0.025 * error - 0.003 * end.get("place_frames", 165)
            results.append((reward, row["success"], error))
    return results


def refine(args):
    started = perf_counter()
    mean = np.zeros(5)
    std = np.ones(5)
    rng = np.random.default_rng(args.seed)
    history = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for gen in range(args.generations):
            candidates = rng.normal(mean, std, (args.population, len(mean))).clip(-2, 2)
            candidates[0] = 0
            candidates[1] = mean
            jobs = [
                (
                    p,
                    30000 + 3 * gen + i,
                    ("occupied", "moving", "redirect")[(i + gen) % 3],
                    args.prior,
                    candidates,
                )
                for i, p in enumerate(TRAIN)
            ]
            results = np.array(list(pool.map(score, jobs)))
            rewards = results[:, :, 0].mean(0)
            elite = candidates[np.argsort(-rewards)[: max(2, args.population // 3)]]
            mean = 0.25 * mean + 0.75 * elite.mean(0)
            std = 0.35 * std + 0.65 * elite.std(0).clip(0.18)
            history.append(
                {
                    "generation": gen + 1,
                    "scenarios": [list(job[:3]) for job in jobs],
                    "successes": int(results[:, :, 1].sum()),
                    "attempts": len(jobs) * len(candidates),
                    "scores": rewards.round(5).tolist(),
                    "mean": mean.tolist(),
                    "std": std.tolist(),
                }
            )
            print(
                gen + 1,
                history[-1]["successes"],
                "/",
                history[-1]["attempts"],
                rewards.round(3),
                flush=True,
            )
    args.out.mkdir(exist_ok=True, parents=True)
    net = perturb(TransferNet(args.prior), mean)
    np.savez_compressed(args.out / "transfer.npz", schema=SCHEMA, **net.params)
    report = {
        "algorithm": "episodic cross-entropy policy search",
        "workers": args.workers,
        "seed": args.seed,
        "elapsed_s": round(perf_counter() - started, 2),
        "history": history,
    }
    (args.out / "refinement.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--prior", type=Path, default=Path("runs/transfer/transfer.npz"))
    parser.add_argument("--out", type=Path, default=Path("runs/transfer-refined"))
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--seed", type=int, default=301)
    parser.add_argument("--generations", type=int, default=5)
    parser.add_argument("--population", type=int, default=8)
    args = parser.parse_args()
    if min(args.workers, args.generations) < 1 or args.population < 3 or args.seed < 0:
        parser.error("Expected positive counts, at least three candidates and a nonnegative seed")
    refine(args)
