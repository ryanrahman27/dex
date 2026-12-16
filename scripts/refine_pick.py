"""Episodic cross-entropy policy search on shared scenarios per generation."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np

from taku_live.adaptive import SCHEMA, AdaptiveNet
from taku_live.pick_trials import laboratory, trial
from taku_live.workcells import TRAIN


def perturb(net, vector):
    # Search a low-dimensional subspace of visual readout and action weights.
    a, b, c, d, e, f, g = vector
    net.p["external"][0] += np.array([a, b]) * 0.002
    net.p["wrist"][0] += np.array([c, d]) * 0.0016
    net.p["heads"][1:3, -1, 2] += e * 0.001
    net.p["heads"][2:, -1, 3] += f * 0.0015
    net.p["heads"][:, :, :3] *= 1 + 0.14 * g
    return net


def run_group(inputs):
    profile, path, seed, case, candidates = inputs
    with laboratory(profile) as lab:
        results = []
        for v in candidates:
            net = perturb(AdaptiveNet(path), v)
            row = trial(lab, net, seed, case)
            align = 30 if row["error_mm"] is None else row["error_mm"]
            value = (
                4 * row["success"]
                + np.clip(row["lift_mm"] / 80, 0, 1)
                - 0.03 * min(align, 30)
                - 0.002 * row["frames"]
            )
            results.append((float(value), row))
        return results


def refine(args):
    start = perf_counter()
    rng = np.random.default_rng(args.seed)
    mean = np.zeros(7)
    std = np.ones(7)
    log = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for gen in range(args.generations):
            v = rng.normal(mean, std, (args.population, 7)).clip(-2, 2)
            v[0] = 0
            v[1] = mean
            jobs = [
                (
                    profile,
                    args.prior,
                    16000 + gen * 3 + j,
                    ("normal", "early", "late")[(gen + j) % 3],
                    v,
                )
                for j, profile in enumerate(TRAIN)
            ]
            results = list(pool.map(run_group, jobs))
            scores = np.mean([[s[0] for s in rows] for rows in results], axis=0)
            elite = v[np.argsort(-scores)[: max(2, len(v) // 3)]]
            mean = 0.25 * mean + 0.75 * elite.mean(0)
            std = 0.35 * std + 0.65 * elite.std(0).clip(0.18)
            count = sum(int(r[1]["success"]) for group in results for r in group)
            row = {
                "generation": gen + 1,
                "seeds": [j[2] for j in jobs],
                "success": count,
                "attempts": len(v) * len(jobs),
                "scores": np.round(scores, 5).tolist(),
                "mean": mean.tolist(),
                "std": std.tolist(),
            }
            log.append(row)
            print(
                "Generation",
                gen + 1,
                count,
                "/",
                row["attempts"],
                "rewards",
                scores.round(2),
                flush=True,
            )
    net = perturb(AdaptiveNet(args.prior), mean)
    args.out.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(args.out / "pick.npz", schema=SCHEMA, **net.p)
    report = {
        "seed": args.seed,
        "workers": args.workers,
        "elapsed_s": round(perf_counter() - start, 2),
        "algorithm": "episodic cross-entropy policy search",
        "history": log,
    }
    (args.out / "refinement.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=907)
    parser.add_argument("--generations", type=int, default=4)
    parser.add_argument("--population", type=int, default=8)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--prior", type=Path, default=Path("runs/adaptive/pick.npz"))
    parser.add_argument("--out", type=Path, default=Path("runs/refined"))
    args = parser.parse_args()
    if args.workers < 1 or args.generations < 1 or args.population < 3 or args.seed < 0:
        parser.error("Expected positive counts, at least three candidates and nonnegative seed")
    refine(args)
