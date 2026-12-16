"""Run independently seeded, physically scored chains. No resets between legs."""

import argparse
import hashlib
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from time import perf_counter

import mujoco as mj
import numpy as np

from taku_live.hanoi import WEIGHTS, HanoiNet, plan
from taku_live.hanoi_scene import PROFILES, TEST
from taku_live.hanoi_trials import laboratory, mission

CASES = ("transfer", "roundtrip", "tour", "scramble", "reorder")


def route(seed, case):
    i = seed % 3
    j = (i + 1 + seed // 3 % 2) % 3
    start = (i,) * 3
    end = (j,) * 3
    if case == "scramble":
        r = np.random.default_rng(seed)
        while True:
            start = tuple(map(int, r.integers(0, 3, 3)))
            if len(set(start)) > 1 and len(plan(start, end)) >= 5:
                break
    other = 3 - i - j
    return start, {
        "transfer": [end],
        "roundtrip": [end, start],
        "reorder": [(j, other, i), (i, j, other), end],
        "tour": [end, (3 - i - j,) * 3, start],
        "scramble": [end],
    }[case]


def batch(policy, profile, requests):
    net = HanoiNet(policy)
    with laboratory(profile) as lab:
        out = []
        for case, seed in requests:
            start, goals = route(seed, case)
            row = mission(lab, net, seed, start, goals)
            row["case"] = case
            row["required"] = sum(len(plan(a, b)) for a, b in zip([start] + goals, goals))
            if row["success"]:
                assert len(row["moves"]) == row["required"]
            out.append(row)
    return out


def summarize(rows):
    stats = {}
    for case in CASES:
        for profile in PROFILES:
            group = [r for r in rows if r["case"] == case and r["profile"] == profile]
            if not group:
                continue
            steps = [s for r in group for m in r["moves"] for s in m["calls"]]
            errors = [s["error_mm"] for s in steps if s["skill"] == "stack" and s["physical"]]
            stats[case + "/" + profile] = {
                "completed": sum(r["success"] for r in group),
                "episodes": len(group),
                "failures": dict(Counter(r["failure"] for r in group if not r["success"])),
                "verified": sum(s["status"] == "SUCCESS" and s["physical"] for s in steps),
                "calls": len(steps),
                "landing_p50_p95_mm": np.quantile(errors, [0.5, 0.95]).round(2).tolist()
                if errors
                else None,
            }
    return stats


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--policy", type=Path, default=WEIGHTS)
    p.add_argument("--out", type=Path, default=Path("runs/hanoi-evaluation.json"))
    p.add_argument("--profiles", nargs="+", choices=PROFILES, default=TEST)
    p.add_argument(
        "--cases",
        nargs="+",
        choices=CASES,
        default=["transfer", "roundtrip", "scramble", "tour", "reorder"],
    )
    p.add_argument("--count", type=int, default=12, help="Episodes per profile and case")
    p.add_argument("--seed", type=int, default=170000)
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    if min(a.count, a.workers) < 1:
        p.error("Expected positive counts")
    start = perf_counter()
    meta = {
        "mujoco": mj.mj_versionString(),
        "seed": a.seed,
        "sha256": hashlib.sha256(a.policy.read_bytes()).hexdigest(),
    }
    rows = []
    a.out.parent.mkdir(parents=True, exist_ok=True)
    seed = a.seed
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        futures = []
        for case in a.cases:
            for profile in a.profiles:
                for k in range(0, a.count, 2):
                    requests = [(case, seed + j) for j in range(k, min(a.count, k + 2))]
                    futures.append(pool.submit(batch, a.policy, profile, requests))
                seed += a.count
        for future in as_completed(futures):
            new = future.result()
            rows.extend(new)
            rows.sort(key=lambda r: r["seed"])
            meta["seconds"] = round(perf_counter() - start, 2)
            meta["summary"] = summarize(rows)
            a.out.write_text(json.dumps(dict(**meta, results=rows)) + "\n")
            print(
                len(rows),
                meta["seconds"],
                [(r["seed"], len(r["moves"]), r.get("failure", "ok")) for r in new],
                flush=True,
            )
    print(json.dumps(meta["summary"]))


if __name__ == "__main__":
    main()
