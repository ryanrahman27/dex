"""No-reset physical missions on independent seeds for the switch workcell."""

import argparse
import hashlib
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import permutations
from pathlib import Path
from time import perf_counter

import mujoco as mj
import numpy as np

from taku_live.workshop import WEIGHTS, Policy
from taku_live.workshop_orders import plan
from taku_live.workshop_scene import HELD_OUT, PROFILES
from taku_live.workshop_trials import laboratory, mission

CASES = ("build", "replace", "repair", "strip", "finish")
ORDERS = tuple("".join(order) for order in permutations("RGB"))


def task(case, seed):
    goal = ORDERS[seed % 6]
    return {
        "build": ("---", goal),
        "repair": (goal[1:] + goal[0], goal),
        "replace": (goal[::-1], goal),
        "strip": (goal, "---"),
        "finish": ("-" + goal[1] + "-", goal),
    }[case]


def batch(weights, profile, items):
    policy = Policy(weights)
    result = []
    with laboratory(profile) as lab:
        for case, seed in items:
            s, g = task(case, seed)
            row = mission(lab, policy, seed, s, plan(s, g))
            row["case"] = case
            result.append(row)
    return result


def stats(rows):
    steps = [s for row in rows for s in row["steps"]]
    land = [s["landing_mm"] for s in steps if "landing_mm" in s and s.get("physical")]
    return {
        "completed": sum(row["success"] for row in rows),
        "episodes": len(rows),
        "failures": dict(Counter(r["failure"] for r in rows if not r["success"])),
        "calls": len(steps),
        "verified": sum(s.get("physical", False) for s in steps),
        "placements": len(land),
        "p50_p95_max_mm": np.quantile(land, [0.5, 0.95, 1.0]).round(3).tolist() if land else None,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--weights", type=Path, default=WEIGHTS)
    p.add_argument("--out", type=Path, default=Path("runs/workshop-eval.json"))
    p.add_argument("--cases", nargs="+", choices=CASES, default=CASES)
    p.add_argument("--profiles", nargs="+", choices=PROFILES, default=HELD_OUT)
    p.add_argument("--count", type=int, default=12)
    p.add_argument("--seed", type=int, default=270000)
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    start = perf_counter()
    rows = []
    report = {
        "seed": a.seed,
        "engine": mj.mj_versionString(),
        "weights": hashlib.sha256(a.weights.read_bytes()).hexdigest(),
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(a.workers) as pool:
        todo = []
        seed = a.seed
        for case in a.cases:
            for profile in a.profiles:
                for j in range(0, a.count, 2):
                    todo.append(
                        pool.submit(
                            batch,
                            a.weights,
                            profile,
                            [(case, seed + k) for k in range(j, min(j + 2, a.count))],
                        )
                    )
                seed += a.count
        for future in as_completed(todo):
            rows.extend(future.result())
            rows.sort(key=lambda r: r["seed"])
            report.update(total=stats(rows), seconds=round(perf_counter() - start, 2))
            report["cases"] = {c: stats([r for r in rows if r["case"] == c]) for c in a.cases}
            a.out.write_text(
                json.dumps(report, indent=2)[:-2]
                + ',\n  "results": [\n    '
                + ",\n    ".join(json.dumps(r, separators=(",", ":")) for r in rows)
                + "\n  ]\n}\n"
            )
            print(len(rows), report["seconds"], report["total"]["failures"], flush=True)
    print(report["total"])


if __name__ == "__main__":
    main()
