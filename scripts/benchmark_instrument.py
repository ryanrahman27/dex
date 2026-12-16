"""Counterbalanced contact tasks. Every requested seed contributes to the denominator."""

import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import sha256
from pathlib import Path

import numpy as np

from taku_live.instrument import Policy
from taku_live.instrument_scene import TEST, TRAIN
from taku_live.instrument_trials import lab, mission
from taku_live.instrument_vision import WEIGHTS


def run(job):
    profile, ids, a = job
    net = Policy(a.weights)
    rows = []
    with lab(profile) as env:
        for i in ids:
            rng = np.random.default_rng(a.seed + i)
            goals = [
                ("dial", int(rng.integers(101))),
                ("fader", int(rng.integers(101))),
                ("plug", 100),
            ]
            rng.shuffle(goals)
            if a.cycle:
                goals.extend([("plug", 0), ("dial", int(rng.integers(101))), ("plug", 100)])
            row = mission(env, net, a.seed + i, goals, stress=a.stress, retries=a.retries)
            print(
                profile,
                i,
                row.get("failure", "OK"),
                [
                    (s["name"], len(s["attempts"]), s.get("error", s.get("depth_mm")))
                    for s in row["steps"]
                ],
                flush=True,
            )
            rows.append(row)
    return rows


def summary(rows):
    result = {
        "runs": len(rows),
        "success": sum(r["success"] for r in rows),
        "without_retry": sum(
            r["success"] and all(len(s["attempts"]) <= 1 for s in r["steps"]) for r in rows
        ),
        "failures": dict(Counter(r["failure"] for r in rows if not r["success"])),
    }
    for name in ("dial", "fader", "plug"):
        steps = [s for row in rows for s in row["steps"] if s["name"] == name]
        errs = [s["error"] for s in steps if "error" in s]
        result[name] = {
            "attempted": len(steps),
            "passed": sum(s["passed"] for s in steps),
            "first_pass": sum(
                (s["attempts"][0]["score"] if s["attempts"] else s)["passed"] for s in steps
            ),
            "retried": sum(len(s["attempts"]) > 1 for s in steps),
        }
        if errs:
            result[name]["p50_p95_max"] = np.quantile(errs, [0.5, 0.95, 1]).round(3).tolist()
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--weights", type=Path, default=WEIGHTS)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=490000)
    p.add_argument("--count", type=int, default=32)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--retries", type=int, default=2)
    for key in ("cycle", "stress", "dev"):
        p.add_argument("--" + key, action="store_true")
    a = p.parse_args()
    if min(a.workers, a.count) < 1 or a.seed < 0 or not 0 <= a.retries <= 2:
        p.error("Use positive count and workers, nonnegative seed and 0 to 2 retries")
    config = {k: v for k, v in vars(a).items() if k not in ("weights", "out")}
    config["sha256"] = sha256(a.weights.read_bytes()).hexdigest()
    profiles = TRAIN if a.dev else TEST
    jobs = [
        (profile, list(range(i, a.count, len(profiles))), a) for i, profile in enumerate(profiles)
    ]
    while len(jobs) < a.workers:
        j = max(range(len(jobs)), key=lambda i: len(jobs[i][1]))
        profile, ids, _ = jobs.pop(j)
        if len(ids) < 2:
            jobs.append((profile, ids, a))
            break
        jobs.extend([(profile, ids[k::2], a) for k in (0, 1)])
    rows = []
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(a.workers) as pool:
        for f in as_completed([pool.submit(run, job) for job in jobs]):
            rows.extend(f.result())
            rows.sort(key=lambda r: r["seed"])
            a.out.write_text(
                json.dumps({"protocol": config, "summary": summary(rows), "trials": rows}, indent=2)
                + "\n"
            )
    print(summary(rows))
