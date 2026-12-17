"""Evaluate a frozen full-arm controller from a deterministic seed interval."""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from taku_live.arm_dial import Eyes, Trial
from taku_live.arm_scene import DESIGNS, Bench


def sweep(a):
    eyes = Eyes()
    clock = time.monotonic()
    a.out.mkdir(parents=True, exist_ok=True)
    with Bench(a.design) as b, (a.out / f"{a.design}-{a.seed}.jsonl").open("w") as log:
        for i in range(a.count):
            seed = a.seed + i
            start, goal = None, a.goal
            if a.long:
                sign = (-1) ** seed
                start = sign * (52 + seed % 32)
                goal = -sign * (62 + seed % 27)
            if a.independent:
                start, goal = np.random.default_rng(seed + 45291).uniform(-90, 90, size=2)
            try:
                row = Trial(
                    b, eyes, seed, noise=a.noise, blind=a.blind, start=start, goal=goal, kick=a.kick
                ).run()
            except ValueError as e:
                row = {
                    "design": a.design,
                    "seed": seed,
                    "failure": str(e),
                    "passed": False,
                    "stage": "setup",
                }
            print(json.dumps(row), file=log, flush=True)
            print(
                i,
                round(time.monotonic() - clock, 1),
                row.get("error"),
                row.get("failure"),
                row["passed"],
                flush=True,
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("design", choices=DESIGNS)
    p.add_argument("--seed", type=int, default=2000)
    p.add_argument("--count", type=int, default=24)
    p.add_argument("--out", type=Path, default=Path("runs/full"))
    p.add_argument("--noise", type=float, default=8.0)
    p.add_argument("--kick", action="store_true")
    target = p.add_mutually_exclusive_group()
    target.add_argument("--long", action="store_true")
    target.add_argument("--goal", type=float)
    target.add_argument("--independent", action="store_true")
    p.add_argument("--blind", default="", choices=["survey", "palm"])
    sweep(p.parse_args())
