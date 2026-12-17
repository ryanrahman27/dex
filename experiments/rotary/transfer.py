"""Local MuJoCo transfer benchmark with matched starts, targets and perturbations."""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np

from taku_live.rotary_scene import DESIGNS, rollout


def benchmark(n, seed, out, shifted=False):
    rng = np.random.default_rng(seed)
    goals = []
    while len(goals) < n:
        s, g = (int(v) for v in rng.integers(-80, 81, 2))
        if 12 <= abs(g - s) <= 88:
            goals.append((s, g))
    report = {"engine": mujoco.__version__, "noise": 8, "seed": seed, "rows": []}
    if shifted:
        report.update(shift_mm=[-3, 4], locator="wide", crop_scale=0.94)
    for name in DESIGNS:
        for kick in (0.0, 7.5):
            group = [
                rollout(name, s, g, 8, seed + i, kick=kick, shift=shifted, locate=shifted)
                for i, (s, g) in enumerate(goals)
            ]
            print(name, kick, sum(v["passed"] for v in group), "/", n, flush=True)
            report["rows"].append({"design": name, "kick": kick, "trials": group})
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--count", type=int, default=24)
    p.add_argument("--seed", type=int, default=7246)
    p.add_argument("--out", type=Path, default=Path("runs/transfer.json"))
    p.add_argument("--shifted", action="store_true")
    a = p.parse_args()
    benchmark(a.count, a.seed, a.out, a.shifted)
