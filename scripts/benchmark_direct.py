"""Paired physical pick tests with live frames or a frozen image after a shove."""

import argparse
import json
from pathlib import Path

import mujoco as mj

from taku_live.runtime import BUNDLED, Runtime
from taku_live.scene import TABLE


def trial(rt, seed, freeze):
    rt.world.reset(seed)
    last = None
    start_y = float(rt.world.pos("blue")[1])
    y_at_reach = None

    def perturb(r):
        nonlocal last, y_at_reach
        tick = r.active.ticks
        actor = r.active.policy
        if tick == 40:
            r.world.d.joint("blue").qvel[1] = 0.65
        if tick == 96:
            y_at_reach = float(r.world.pos("blue")[1])
        if tick % 4 == 0:
            if tick < 40:
                r.capture_if_needed()
                last = actor.rgb.copy()
            elif freeze:
                actor.rgb = last

    event = rt.execute("pick", "blue", perturb)
    for _ in range(12):
        rt.tick()
    ok = rt.world.held == "blue" and rt.world.pos("blue")[2] > TABLE + 0.065
    return {
        "seed": seed,
        "frames": event["frames"],
        "status": event["status"],
        "reason": event["reason"],
        "motion_mm": None if y_at_reach is None else round(1000 * (y_at_reach - start_y), 2),
        "success": bool(ok and event["status"] == "SUCCEEDED"),
    }


def benchmark(seed, count, checkpoints):
    if count < 1 or seed < 0:
        raise ValueError("Choose a positive count and a nonnegative seed")
    rt = Runtime(seed, checkpoints, direct=True)
    report = {
        "engine": mj.mj_versionString(),
        "backend": rt.backend,
        "target": "blue",
        "velocity_y": 0.65,
        "impulse_s": 0.4,
        "frozen_from_s": 0.4,
    }
    try:
        for key in ("live", "frozen"):
            rows = [trial(rt, i, key == "frozen") for i in range(seed, seed + count)]
            report[key] = rows
            print(key, sum(row["success"] for row in rows), "/", count, flush=True)
    finally:
        rt.close()
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=24000)
    parser.add_argument("--count", type=int, default=10)
    parser.add_argument("--checkpoints", type=Path, default=BUNDLED)
    parser.add_argument("--out", type=Path, default=Path("runs/direct-disturbance.json"))
    args = parser.parse_args()
    result = benchmark(args.seed, args.count, args.checkpoints)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
