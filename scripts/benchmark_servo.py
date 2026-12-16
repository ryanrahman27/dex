"""Paired camera perturbation benchmark, using the same arm and no model API."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import mujoco as mj
import numpy as np

from taku_live.runtime import Request, Runtime
from taku_live.scene import TABLE
from taku_live.sim import World


def reach(rt, seed, disturb, axis):
    rt.world.reset(seed)
    rt.submit(
        Request(
            request_id=f"servo-{seed}-{int(disturb)}",
            expected_scene_revision=rt.revision,
            skill="pick",
            target="blue",
        )
    )
    commands = {}
    timing = []
    onset = None
    actor = rt.active.policy
    while rt.active:
        ticks = rt.active.ticks
        if actor.phase == "align" and actor.elapsed == 3 and onset is None:
            # Start one 10 ms tick after the previous policy update.
            onset = ticks
            if disturb:
                if axis == "x":
                    rt.perturb("blue")
                else:
                    rt.world.d.joint("blue").qvel[1] = 0.65
        start = perf_counter()
        rt.capture_if_needed()
        captured = perf_counter()
        rt.tick()
        if ticks % 4 == 0:
            if rt.encoder and actor.frames > 1:
                timing.append(
                    [(captured - start) * 1000, actor.inference_ms, (perf_counter() - start) * 1000]
                )
            if onset is not None:
                commands[(ticks - onset) * 10] = (actor.xy.copy(), actor.command.copy())
    assert onset is not None
    held = rt.world.held == "blue"
    lifted = bool(held and rt.world.pos("blue")[2] > TABLE + 0.065)
    return (
        {
            "held": held,
            "lifted": lifted,
            "success": lifted and rt.history[-1]["status"] == "SUCCEEDED",
            "status": rt.history[-1]["status"],
            "reason": rt.history[-1]["reason"],
            "frames": getattr(actor, "frames", 1),
        },
        commands,
        timing,
    )


def compare(rt, seed, axis):
    control, a, _ = reach(rt, seed, False, axis)
    moved, b, times = reach(rt, seed, True, axis)
    common = sorted(set(a) & set(b))

    def first(index, threshold):
        return next(
            (ms for ms in common if np.linalg.norm(a[ms][index] - b[ms][index]) >= threshold), None
        )

    return {
        "seed": seed,
        "control": control,
        "disturbed": moved,
        "retarget_ms": first(0, 0.005),
        "command_change_ms": first(1, 0.001),
    }, times


def measure(first, count, axis):
    model = World().m
    data = {
        "engine": mj.mj_versionString(),
        "policy_hz": 25,
        "axis": axis,
        "impulse_m_s": 0.65,
        "timing_columns_ms": ["capture", "encoder", "capture_through_physics_tick"],
    }
    for servo in (False, True):
        rt = Runtime(world=World(first, model), vision=True, servo=servo)
        rows, times = [], []
        try:
            for seed in range(first, first + count):
                row, trial = compare(rt, seed, axis)
                print(
                    rt.backend,
                    seed,
                    row["disturbed"],
                    row["retarget_ms"],
                    row["command_change_ms"],
                    flush=True,
                )
                rows.append(row)
                times.extend(trial)
            data[rt.backend] = rows
        finally:
            rt.close()
        if times:
            data["wall_ms"] = {
                "n": len(times),
                "over_40ms": sum(row[2] > 40 for row in times),
                "percentiles": [50, 95, 99],
                "values": np.round(np.percentile(times, [50, 95, 99], axis=0), 3).tolist(),
            }
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=21000)
    parser.add_argument("--count", type=int, default=10)
    parser.add_argument("--axis", choices=("x", "y"), default="x")
    parser.add_argument("--out", type=Path, default=Path("runs/reaction.json"))
    args = parser.parse_args()
    if args.count < 1 or args.seed < 0:
        parser.error("Choose a nonnegative seed and a positive count")
    result = measure(args.seed, args.count, args.axis)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(result["wall_ms"])
