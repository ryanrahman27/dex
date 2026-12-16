"""Scripted benchmarks and independent physical grading of saved mission claims."""

import json
from pathlib import Path

import mujoco as mj

from .runtime import BUNDLED, Rejected, Runtime
from .scene import COLORS, TABLE
from .sim import World
from .trays import SlidingWorld


def grade_claims(folder):
    """Reconstruct only recorded completion instants. No live controller or model."""
    folder = Path(folder)
    info = json.loads((folder / "episode.json").read_text())
    if info["engine"] != mj.mj_versionString() or info["scene"] != "sort_table":
        raise ValueError("Claim scene or engine version mismatch")
    claims = folder / "claims.jsonl"
    if not claims.exists():
        return []
    w = SlidingWorld(info["seed"]) if info.get("moving_trays") else World()
    results = []
    for line in claims.read_text().splitlines():
        claim = json.loads(line)
        w.d.qpos[:] = claim["qpos"]
        if w.m.nmocap:
            w.d.mocap_pos[:] = claim["mocap_pos"]
        w.d.qvel[:] = claim["qvel"]
        mj.mj_forward(w.m, w.d)
        goals = claim["goals"]
        actual = {n: w.location(n) for n in COLORS}
        matched = all(goals[n] in ("skip", actual[n]) for n in COLORS)
        held = w.held
        if held:
            matched = matched and goals[held] == "gripper" and w.pos(held)[2] > TABLE + 0.065
        results.append(
            {
                "generation": claim["generation"],
                "sim_time": claim["sim_time"],
                "declared": goals,
                "observed": actual,
                "success": bool(matched),
            }
        )
    return results


def instructions(reverse=False):
    return dict(zip(COLORS, ["right", "right", "left"] if reverse else ["left", "left", "right"]))


def grade_locations(rt):
    """Read ground truth only for the final report, never to select an action."""
    return {name: rt.world.location(name) for name in COLORS}


def sort(rt, reverse=False):
    goals = instructions(reverse)
    calls = []
    for obj, bin_id in goals.items():
        for skill, target in (("pick", obj), ("place", bin_id)):
            try:
                event = rt.execute(skill, target)
            except Rejected as exc:
                event = {"status": "REJECTED", "reason": str(exc)}
            calls.append([skill, target, event["status"], event["reason"]])
            if event["status"] != "SUCCEEDED":
                return {"success": False, "calls": calls, "locations": grade_locations(rt)}
    locations = grade_locations(rt)
    return {"success": locations == goals, "calls": calls, "locations": locations}


def recovery(rt):
    def interfere(runtime):
        if runtime.active.ticks == 8:
            runtime.perturb("blue")

    failure = rt.execute("pick", "blue", interfere)
    for _ in range(60):
        rt.tick()
    if rt.vision and failure["status"] == "SUCCEEDED":
        place = rt.execute("place", "right")
        return {
            "detected": "PICKED_AFTER_DISTURBANCE",
            "place": place["status"],
            "success": place["status"] == "SUCCEEDED" and rt.world.location("blue") == "right",
        }
    retry, place = {}, {}
    try:
        retry = rt.execute("pick", "blue")
        if retry["status"] == "SUCCEEDED":
            place = rt.execute("place", "right")
    except Rejected as exc:
        return {"detected": failure["reason"], "rejected": str(exc), "success": False}
    return {
        "detected": failure["reason"],
        "retry": retry["status"],
        "place": place.get("status"),
        "success": (rt.vision or failure["reason"] == "TARGET_MOVED")
        and place.get("status") == "SUCCEEDED"
        and rt.world.location("blue") == "right",
    }


def evaluate(
    start=10000,
    count=5,
    checkpoints=BUNDLED,
    vision=False,
    servo=False,
    direct=False,
    adaptive=False,
    reactive=False,
    moving_trays=False,
):
    rt = Runtime(
        start,
        checkpoints,
        vision=vision,
        servo=servo,
        direct=direct,
        adaptive=adaptive,
        reactive=reactive,
        moving_trays=moving_trays,
    )
    try:
        return evaluate_runtime(rt, start, count)
    finally:
        rt.close()


def evaluate_runtime(rt, start, count):
    report = {
        "backend": rt.backend,
        "engine": rt.state()["engine"],
        "caller": "scripted",
        "mode": rt.mode,
        "sorting": [],
        "recovery": [],
    }
    for seed in range(start, start + count):
        for reverse in (False, True):
            rt.world.reset(seed)
            started = rt.world.d.time
            result = sort(rt, reverse)
            report["sorting"].append(
                {
                    "seed": seed,
                    "reverse": reverse,
                    "duration_s": round(rt.world.d.time - started, 3),
                    **result,
                }
            )
        rt.world.reset(seed)
        report["recovery"].append({"seed": seed, **recovery(rt)})
    return report
