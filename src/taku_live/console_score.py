"""Post-episode evaluation from measured PhysX poses. Never used for control."""

import gzip
import json
import math

import numpy as np

from .console_scene import Layout


def load_take(directory):
    recording = directory / "episode.json"
    if recording.exists():
        return json.loads(recording.read_text())
    with gzip.open(directory / "episode.json.gz", "rt") as f:
        return json.load(f)


def clearances(episode):
    """Score after withdrawal using a separate computation on the wrist poses."""
    rack = Layout(episode["seed"], episode["style"])
    if episode.get("rgb"):
        from taku_live.console_scene import domain

        domain(rack, episode["seed"])
    normal = rack.axes[:, 2]
    heights = {}
    for f in episode["frames"]:
        position, rotation = f["poses"]["link6"]
        tip = np.array(position) + np.array(rotation) @ [-0.02852, 0.0, -0.247527]
        heights[f["task"]] = float((tip - rack.origin) @ normal)
    return heights


def grade(episode):
    frames = episode["frames"]
    last = frames[-1]
    scores = last["score"]
    error = abs(math.degrees(scores["dial"]) - episode["angle"])
    level = (scores["level"] / 0.066 + 0.5) * 100
    travel = -min(f["score"]["key"] for f in frames) * 1000
    patch = (0.024 - scores["patch"]) * 1000
    checks = {
        "patch": abs(patch) <= 1.5,
        "level": abs(level - episode["level"]) <= 3,
        "dial": error <= 4.0,
        "key": 7 <= travel <= 10 and abs(scores["key"]) < 0.0005,
    }
    complete = (
        last["skill"] == "retract" and last["task"] == episode["tasks"][-1] and last["gap"] > 0.03
    )
    height = clearances(episode)
    last_by_task = {f["task"]: f for f in frames}
    checks = {
        task: checks[task]
        and task in last_by_task
        and last_by_task[task]["skill"] == "retract"
        and last_by_task[task]["gap"] > 0.030
        and height[task] > 0.065
        for task in episode["tasks"]
    }
    return {
        "seed": episode["seed"],
        "style": episode["style"],
        "steps": len(frames),
        "goal_degrees": episode["angle"],
        "goal_percent": episode["level"],
        "initial_degrees": round(math.degrees(frames[0]["score"]["dial"]), 3),
        "initial_percent": round((frames[0]["score"]["level"] / 0.066 + 0.5) * 100, 3),
        "height_after_retract_mm": {
            k: round(v * 1000, 2)
            for k, v in height.items()
            if last_by_task[k]["skill"] == "retract"
        },
        "patch_shortfall_mm": round(patch, 3),
        "level_percent": round(level, 3),
        "dial_degrees": round(math.degrees(scores["dial"]), 3),
        "dial_error_degrees": round(error, 3),
        "press_mm": round(travel, 3),
        "key_return_mm": round(scores["key"] * 1000, 3),
        "checks": checks,
        "passed": all(checks.values()) and complete,
    }
