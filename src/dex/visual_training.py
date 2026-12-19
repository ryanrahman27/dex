"""Episodic reinforcement learning for the RGB residual networks (CPU CEM)."""

import atexit
import json
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import mujoco as mj
import numpy as np

from .scene import COLORS, TABLE
from .sensors import Camera, drive_visual
from .sim import World
from .vision import SCHEMA, SIZE, VisualMotion, load_visual

_env = None


def rollout(w, camera, skill, target, params):
    actor = VisualMotion(skill, target, params)
    while True:
        if actor.phase == "observe":
            actor.rgb = camera.capture(w.d)
        status = drive_visual(w, actor)
        if status:
            w.hold()
            return status, actor
        for _ in range(4):
            w.step()


def score(args):
    """Only the reward function reads the true lifted height and final object labels."""
    global _env
    if _env is None:
        world = World()
        _env = world, Camera(world.m)
        atexit.register(_env[1].close)
    w, camera = _env
    skill, params, pick, seeds = args
    returns = []
    successes = 0
    for seed in seeds:
        w.reset(int(seed))
        block = tuple(COLORS)[seed % 3]
        target = block
        if skill == "place":
            result, _ = rollout(w, camera, "pick", block, pick)
            if result != "SUCCESS":
                returns.append(-5.0)
                continue
            target = ("left", "right")[seed % 2]
        result, actor = rollout(w, camera, skill, target, params)
        for _ in range(40):
            w.step()
        xyz = w.pos(block)
        achieved = (
            w.held == block and xyz[2] > TABLE + 0.065
            if skill == "pick"
            else w.location(block) == target and w.held is None
        )
        success = result == "SUCCESS" and achieved
        successes += int(success)
        error = 0.05 if actor.xy is None else min(0.05, np.linalg.norm(xyz[:2] - actor.xy))
        returns.append((5.0 if success else -5.0) - 0.012 * actor.ticks - 35.0 * error)
    return float(np.mean(returns)), successes


def train_visual(out, skill, seed=73, generations=6, population=14, trials=4, workers=4):
    if min(generations, trials, workers) < 1 or population < 4 or seed < 0:
        raise ValueError("Use positive training counts and population >= 4")
    out = Path(out)
    out.mkdir(exist_ok=True, parents=True)
    pick = load_visual(out / "pick.json", "pick") if skill == "place" else None
    rng = np.random.default_rng(seed)
    mean, std = np.zeros(SIZE), np.full(SIZE, 0.42)
    history = []
    # Spawn rather than fork an OpenGL context.
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
        for generation in range(generations):
            seeds = rng.integers(0, 10000, size=trials).tolist()
            params = np.clip(rng.normal(mean, std, (population, SIZE)), -3, 3)
            params[0] = mean
            results = list(pool.map(score, [(skill, p, pick, seeds) for p in params]))
            values = np.array([value for value, _ in results])
            elite = params[np.argsort(values)[-max(2, population // 4) :]]
            mean = 0.25 * mean + 0.75 * elite.mean(axis=0)
            std = np.maximum(0.05, 0.3 * std + 0.7 * elite.std(axis=0))
            history.append(
                {
                    "seeds": seeds,
                    "mean_return": float(values.mean()),
                    "best_return": float(values.max()),
                    "successful_trials": sum(n for _, n in results),
                }
            )
            print(skill, generation + 1, history[-1], flush=True)
    record = {
        "schema": SCHEMA,
        "skill": skill,
        "hz": 25,
        "engine": mj.mj_versionString(),
        "parameters": mean.tolist(),
        "optimizer": "CEM",
        "seed": seed,
        "population": population,
        "history": history,
    }
    (out / f"{skill}.json").write_text(json.dumps(record, indent=2) + "\n")
