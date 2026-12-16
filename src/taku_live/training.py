"""Episodic policy search with the cross-entropy method, using real contact rollouts."""

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mujoco as mj
import numpy as np

from .policy import EXPERT, HIGH, LOW, SCHEMA, Motion, load_policy
from .scene import COLORS, TABLE
from .sim import World

_env = None


def rollout(w, skill, target, params):
    policy = Motion(w, skill, target, params)
    while True:
        result = policy.update(w)
        if result:
            w.hold()
            return result, policy
        for _ in range(4):
            w.step()


def score(args):
    global _env
    skill, params, pretrained, seeds = args
    if _env is None:
        _env = World()
    w = _env
    rewards = []
    successes = 0
    for seed in seeds:
        w.reset(int(seed))
        obj = list(COLORS)[seed % 3]
        target = obj
        if skill == "place":
            code, _ = rollout(w, "pick", obj, pretrained)
            if code != "SUCCESS":
                rewards.append(-2.0)
                continue
            target = ("left", "right")[seed % 2]
        code, p = rollout(w, skill, target, params)
        # Score delayed retention or release, independently of the policy's phase.
        for _ in range(40):
            w.step()
        pos = w.pos(obj)
        error = np.linalg.norm(pos[:2] - p.xy)
        if skill == "pick":
            achieved = w.held == obj and pos[2] > TABLE + 0.065
            progress = np.clip((pos[2] - TABLE - 0.021) / 0.08, 0.0, 1.0) + 0.25 * w.contacts(obj)
        else:
            achieved = w.location(obj) == target
            progress = np.exp(-error / 0.04) + 0.5 * (w.held is None)
        success = bool(achieved and code == "SUCCESS")
        rewards.append(5.0 * success + progress - 35.0 * min(error, 0.05) - 0.012 * p.ticks)
        successes += success
    return float(np.mean(rewards)), successes


def train(out, skill, seed=73, generations=6, population=14, trials=4, workers=4):
    if min(generations, trials, workers) < 1 or population < 4 or seed < 0:
        raise ValueError("Use positive training counts and population >= 4")
    out = Path(out)
    out.mkdir(exist_ok=True, parents=True)
    pick = load_policy(out / "pick.json", "pick") if skill == "place" else EXPERT
    rng = np.random.default_rng(seed)
    mean = np.zeros(len(LOW))
    std = np.full_like(mean, 0.72)
    history = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for generation in range(generations):
            # Everyone in a generation faces identical reset conditions.
            seeds = rng.integers(0, 10000, trials).tolist()
            z = np.clip(rng.normal(mean, std, (population, len(mean))), -1.0, 1.0)
            z[0] = mean
            params = LOW + (z + 1) * 0.5 * (HIGH - LOW)
            results = list(pool.map(score, [(skill, p, pick, seeds) for p in params]))
            returns = np.array([r[0] for r in results])
            elite = z[np.argsort(returns)[-max(2, population // 4) :]]
            mean = 0.25 * mean + 0.75 * elite.mean(axis=0)
            std = np.maximum(0.065, 0.35 * std + 0.65 * elite.std(axis=0))
            history.append(
                {
                    "seeds": seeds,
                    "mean_return": round(float(returns.mean()), 5),
                    "best_return": round(float(returns.max()), 5),
                    "successful_trials": sum(r[1] for r in results),
                }
            )
            print(skill, generation + 1, history[-1], flush=True)
    policy = {
        "schema": SCHEMA,
        "skill": skill,
        "hz": 25,
        "engine": mj.mj_versionString(),
        "parameters": (LOW + (mean + 1) * 0.5 * (HIGH - LOW)).tolist(),
        "optimizer": "CEM",
        "seed": seed,
        "population": population,
        "history": history,
    }
    (out / f"{skill}.json").write_text(json.dumps(policy, indent=2) + "\n")


def train_both(out, **kwargs):
    for skill in ("pick", "place"):
        train(out, skill, **kwargs)
