"""Supervised initialization for two height-conditioned manipulation policies."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import mujoco as mj
import numpy as np

from taku_live.hanoi import DECODE, ENCODE, ORIGIN, REST, SCHEMA, SPAN, HanoiNet, basis, image_basis
from taku_live.hanoi_scene import TRAIN
from taku_live.sim import World


def ridge(x, y, l2=1e-7):
    x = np.asarray(x)
    return np.linalg.solve(x.T @ x + l2 * np.eye(x.shape[-1]), x.T @ y)


def visual(folder, stats):
    points = {"piece": [], "pad": []}
    total = missed = wrong = 0
    for name in TRAIN:
        with np.load(folder / (name + ".npz")) as f:
            for j, (uv, state, pads, xy, visible) in enumerate(
                zip(*[f[k] for k in ("uv", "state", "pads", "xy", "visible")])
            ):
                total += 1
                if not np.all(np.isfinite(uv)):
                    missed += 1
                    continue
                val = j % 10 == 0
                for i in range(3):
                    level = int(np.sum(state[i + 1 :] == state[i]))
                    wrong += int(val and np.argmin(abs(uv[3:, 1] - uv[i, 1])) != state[i])
                    if visible[i]:
                        points["piece"].append((image_basis(uv[i], level), xy[i], val))
                    points["pad"].append((image_basis(uv[i + 3], 0), pads[i], val))
    stats.update(images=total, missed=missed, wrong_station_validation=wrong)
    params = {}
    for key, rows in points.items():
        x, y, val = map(np.stack, zip(*rows))
        w = ridge(x[~val], y[~val])
        errors = np.linalg.norm(x[val] @ w - y[val], axis=1) * 1000
        stats[key] = {
            "validation": int(val.sum()),
            "p50_p95_mm": np.quantile(errors, [0.5, 0.95]).round(3).tolist(),
        }
        params[key] = w
    return params


def joints(rng, stats):
    w = World()
    q0 = w.c.solve(ORIGIN, w.home)
    points = rng.uniform([0.119, -0.36, 0.654], [0.296, -0.02, 0.794], (7200, 3))
    poses = []
    kept = []
    for x in points:
        try:
            poses.append(w.c.solve(x, w.home))
            kept.append(x)
        except ValueError:
            continue
    stats["joint_examples"] = len(kept)
    stats["teacher_rejected"] = len(points) - len(kept)
    points = np.stack(kept)
    q = np.stack(poses)
    decode = ridge(basis((points - ORIGIN) / SPAN, DECODE), q - q0)
    perturbed = q + rng.normal(0, 0.012, q.shape)

    def actual(q):
        w.d.qpos[w.c.q] = q
        mj.mj_fwdPosition(w.m, w.d)
        return w.tip

    xyz = np.stack([actual(row) for row in perturbed])
    encode = ridge(basis(perturbed - q0, ENCODE), (xyz - ORIGIN) / SPAN)
    test = rng.uniform([0.13, -0.345, 0.66], [0.28, -0.035, 0.782], (800, 3))
    pred = q0 + basis((test - ORIGIN) / SPAN, DECODE) @ decode
    error = np.linalg.norm(np.stack([actual(v) for v in pred]) - test, axis=1) * 1000
    stats["decoder_p50_p95_mm"] = np.quantile(error, [0.5, 0.95]).round(3).tolist()
    return {"q0": q0, "decode": decode, "encode": encode}


def feedback(rng, skill):
    # Fit local incremental actions from noisy goal-directed demonstrations.
    n = 30000
    x = rng.uniform([0.125, -0.352, 0.657], [0.285, -0.029, 0.79], (n, 3))
    goal = rng.uniform([0.224, -0.344, 0.654], [0.284, -0.032, 0.654], (n, 3))
    goal[:, 2] += 0.03 * rng.integers(0, 3, n)
    design = np.column_stack([goal - x, REST - x, np.ones(n)])
    heads = []
    for phase in range(5):
        target = goal.copy()
        target[:, 2] += 0.010 if skill == "lift" else 0.016
        if phase in (0, 3):
            target[:, 2] = REST[2]
        if phase == 4:
            target[:] = REST
        close = (skill == "lift") == (phase >= 2)
        gain = rng.uniform(0.41, 0.61, (n, 1))
        actions = np.column_stack([gain * (target - x), np.full(n, 0.004 if close else 0.033)])
        actions += rng.normal(0, 0.00015, actions.shape)
        heads.append(ridge(design, actions))
    return np.stack(heads)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("runs/hanoi-data"))
    p.add_argument("--out", type=Path, default=Path("runs/hanoi-prior"))
    p.add_argument("--seed", type=int, default=180)
    a = p.parse_args()
    rng = np.random.default_rng(a.seed)
    start = perf_counter()
    stats = {
        "seed": a.seed,
        "engine": mj.mj_versionString(),
        "joint_examples": 7200,
        "feedback_examples_per_phase": 30000,
    }
    params = visual(a.data, stats)
    print(stats, flush=True)
    params.update(joints(rng, stats))
    for name in ("lift", "stack"):
        params[name] = feedback(rng, name)
    a.out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out / "skills.npz", schema=SCHEMA, offset=np.zeros((2, 2)), **params)
    HanoiNet(a.out / "skills.npz")
    stats["seconds"] = round(perf_counter() - start, 2)
    (a.out / "training.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(stats)


if __name__ == "__main__":
    main()
