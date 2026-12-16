"""Collect aligned RGB pairs and supervision in isolated MuJoCo processes."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import mujoco as mj
import numpy as np

from taku_live.eyes import capture
from taku_live.servo import SIZE
from taku_live.workcells import TRAIN, Workcell


def collect(job):
    profile, seed, count, out = job
    cell = Workcell(profile)
    w = cell.w
    rng = np.random.default_rng(seed)
    data = []
    with mj.Renderer(w.m, height=SIZE, width=SIZE) as renderer:
        for j in range(count):
            trial = cell.reset(seed + j)
            p = w.pos(trial.body)[:2]
            if j % 4:
                radius = 0.05 if j % 4 == 1 else 0.019
                xyz = np.r_[p + rng.uniform(-radius, radius, 2), rng.uniform(0.663, 0.762)]
                w.d.qpos[w.c.q] = w.c.solve(xyz, w.home)
                mj.mj_forward(w.m, w.d)
            rgb, mask = capture(renderer, w.d, label_id=w.m.geom(trial.body).id)
            data.append((rgb, mask, w.tip.copy(), p.copy(), trial.goal))
    file = out / f"{profile}-{seed}.npz"
    np.savez_compressed(
        file,
        **{k: np.stack(v) for k, v in zip(("rgb", "mask", "tip", "target", "goal"), zip(*data))},
    )
    return {"profile": profile, "seed": seed, "count": count, "file": file.name}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--count", type=int, default=650, help="Camera pairs per profile")
    parser.add_argument("--seed", type=int, default=12000)
    parser.add_argument("--out", type=Path, default=Path("runs/pick-data"))
    args = parser.parse_args()
    if args.workers < 1 or args.count < 1 or args.seed < 0:
        parser.error("Invalid collection settings")
    args.out.mkdir(exist_ok=True, parents=True)
    jobs = [(p, args.seed + i * args.count, args.count, args.out) for i, p in enumerate(TRAIN)]
    start = perf_counter()
    with ProcessPoolExecutor(max_workers=min(len(jobs), args.workers)) as pool:
        rows = list(pool.map(collect, jobs))
    report = {
        "engine": mj.mj_versionString(),
        "workers": min(len(jobs), args.workers),
        "elapsed_s": round(perf_counter() - start, 3),
        "shards": rows,
    }
    print(report)
    (args.out / "manifest.json").write_text(json.dumps(report, indent=2) + "\n")
