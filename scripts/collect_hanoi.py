"""Collect appearance-randomized RGB examples. Labels only enter offline training."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mujoco as mj
import numpy as np

from taku_live.hanoi import PIECES, features, top
from taku_live.hanoi_scene import SIZE, TRAIN, Bench, observe


def collect(job):
    name, seed, count, folder = job
    b = Bench(name)
    data = []
    with mj.Renderer(b.m, height=SIZE, width=SIZE) as r:
        for i in range(count):
            rng = np.random.default_rng(seed + i)
            state = tuple(rng.integers(3, size=3)) if i % 3 else (i // 3 % 3,) * 3
            pads = b.reset(seed + i, state)
            xy = np.stack([b.w.pos(n)[:2] for n in PIECES])
            rgb = observe(r, b.d)
            data.append(
                (features(rgb), state, pads, xy, [top(state, j) == k for k, j in enumerate(state)])
            )
    np.savez_compressed(
        folder / (name + ".npz"),
        **{
            key: np.stack(v) for key, v in zip(("uv", "state", "pads", "xy", "visible"), zip(*data))
        },
    )
    return name, count, int(np.isnan(np.stack([x[0] for x in data])).any(axis=(1, 2)).sum())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=Path("runs/hanoi-data"))
    p.add_argument("--count", type=int, default=640)
    p.add_argument("--seed", type=int, default=120000)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=3) as pool:
        for row in pool.map(
            collect,
            [
                (name, args.seed + i * args.count, args.count, args.out)
                for i, name in enumerate(TRAIN)
            ],
        ):
            print(row, flush=True)
