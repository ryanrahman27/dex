"""Gather labeled renders only on the three training fixtures."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mujoco as mj
import numpy as np

from taku_live.instrument_scene import SIZE, TRAIN, Instrument


def collect(job):
    profile, seed, n, root = job
    b = Instrument(profile)
    with mj.Renderer(b.m, SIZE, SIZE) as camera:
        for start in range(0, n, 64):
            batch = []
            for i in range(start, min(start + 64, n)):
                b.reset(seed + i)
                batch.append(b.image(camera, True, noise=2 + i % 7))
            np.savez(
                root / f"{profile}-{start:04}.npz",
                **{k: np.stack(a) for k, a in zip(("rgb", "label", "xy"), zip(*batch))},
            )
    return profile, n


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=Path("runs/instrument-data"))
    p.add_argument("--seed", type=int, default=321000)
    p.add_argument("--count", type=int, default=512)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(3) as pool:
        for result in pool.map(
            collect, [(name, a.seed + i * a.count, a.count, a.out) for i, name in enumerate(TRAIN)]
        ):
            print(result, flush=True)
