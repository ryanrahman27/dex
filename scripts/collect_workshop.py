"""Render the training split. Segmentation IDs and world positions never enter deployment."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mujoco as mj
import numpy as np

from taku_live.workshop_scene import SIZE, TRAIN, Workshop, observe


def collect(job):
    profile, seed, count, root = job
    b = Workshop(profile)
    with mj.Renderer(b.m, height=SIZE, width=SIZE) as camera:
        for begin in range(0, count, 96):
            images = []
            for k in range(begin, min(begin + 96, count)):
                r = np.random.default_rng(seed + k)
                number = int(r.integers(0, 4))
                order = list(map(int, r.permutation(3)))
                slots = list(map(int, r.permutation(3)))
                installed = dict(zip(order[:number], slots))
                opened = float(r.choice([0.0, 1.0, 1.0, r.uniform(0.05, 0.96)]))
                b.reset(seed + k, opened, installed)
                rgb, seg = observe(camera, b.d, True)
                mask = np.array([0, 1, 2, 3, 4, 0, 0, 5], np.uint8)[b.groups[seg]]
                xy = b.targets()[[0, 1, 2, 3, 10]]
                visible = np.array(
                    [i in installed or opened > 0.96 for i in range(3)] + [True, True]
                )
                images.append((rgb, mask, xy, visible))
            np.savez_compressed(
                root / f"{profile}-{begin:04}.npz",
                **{k: np.stack(v) for k, v in zip(("rgb", "mask", "xy", "visible"), zip(*images))},
            )
    return profile, count


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=220000)
    p.add_argument("--count", type=int, default=768)
    p.add_argument("--out", type=Path, default=Path("runs/workshop-data"))
    a = p.parse_args()
    a.out.mkdir(exist_ok=True, parents=True)
    with ProcessPoolExecutor(3) as pool:
        for v in pool.map(
            collect, [(f, a.seed + i * a.count, a.count, a.out) for i, f in enumerate(TRAIN)]
        ):
            print(v, flush=True)
