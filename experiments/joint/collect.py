"""Fit the survey heatmap to camera and fixture pose variation."""

import argparse
from pathlib import Path

import numpy as np

from taku_live.joint_scene import Station


def collect(a):
    starts = np.load(a.out / "starts.npz")["q"]
    views, targets = [], []
    with Station(a.design) as b:
        for i in range(a.count):
            b.reset(a.seed + i, starts)
            base = b.d.body("panel")
            top = base.xpos + base.xmat.reshape(3, 3)[:, 2] * 0.05635
            targets.append(b.lens.project(top))
            views.append(b.image("survey"))
            if i % 200 == 0:
                print(i, flush=True)
    np.savez(a.out / (a.design + ".npz"), survey=np.stack(views), center=np.stack(targets))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("design", choices=("graphite", "brass", "ceramic"))
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--count", type=int, default=2200)
    p.add_argument("--out", type=Path, default=Path("runs/joint"))
    collect(p.parse_args())
