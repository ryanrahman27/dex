"""Sample rendered training images with independent starts and calibrated labels."""

import argparse
import time
from pathlib import Path

import numpy as np

from taku_live.arm_kinematics import rz
from taku_live.arm_scene import (
    CAM_Z,
    DEPTH,
    DESIGNS,
    FACE_Z,
    GRASP_Z,
    TAN,
    WIDTH,
    Bench,
    finish,
    sample,
)


def collect(design, n, seed, out):
    rng = np.random.default_rng(seed)
    views, centers, close, offsets, angles = [], [], [], [], []
    with Bench(design) as b:
        t = time.monotonic()
        while len(views) < n:
            s = int(rng.integers(0, 100000000))
            xy, p, yaw, start, _ = sample(s)
            try:
                b.initialize(xy, np.deg2rad(start), p, yaw)
            except ValueError:
                continue
            finish(b.m, s)
            cam = b.d.cam("survey")
            ray = cam.xmat.reshape(3, 3).T @ (np.r_[xy, FACE_Z] - cam.xpos)
            label = ray[:2] * [1, -1] * DEPTH / (-ray[2] * WIDTH)
            z = rng.uniform(GRASP_Z - 0.001, GRASP_Z + 0.066)
            delta = rng.uniform(-1, 1, 2) * (0.003 + (z - GRASP_Z) * 0.24)
            az = rng.uniform(-1.35, 1.35)
            jpg = b.image("survey")
            try:
                b.set_pose(np.r_[xy - delta, z], az)
            except ValueError:
                continue
            views.append(jpg)
            centers.append(label)
            close.append(b.image("palm"))
            offsets.append((rz(az)[:2, :2].T @ delta) * [1, -1] / (2 * TAN * (z + CAM_Z - FACE_Z)))
            angles.append(np.deg2rad(start) - az)
            if len(views) % 200 == 0:
                print(design, len(views), round(time.monotonic() - t, 2), flush=True)
        out.mkdir(parents=True, exist_ok=True)
        np.savez(
            out / (design + ".npz"),
            survey=np.stack(views),
            center=np.array(centers),
            palm=np.stack(close),
            delta=np.array(offsets),
            angle=angles,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("design", choices=DESIGNS)
    p.add_argument("--count", type=int, default=2400)
    p.add_argument("--seed", type=int, default=563)
    p.add_argument("--out", type=Path, default=Path("runs/arm"))
    a = p.parse_args()
    collect(a.design, a.count, a.seed, a.out)
