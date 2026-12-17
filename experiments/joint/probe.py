"""Check visual pose accuracy on the variable-height bench."""

import argparse
from pathlib import Path

import numpy as np

from taku_live.joint_scene import Station
from taku_live.joint_vision import reconstruct
from taku_live.rotary import WEIGHTS, Locator


def probe(a):
    path = Path("runs/joint/survey.npz")
    model = Locator(path if path.exists() else WEIGHTS.with_name("survey.npz"))
    starts = np.load(Path("runs/joint/starts.npz"))["q"]
    with Station(a.design) as b:
        for s in range(a.seed, a.seed + a.count):
            rng = np.random.default_rng(s)
            b.reset(s, starts)
            rgb = b.image("survey")
            img = np.clip(rgb + rng.normal(0, 8, rgb.shape), 0, 255).astype(np.float32)
            center = model(img.mean(2).reshape(96, 2, 96, 2).mean((1, 3)) / 255) / 96
            depth = b.range_image(rng, 8)
            r = b.d.body("panel").xmat.reshape(3, 3)
            target = b.d.body("panel").xpos + r[:, 2] * 0.05635
            baseline = np.linalg.norm(b.lens.project(target) - center) * 470
            try:
                face = reconstruct(depth, b.lens, center)
                delta = (face.top - target) * 1000
                tilt = np.rad2deg(np.arccos(np.clip(face.axes[:, 2] @ r[:, 2], -1, 1)))
                print(
                    s,
                    round(baseline, 2),
                    round(np.linalg.norm(delta), 3),
                    round(tilt, 3),
                    round(face.radius * 1000, 2),
                    *delta.round(3),
                )
            except ValueError as exc:
                print(s, round(baseline, 2), "fail", exc)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("design")
    p.add_argument("--seed", type=int, default=1130)
    p.add_argument("--count", type=int, default=80)
    probe(p.parse_args())
