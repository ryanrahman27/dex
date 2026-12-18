"""Simulator-side modular deck. No dependency from the controller on this file."""

import numpy as np

from taku_live.console_performance import PANEL, PARTS, SLIDE
from taku_live.joint_policy import rz
from taku_live.joint_vision import Lens, unit

RES = (576, 384)
WING = 0.050


def arrange(layout, seed, *, wide=False):
    rng = np.random.default_rng(seed + 19313)
    layout.modular = True
    layout.wing = WING if wide else 0.0
    layout.origin = np.array([PANEL[0], 0.0, PANEL[2]]) + rng.uniform(-1, 1, 3) * [
        0.024,
        0.026,
        0.004,
    ]
    layout.axes = rz(rng.uniform(-0.125, 0.125))
    layout.centers = {key: np.array(v) for key, v in PARTS.items()}
    layout.initial = dict.fromkeys(PARTS, 0.0)
    layout.initial["cross"] = -SLIDE
    layout.friction = rng.uniform(0.80, 1.27)
    sizes = np.random.default_rng(seed + 73358)
    layout.sizes = {k: sizes.uniform(0.92, 1.08) for k in PARTS}
    for side, sign in zip("AB", [-1, 1]):
        pads = ["cue" + side, "play" + side, "loop" + side]
        # Independent order on each deck, with rail and spindle jitter.
        for key, y in zip(pads, rng.permutation([0.103, 0.165, 0.227])):
            layout.centers[key] = np.array(
                [-0.096 + rng.uniform(-0.009, 0.006), sign * y + rng.uniform(-0.003, 0.003)]
            )
        layout.centers["jog" + side] += rng.uniform(-0.006, 0.006, 2)
        # Keep the 9 mm switch stem outside the moving 69 mm platter.
        layout.centers["sync" + side][0] += 0.006
        layout.centers["pitch" + side] += rng.uniform(-0.008, 0.008, 2)
        layout.centers["filter" + side] += rng.uniform(-0.006, 0.006, 2)
    layout.centers["cross"] += rng.uniform(-0.006, 0.006, 2)
    # Move complete channels as units. Preserve local clearances, switch order
    # and jitter. The central fader stays on the mixer.
    for key, xy in layout.centers.items():
        if key != "cross":
            xy[1] += layout.wing if key.endswith("B") else -layout.wing
    return layout


def overhead(seed):
    rng = np.random.default_rng(90777 + seed)
    p = np.array([0.62, 0, 1.65]) + rng.uniform(-1, 1, 3) * [0.061, 0.049, 0.066]
    aim = np.array([0.25, 0, 0.732]) + rng.uniform(-0.002, 0.002, 3)
    z = unit(p - aim)
    x = unit(np.cross([-1.0, 0.0, 0.0], z))
    rot = np.column_stack([x, np.cross(z, x), z]) @ rz(rng.uniform(-0.012, 0.012))
    return Lens(p, rot, rng.uniform(0.231, 0.239) / np.linalg.norm(p - aim))


def park(arm, brain, seed):
    rng = np.random.default_rng(3981 + seed)
    for i in rng.permutation(len(brain.starts)):
        q = brain.starts[i].astype(float) + rng.uniform(-0.009, 0.009, 7)
        p, _ = arm.pose(q)
        if p[2] > 0.78 and p[1] < -0.313 and p[0] < 0.235:
            return q
    raise ValueError("No outboard starting posture")


def camera_noise(im, rng):
    return np.clip(im.astype(float) + rng.normal(0.0, rng.uniform(1, 4), im.shape), 0, 255).astype(
        np.uint8
    )
