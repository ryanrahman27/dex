"""Simulator and evaluator layout in metres. Moving axes are local to the panel."""

import numpy as np

from .joint_policy import rz
from .joint_vision import Lens, frame, unit

CENTERS = {
    "dial": (-0.066, 0.084),
    "key": (0.066, 0.084),
    "patch": (-0.066, -0.084),
    "level": (0.066, -0.084),
}
TRAVEL = {"patch": 0.048, "level": 0.066}
FINISHES = {
    "studio": (0.022, 0.015, 0.021, "brass", "ivory"),
    "night": (0.0205, 0.019, 0.016, "steel", "coral"),
    "field": (0.025, 0.013, 0.024, "ivory", "navy"),
    "prototype": (0.018, 0.020, 0.014, "coral", "steel"),
    "loft": (0.023, 0.017, 0.019, "ivory", "steel"),
    "gallery": (0.019, 0.014, 0.022, "steel", "ivory"),
}


class Layout:
    def __init__(self, seed, style):
        self.style = style
        rng = np.random.default_rng(seed + 539)
        self.origin = np.array([0.26, -0.202, 0.65]) + rng.uniform(
            [-0.009, -0.009, 0.024], [0.009, 0.009, 0.036]
        )
        self.axes = frame(np.r_[rng.uniform(-0.046, 0.046, 2), 1])
        self.centers = {k: np.array(v) for k, v in CENTERS.items()}
        for k in ("dial", "key"):
            self.centers[k] += rng.uniform(-0.005, 0.005, 2)
        self.centers["level"][0] += rng.uniform(-0.002, 0.002)
        self.initial = {
            "patch": -0.024,
            "level": rng.uniform(-0.029, 0.029),
            "dial": rng.uniform(-1.13, 1.13),
            "key": 0.0,
        }
        self.drag = rng.uniform(1.35, 3.25)
        self.friction = rng.uniform(0.72, 1.24)
        self.mass = rng.uniform(0.048, 0.092)
        self.lenses = []
        for xyz in ([0.34, -0.21, 1.90], [1.01, -0.24, 1.88], [0.58, -0.98, 1.86]):
            pos = np.array(xyz) + rng.uniform(-0.061, 0.061, 3)
            focus = self.origin + [0, 0, 0.04] + rng.uniform(-0.008, 0.008, 3)
            z = unit(pos - focus)
            x = unit(np.cross([0, 1, 0], z))
            rot = np.column_stack([x, np.cross(z, x), z]) @ rz(rng.uniform(-0.085, 0.085))
            tan = rng.uniform(0.223, 0.243) / np.linalg.norm(pos - focus)
            self.lenses.append(Lens(pos, rot, tan))


def domain(layout, seed):
    rng = np.random.default_rng(seed + 7242)
    layout.origin = np.array([0.26, -0.202, 0.683]) + rng.uniform(
        [-0.018, -0.018, -0.006], [0.018, 0.018, 0.008]
    )
    layout.axes = frame(np.r_[rng.uniform(-0.045, 0.045, 2), 1]) @ rz(rng.uniform(-0.077, 0.077))
    layout.centers["patch"] += rng.uniform(-0.003, 0.003, 2)
    layout.centers["level"] += rng.uniform(-0.003, 0.003, 2)
    layout.drag = rng.uniform(1.1, 3.8)
    layout.mass = rng.uniform(0.042, 0.1)
    layout.friction = rng.uniform(0.64, 1.38)
