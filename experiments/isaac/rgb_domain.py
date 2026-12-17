"""Randomization and RGB camera mounting live on the simulator side of the boundary."""

import numpy as np

from taku_live.joint_policy import rz
from taku_live.joint_vision import Lens, unit

TASKS = ("patch", "level", "dial", "key")
TRAIN = ("studio", "night", "field")
TEST = ("prototype", "loft", "gallery")


def survey(rng):
    p = np.array([0.43, -0.24, 1.72]) + rng.uniform([-0.11, -0.13, -0.15], [0.11, 0.13, 0.15])
    aim = np.array([0.26, -0.202, 0.733]) + rng.uniform(-0.007, 0.007, 3)
    z = unit(p - aim)
    x = unit(np.cross([0, 1, 0], z))
    return Lens(
        p,
        np.column_stack([x, np.cross(z, x), z]) @ rz(rng.uniform(-0.094, 0.094)),
        rng.uniform(0.219, 0.252) / np.linalg.norm(p - aim),
    )


def mount(rng):
    return Lens(
        rng.uniform([-0.0011, -0.0011, 0.064], [0.0011, 0.0011, 0.067]),
        rz(rng.uniform(-0.036, 0.036)),
        rng.uniform(1.13, 1.19),
    )


def vary(stage, rng, style):
    from pxr import UsdShade
    from stage import COLORS, xyz

    for name in ("Window", "Rim", "Bounce", "Sky"):
        light = stage.s.GetPrimAtPath("/World/" + name)
        light.GetAttribute("inputs:intensity").Set(
            float(
                rng.uniform(0.56, 1.41)
                * {"Window": 4000, "Rim": 6000, "Bounce": 2600, "Sky": 600}[name]
            )
        )
        light.GetAttribute("inputs:color").Set(xyz(rng.uniform(0.59, 1, 3)))
    for name in (
        "slate",
        "navy",
        "wood",
        "charcoal",
        "graphite",
        "brass",
        "ivory",
        "coral",
        "steel",
        "wall",
        "ink",
    ):
        if name not in stage.looks:
            continue
        m = UsdShade.Shader(stage.s.GetPrimAtPath("/World/Looks/" + name + "/Surface"))
        c = (np.frombuffer(bytes.fromhex(COLORS[name]), dtype=np.uint8) / 255.0) ** 2.2
        if name in ("slate", "navy", "charcoal", "wood", "wall"):
            c = rng.uniform(0.2, 1, 3) * 10 ** rng.uniform(-1.97, -0.6)
        elif name in ("ivory", "brass", "coral", "steel"):
            c = rng.uniform(0.22, 1, 3) * rng.uniform(0.44, 1.0)
        else:
            c = c * rng.uniform(0.46, 1.75, 3)
        m.GetInput("diffuseColor").Set(xyz(c))
        m.GetInput("roughness").Set(float(rng.uniform(0.21, 0.66)))
        if name in ("brass", "steel", "ivory", "coral"):
            m.GetInput("metallic").Set(float(rng.uniform(0.02, 0.88)))
