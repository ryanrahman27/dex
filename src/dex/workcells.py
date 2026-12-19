"""Procedural pick workcells. Simulator labels are restricted to training and grading."""

import xml.etree.ElementTree as ET
from dataclasses import dataclass

import mujoco as mj
import numpy as np

from .scene import COLORS, TABLE, compile_scene, vec
from .sim import World

TRAIN = ("blocks", "round", "mixed")
HELD_OUT = ("slender", "wide")
# Each entry describes the collision shape and half dimensions, in millimeters.
PROFILES = {
    "blocks": (("box", 18, 19, 21), ("box", 21, 20, 20), ("box", 19, 17, 22)),
    "round": (("cylinder", 18, 18, 22), ("cylinder", 21, 21, 20), ("cylinder", 19, 19, 19)),
    "mixed": (("box", 22, 18, 19), ("cylinder", 17, 17, 22), ("box", 19, 21, 23)),
    "slender": (("box", 16, 18, 24), ("cylinder", 16, 16, 23), ("box", 20, 16, 20)),
    "wide": (("cylinder", 22, 22, 21), ("box", 22, 21, 19), ("cylinder", 20, 20, 24)),
    "faceted": (("hexagon", 21, 21, 20), ("octagon", 22, 19, 23), ("pentagon", 21, 20, 21)),
}
SIDES = {"pentagon": 5, "hexagon": 6, "octagon": 8}
PALETTE = np.array([[0.045, 0.26, 0.91], [0.035, 0.77, 0.32], [0.92, 0.08, 0.045]])
NOVEL = np.array([[0.62, 0.06, 0.87], [0.41, 0.87, 0.03], [0.94, 0.04, 0.27]])


@dataclass(frozen=True)
class Trial:
    seed: int
    profile: str
    body: str
    goal: np.ndarray
    start: np.ndarray
    half_height: float


class Workcell:
    """Each worker owns a compiled model. Episode randomization never edits a shared model."""

    def __init__(self, profile, *, movable=False):
        self.profile = profile
        specs = PROFILES[profile]

        def customize(world, asset):
            for j, (name, spec) in enumerate(zip(COLORS, specs)):
                kind, x, y, z = spec
                g = world.find(f"body[@name='{name}']/geom")
                if kind in SIDES:
                    # Convex collision hulls and rendered surfaces share vertices.
                    n = SIDES[kind]
                    angles = (np.arange(n) + 0.5) * 2 * np.pi / n
                    vertices = np.array(
                        [[x * np.cos(a), y * np.sin(a), h] for h in (-z, z) for a in angles]
                    )
                    ET.SubElement(asset, "mesh", name=kind, vertex=vec(vertices.ravel() * 0.001))
                    g.attrib.pop("size")
                    g.set("type", "mesh")
                    g.set("mesh", kind)
                else:
                    dims = [x, z] if kind == "cylinder" else [x, y, z]
                    g.set("type", kind)
                    g.set("size", vec(np.array(dims) * 0.001))
                g.set("mass", str([0.038, 0.052, 0.044][j]))

        self.w = World(model=compile_scene(customize=customize, movable=movable))
        self.camera = self.w.m.camera("servo").pos.copy()
        self.nominal = np.asarray([self.w.m.body(n).mass[0] for n in COLORS])
        self.inertia = np.stack([self.w.m.body(n).inertia for n in COLORS])

    def reset(self, seed, novel=False):
        w = self.w
        rng = np.random.default_rng(seed)
        # Reset the physical parameters before the initial settle. Otherwise
        # seed replay can depend on the previous trial on this worker.
        for i, name in enumerate(COLORS):
            w.m.body(name).mass[0] = self.nominal[i]
            w.m.body(name).inertia[:] = self.inertia[i]
            w.m.geom(name).friction[0] = 1.0
        mj.mj_setConst(w.m, w.c.fk)
        w.reset(seed)
        colors = (NOVEL if novel else PALETTE)[rng.permutation(3)]
        self.prompts = dict(zip(COLORS, colors.copy()))
        for _ in range(1000):
            points = rng.uniform([0.147, -0.335], [0.209, -0.045], (3, 2))
            if np.min(np.linalg.norm(points - np.roll(points, 1, axis=0), axis=1)) > 0.086:
                break
        else:
            raise ValueError(f"No free start for seed {seed}")
        for i, name in enumerate(COLORS):
            xy = points[i]
            theta = rng.uniform(-0.13, 0.13)
            h = PROFILES[self.profile][i][-1] * 0.001
            w.d.joint(name).qpos[:] = [
                *xy,
                TABLE + h + 0.0002,
                np.cos(theta / 2),
                0,
                0,
                np.sin(theta / 2),
            ]
            w.d.joint(name).qvel[:] = 0
            g = w.m.geom(name)
            g.rgba[:3] = np.clip(colors[i] * rng.uniform(0.82, 1.13, 3), 0.018, 0.98)
            g.friction[0] = rng.uniform(0.72, 1.35)
            body = w.m.body(name)
            mass = self.nominal[i] * rng.uniform(0.8, 1.25)
            body.inertia[:] = self.inertia[i] * (mass / self.nominal[i])
            body.mass[0] = mass
        w.m.geom("worktop").rgba[:3] = rng.uniform(0.32, 0.79) * rng.uniform(0.92, 1.05, 3)
        w.m.light_diffuse[:] = rng.uniform(0.42, 0.8)
        w.m.camera("servo").pos[:] = self.camera + rng.uniform(-0.003, 0.003, 3)
        mj.mj_setConst(w.m, w.c.fk)
        xyz = rng.uniform([0.153, -0.31, 0.738], [0.273, -0.065, 0.765])
        w.d.qpos[w.c.q] = w.c.solve(xyz, w.home)
        w.d.qvel[:] = 0
        w.d.qacc_warmstart[:] = 0
        w.hold()
        mj.mj_step(w.m, w.d, nstep=60)
        mj.mj_forward(w.m, w.d)
        i = int(rng.integers(3))
        name = tuple(COLORS)[i]
        # Pass a reference swatch before appearance jitter, never a position or mask.
        return Trial(
            seed, self.profile, name, colors[i], xyz, PROFILES[self.profile][i][-1] * 0.001
        )
