"""Three-station stacking workcell. Only setup and scoring have simulator access."""

from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np

from .hanoi import HEIGHT, LEVEL, PADS, PIECES, REST
from .scene import TABLE, box, camera, compile_scene, vec
from .sim import World

PROFILES = {
    "standard": ((0.026, 0.017), (0.040, 0.019), (0.054, 0.021)),
    "slim": ((0.023, 0.015), (0.039, 0.017), (0.055, 0.019)),
    "broad": ((0.028, 0.019), (0.042, 0.021), (0.056, 0.022)),
    "novel": ((0.024, 0.0185), (0.037, 0.0165), (0.052, 0.0205)),
    "heavy": ((0.027, 0.016), (0.041, 0.020), (0.057, 0.023)),
}
TRAIN = ("standard", "slim", "broad")
TEST = ("novel", "heavy")
TINT = np.array([[0.94, 0.095, 0.047], [0.038, 0.76, 0.26], [0.045, 0.29, 0.95]])
SIZE = 160


def scene(profile):
    def customize(world, asset):
        for geom in list(world.findall("geom")):
            if geom.get("name", "").startswith(("left", "right")):
                world.remove(geom)
        for j, name in enumerate(PIECES):
            g = world.find(f"body[@name='{name}']/geom")
            g.set("size", vec((*PROFILES[profile][j], HEIGHT / 2)))
            g.set("mass", str(0.026 + 0.01 * j))
            g.set("solref", ".006 1")
        for i, name in enumerate(PADS):
            b = ET.SubElement(
                world,
                "body",
                name="station_" + name,
                mocap="true",
                pos=vec([0.25, -0.055 - 0.135 * i, 0.0]),
            )
            box(b, name, (0, 0, TABLE + 0.002), (0.078, 0.051, 0.002), ".17 .19 .21")
            box(
                b,
                name + "_mark",
                (0.068, 0, LEVEL + 0.0002),
                (0.005, 0.029, 0.0002),
                ".81 .085 .93",
                contype="0",
                conaffinity="0",
            )
            for sign in (-1, 1):
                box(
                    b,
                    name + str(sign),
                    (0, 0.047 * sign, LEVEL + 0.00015),
                    (0.069, 0.0009, 0.00015),
                    ".56 .55 .51",
                    contype="0",
                    conaffinity="0",
                )
        camera(world, "stack_view", (0.25, -0.19, 2.65), (0.25, -0.19, TABLE), 13.0, (0, 1, 0))
        camera(world, "hanoi_view", (0.802, -0.375, 1.035), (0.258, -0.193, 0.696), 29)

    return compile_scene(customize=customize)


def observe(renderer, d):
    options = mj.MjvOption()
    options.geomgroup[2] = 0
    options.geomgroup[3] = 1
    renderer.update_scene(d, camera="stack_view", scene_option=options)
    renderer.scene.flags[mj.mjtRndFlag.mjRND_SHADOW] = 0
    return renderer.render()


class Bench:
    def __init__(self, profile):
        self.profile = profile
        self.w = World(model=scene(profile))
        self.m = self.w.m
        self.d = self.w.d
        self.camera = self.m.camera("stack_view").pos.copy()
        self.inertia = np.array([self.m.body(n).inertia.copy() for n in PIECES])
        self.masses = np.array([self.m.body(n).mass[0] for n in PIECES])
        self.home = self.w.c.solve(REST, self.w.home)
        self.left = np.array([self.m.body("station_" + n).mocapid[0] for n in PADS])

    def reset(self, seed, state=(0, 0, 0), *, jitter=True):
        if len(state) != 3 or any(i not in range(3) for i in state):
            raise ValueError("Expected three station indices")
        r = np.random.default_rng(seed)
        w, m, d = self.w, self.m, self.d
        mj.mj_resetData(m, d)
        w.seed = seed
        pads = np.column_stack(
            [r.uniform(0.239, 0.271, 3), [-0.057, -0.19, -0.323] + r.uniform(-0.009, 0.009, 3)]
        )
        d.mocap_pos[self.left, :2] = pads
        m.geom("worktop").rgba[:3] = r.uniform(0.21, 0.69) * r.uniform(0.94, 1.04, 3)
        m.light_diffuse[:] = r.uniform(0.39, 0.79)
        m.camera("stack_view").pos[:] = self.camera + r.uniform(-0.002, 0.002, 3)
        for i, name in enumerate(PIECES):
            scale = r.uniform(0.77, 1.23) * (1.22 if self.profile == "heavy" else 1.0)
            m.body(name).mass[0] = self.masses[i] * scale
            m.body(name).inertia[:] = self.inertia[i] * scale
            g = m.geom(name)
            g.friction[0] = r.uniform(0.76, 1.35)
            g.rgba[:3] = np.clip(TINT[i] * r.uniform(0.78, 1.12, 3), 0.01, 0.98)
            level = state[i + 1 :].count(state[i])
            z = LEVEL + (level + 0.5) * HEIGHT + 0.0001 * (level + 1)
            angle = r.uniform(-0.042, 0.042)
            xy = pads[state[i]] + r.uniform(-0.0025, 0.0025, 2)
            d.joint(name).qpos[:] = [*xy, z, np.cos(angle / 2), 0, 0, np.sin(angle / 2)]
        mj.mj_setConst(m, w.c.fk)
        d.qpos[w.c.q] = (
            w.c.solve(REST + r.uniform([-0.007, -0.006, -0.003], [0.007, 0.006, 0.003]), self.home)
            if jitter
            else self.home
        )
        from .scene import FINGERS

        for n, sign in zip(FINGERS, (-1, 1)):
            d.joint(n).qpos[0] = sign * 0.033
        d.ctrl[w.c.a] = np.r_[d.qpos[w.c.q], 0.033]
        w.hold()
        mj.mj_step(m, d, nstep=140)
        mj.mj_forward(m, d)
        return pads

    def grade(self, state, held=None):
        """Validate every body, support contact, stability and gripper occupancy."""
        w = self.w
        support = {
            tuple(sorted((self.m.geom(c.geom[0]).name, self.m.geom(c.geom[1]).name)))
            for c in self.d.contact
        }
        for i, name in enumerate(PIECES):
            if i == held:
                if w.contacts(name) != 2 or w.pos(name)[2] < 0.754:
                    return False
                continue
            col = state[i]
            below = [j for j in range(i + 1, 3) if state[j] == col and j != held]
            under = PIECES[below[0]] if below else PADS[col]
            if tuple(sorted((name, under))) not in support or w.contacts(name) != 0:
                return False
            v = self.d.joint(name).qvel
            p = w.pos(name)
            if np.linalg.norm(v[:3]) > 0.018 or np.linalg.norm(v[3:]) > 0.4:
                return False
            if (
                abs(p[2] - LEVEL - (len(below) + 0.5) * HEIGHT) > 0.002
                or self.d.body(name).xmat[8] < 0.995
            ):
                return False
            if np.linalg.norm(p[:2] - self.d.geom(PADS[col]).xpos[:2]) > 0.014:
                return False
        return True
