"""A 1 kHz MuJoCo world with a 100 Hz bounded reference controller."""

import mujoco as mj
import numpy as np

from .control import OPEN, Controller
from .scene import BINS, COLORS, FINGERS, HALF, TABLE, compile_scene

HOVER = TABLE + 0.092
DT = 0.01


class World:
    def __init__(self, seed=42, model=None):
        self.m = model if model is not None else compile_scene()
        self.d = mj.MjData(self.m)
        self.c = Controller(self.m)
        self.fingers = {self.m.body(n.replace("_joint", "_link")).id for n in FINGERS}
        self.home = self.c.solve([0.225, -0.19, HOVER], [-0.4, -0.65, 0.8, -1.7, -1.6, 0.85, -0.95])
        self.reset(seed)

    def reset(self, seed):
        self.seed = seed
        rng = np.random.default_rng(seed)
        d = self.d
        mj.mj_resetData(self.m, d)
        d.qpos[self.c.q] = self.home
        d.joint(FINGERS[0]).qpos[0] = -OPEN
        d.joint(FINGERS[1]).qpos[0] = OPEN
        self.desired = self.reference = np.r_[self.home, OPEN]
        d.ctrl[self.c.a] = self.reference
        for name, y in zip(COLORS, rng.permutation([-0.30, -0.19, -0.08])):
            xy = rng.uniform(-0.006, 0.006, 2) + [0.181, y]
            d.joint(name).qpos[:] = [*xy, TABLE + HALF + 0.0005, 1, 0, 0, 0]
        mj.mj_step(self.m, d, nstep=180)
        mj.mj_forward(self.m, d)
        self.hold()

    def hold(self):
        self.desired = self.reference = np.r_[self.d.qpos[self.c.q], self.d.ctrl[self.c.a[-1]]]
        self.d.ctrl[self.c.a] = self.reference

    def step(self):
        delta = np.clip(self.desired - self.reference, -0.024, 0.024)
        delta[-1] = np.clip(delta[-1], -0.0017, 0.0017)
        self.reference = np.clip(self.reference + delta, *self.c.limits.T)
        self.d.ctrl[self.c.a] = self.reference
        mj.mj_step(self.m, self.d, nstep=10)
        if not np.isfinite(self.d.qpos).all():
            raise RuntimeError("Nonfinite simulation state")

    @property
    def tip(self):
        return self.c.tip(self.d)

    def pos(self, name):
        return self.d.body(name).xpos.copy()

    def contacts(self, name):
        idx = self.m.body(name).id
        touched = set()
        for contact in self.d.contact:
            bodies = set(self.m.geom_bodyid[contact.geom])
            if idx in bodies:
                touched.update(self.fingers.intersection(bodies))
        return len(touched)

    @property
    def held(self):
        return next((n for n in COLORS if self.contacts(n) == 2), None)

    def location(self, name):
        x, y, z = self.pos(name)
        if self.contacts(name) == 2:
            return "gripper"
        if np.linalg.norm(self.d.joint(name).qvel[:3]) > 0.025:
            return "moving"
        extent = np.abs(self.d.body(name).xmat.reshape(3, 3)) @ np.full(3, HALF)
        for bin_id in BINS:
            bx, by = self.d.geom(bin_id).xpos[:2]
            if (
                abs(x - bx) + extent[0] < 0.060
                and abs(y - by) + extent[1] < 0.084
                and abs(z - TABLE - 0.004 - extent[2]) < 0.002
                and self.contacts(name) == 0
            ):
                return bin_id
        return "table" if abs(z - TABLE - HALF) < 0.002 else "outside"

    def free_slot(self, dest):
        x, y = self.d.geom(dest).xpos[:2]
        for dx in (0.028, -0.028):
            xy = np.array([x + dx, y])
            if all(np.linalg.norm(xy - self.pos(n)[:2]) > 0.048 for n in COLORS if n != self.held):
                return xy
        return None
