"""Movable test fixtures, independent of the controller's visual measurements."""

import mujoco as mj
import numpy as np

from .scene import BINS, TABLE, compile_scene
from .sim import World


class SlidingWorld(World):
    """Live demonstration fixture. Each tray moves once during its first transfer."""

    def __init__(self, seed):
        super().__init__(seed, model=compile_scene(movable=True))

    def reset(self, seed):
        super().reset(seed)
        self.layout = centers(seed + 2031, swap=False)
        self.moves = {}
        for i, (name, xy) in enumerate(self.layout.items()):
            xy[0] = 0.304 if (i + seed) % 2 == 0 else 0.358
            self.moves[name] = 0.358 if xy[0] < 0.33 else 0.304
        arrange(self, self.layout)

    def advance(self, name, tick):
        if name not in self.moves or tick < 12:
            return
        xy = self.layout[name].copy()
        xy[0] += (self.moves[name] - xy[0]) * min(1, (tick - 11) / 40)
        set_center(self, name, xy)
        if tick >= 51:
            self.moves.pop(name)

    def stop(self, name):
        # A cancellation freezes even a partially completed slide.
        self.moves.pop(name, None)


def centers(seed, *, swap=None):
    """Sample two non-overlapping tray centers inside the reachable work surface."""
    rng = np.random.default_rng(seed)
    xy = rng.uniform([0.303, -0.106], [0.363, -0.052], (2, 2))
    xy[1, 1] = rng.uniform(-0.328, -0.274)
    if xy[0, 1] - xy[1, 1] < 0.18:
        xy[0, 1] += 0.008
        xy[1, 1] -= 0.008
    if swap is None:
        swap = rng.random() < 0.5
    if swap:
        xy = xy[::-1]
    return {k: v.copy() for k, v in zip(BINS, xy)}


def set_center(w, name, xy):
    idx = w.m.body(name + "_tray").mocapid[0]
    if idx < 0:
        raise ValueError("Expected a kinematic tray")
    w.d.mocap_pos[idx, :2] = xy


def arrange(w, layout):
    for name, xy in layout.items():
        set_center(w, name, xy)
    mj.mj_forward(w.m, w.d)


def contained(w, body, tray):
    """Require the entire collision shape inside the rim, settled on the tray floor."""
    g = w.m.geom(body)
    pos = w.d.geom(body).xpos
    center = w.d.geom(tray).xpos
    rot = w.d.geom(body).xmat.reshape(3, 3)
    if g.type[0] == mj.mjtGeom.mjGEOM_MESH:
        mesh = g.dataid[0]
        start = w.m.mesh_vertadr[mesh]
        verts = w.m.mesh_vert[start : start + w.m.mesh_vertnum[mesh]] @ rot.T + pos
        inside = np.all(abs(verts[:, :2] - center[:2]) < [0.060, 0.084])
        bottom = verts[:, 2].min()
    elif g.type[0] == mj.mjtGeom.mjGEOM_CYLINDER:
        extent = g.size[0] * np.linalg.norm(rot[:, :2], axis=1) + g.size[1] * abs(rot[:, 2])
    elif g.type[0] == mj.mjtGeom.mjGEOM_BOX:
        extent = abs(rot) @ g.size
    else:
        raise ValueError("Unsupported collision geometry")
    if g.type[0] != mj.mjtGeom.mjGEOM_MESH:
        inside = np.all(abs(pos[:2] - center[:2]) + extent[:2] < [0.060, 0.084])
        bottom = pos[2] - extent[2]
    velocity = w.d.joint(body).qvel
    return bool(
        inside
        and abs(bottom - TABLE - 0.004) < 0.002
        and np.linalg.norm(velocity[:3]) < 0.025
        and np.linalg.norm(velocity[3:]) < 0.5
        and w.contacts(body) == 0
    )
