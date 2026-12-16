"""Connect a simulated RGB camera and encoders to the visual controller."""

import mujoco as mj
import numpy as np

from .neural import sensor_vector
from .scene import FINGERS
from .vision import Encoders


class Camera:
    """Create, render and close this context on the same thread."""

    def __init__(self, model, size=448):
        self.renderer = mj.Renderer(model, height=size, width=size)

    def capture(self, data):
        self.renderer.update_scene(data, camera="overhead")
        return self.renderer.render()

    def close(self):
        self.renderer.close()


def gripper_width(w):
    a, b = (w.d.joint(n).qpos[0] for n in FINGERS)
    return float(b - a)


def proprioception(w):
    return sensor_vector(w.d.qpos[w.c.q], w.d.qvel[w.c.v], gripper_width(w))


def drive_direct(w, actor):
    status, command = actor.step(proprioception(w))
    if command is not None:
        w.desired = np.clip(command, *w.c.limits.T)
    return status


def read_encoders(w):
    q, dq = w.d.qpos[w.c.q], w.d.qvel[w.c.v]
    # Dedicated FK data contains no current block poses, velocities or contacts.
    fk = w.c.fk
    fk.qpos[w.c.q] = q
    mj.mj_fwdPosition(w.m, fk)
    return Encoders(q, dq, gripper_width(w), w.c.tip(fk))


def drive_visual(w, actor):
    status, command, jaw = actor.step(read_encoders(w))
    if command is not None:
        try:
            q = w.c.solve(command, w.desired[:7])
        except ValueError:
            return "UNREACHABLE"
        w.desired = np.r_[q, w.desired[-1] if jaw is None else jaw]
    return status
