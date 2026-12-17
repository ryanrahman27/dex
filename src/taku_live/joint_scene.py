"""Randomized full-arm resets, cameras, and direct position drives."""

import math

import mujoco as mj
import numpy as np

from .arm_kinematics import rz
from .arm_scene import CENTER, OPEN, Bench, finish, sample
from .joint_vision import Lens, frame, unit
from .scene import FINGERS, TABLE


def set_rotation(quat, rotation):
    mj.mju_mat2Quat(quat, np.ascontiguousarray(rotation).reshape(9))


class Station(Bench):
    def __init__(self, design="graphite"):
        super().__init__(design, pedestal=True)
        self.depth = mj.Renderer(self.m, 384, 384)
        self.depth.enable_depth_rendering()

    def close(self):
        self.depth.close()
        super().close()

    def reset(self, seed, starts, start=None, goal=None):
        m, d = self.m, self.d
        mj.mj_resetData(m, d)
        finish(m, seed)
        xy, _, _, theta, target = sample(seed)
        rng = np.random.default_rng(seed + 9412)
        elevation = rng.uniform(0.019, 0.050)
        tilt = rng.uniform(-0.115, 0.115, 2)
        fixture = frame(np.r_[tilt, 1])
        mount = m.body("panel")
        mount.pos[:] = [*xy, TABLE + elevation]
        set_rotation(mount.quat, fixture)
        m.geom("stand").size[2] = elevation * 0.5
        m.geom("stand").pos[:] = [*xy, TABLE + elevation * 0.5]
        # Each calibrated camera gets new mounting parameters on reset.
        pos = np.array(
            [rng.uniform(0.84, 1.21), rng.uniform(-0.39, -0.01), rng.uniform(1.55, 1.93)]
        )
        focus = np.r_[CENTER, 0.74] + rng.uniform(-0.014, 0.014, 3)
        z = unit(pos - focus)
        x = unit(np.cross([0, 1, 0], z))
        survey = np.column_stack([x, np.cross(z, x), z]) @ rz(rng.uniform(-0.09, 0.09))
        width = rng.uniform(0.448, 0.498)
        self.lens = Lens(pos, survey, width / (2 * np.linalg.norm(pos - focus)))
        cam = m.cam("survey")
        cam.pos[:] = pos
        set_rotation(cam.quat, survey)
        cam.fovy[0] = math.degrees(2 * math.atan(self.lens.tangent))
        extra = np.random.default_rng(seed + 111324)
        pos2 = extra.uniform([0.34, -1.06, 1.75], [0.61, -0.79, 2.05])
        z2 = unit(pos2 - focus)
        x2 = unit(np.cross([0, 1, 0], z2))
        side = np.column_stack([x2, np.cross(z2, x2), z2]) @ rz(extra.uniform(-0.08, 0.08))
        self.side = Lens(pos2, side, width / (2 * np.linalg.norm(pos2 - focus)))
        cam = m.cam("side")
        cam.pos[:] = pos2
        set_rotation(cam.quat, side)
        cam.fovy[0] = math.degrees(2 * math.atan(self.side.tangent))
        shift = rng.uniform([-0.003, -0.003, 0.064], [0.003, 0.003, 0.069])
        spin = rng.uniform(-0.12, 0.12)
        hand = m.cam("palm")
        hand.pos[:] = self.arm.point + shift
        set_rotation(hand.quat, rz(spin))
        self.palm = Lens(shift, rz(spin), 1.19)
        theta = float(theta if start is None else start)
        d.joint("dial").qpos[0] = math.radians(theta)
        d.joint(FINGERS[0]).qpos[0] = -OPEN
        d.joint(FINGERS[1]).qpos[0] = OPEN
        # Sample separated hand poses. Reject self-contact introduced by the
        # bank or joint jitter at reset, never after the first motion.
        collisions = 0
        for _ in range(256):
            q = starts[rng.integers(len(starts))].astype(float) + rng.uniform(-0.013, 0.013, 7)
            home, rot = self.arm.pose(q)
            if np.linalg.norm(home[:2] - xy) <= 0.111 or home[2] <= 0.768:
                continue
            d.qpos[self.arm.q] = q
            d.ctrl[self.arm.a] = np.r_[q, OPEN]
            mj.mj_forward(m, d)
            if d.ncon == 0:
                break
            collisions += 1
        else:
            raise ValueError("no separated collision-free initial posture")
        return {
            "seed": seed,
            "reset_collisions": collisions,
            "design": self.design,
            "start": theta,
            "goal": float(target if goal is None else goal),
            "home": home.round(5).tolist(),
            "home_yaw": round(float(np.arctan2(rot[1, 0], rot[0, 0])), 4),
            "xy": xy.round(5).tolist(),
            "lift_mm": round(elevation * 1000, 2),
            "tilt_deg": np.rad2deg(np.arctan(tilt)).round(2).tolist(),
            "overview": pos.round(4).tolist(),
            "side": pos2.round(4).tolist(),
            "palm_mm": (shift * 1000).round(2).tolist(),
            "palm_roll": round(math.degrees(spin), 2),
        }

    def range_image(self, rng, noise, cam="survey"):
        self.depth.update_scene(self.d, camera=cam)
        depth = self.depth.render()
        depth += rng.normal(0, noise * 0.0000125, depth.shape)
        return depth
